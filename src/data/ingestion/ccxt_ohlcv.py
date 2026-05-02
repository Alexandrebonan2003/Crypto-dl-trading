"""OHLCV ingestion from ccxt exchanges with pagination, retry, and integrity checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import ccxt
import polars as pl
import tenacity
from loguru import logger

from src.config.constants import Exchange, Timeframe
from src.config.paths import PATHS
from src.data.exceptions import DataIntegrityError

_OHLCV_SCHEMA: list[tuple[str, Any]] = [
    ("ts", pl.Datetime("us", "UTC")),
    ("open", pl.Float64),
    ("high", pl.Float64),
    ("low", pl.Float64),
    ("close", pl.Float64),
    ("volume", pl.Float64),
]

_OHLCV_COLS = [name for name, _ in _OHLCV_SCHEMA]


@dataclass
class OHLCVFetchRequest:
    """Parameters for a single OHLCV fetch operation."""

    exchange: Exchange
    symbol: str
    timeframe: Timeframe
    since: datetime
    until: datetime | None = None


@dataclass
class CCXTOHLCVFetcher:
    """Fetch OHLCV bars from a ccxt exchange with pagination and retry.

    Args:
        exchange: Exchange identifier.
        rate_limit: Whether to enable built-in ccxt rate limiting.
    """

    exchange: Exchange
    rate_limit: bool = True
    _exchange_obj: ccxt.Exchange = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._exchange_obj = getattr(ccxt, self.exchange.value)(
            {"enableRateLimit": self.rate_limit}
        )

    def fetch(self, request: OHLCVFetchRequest) -> pl.DataFrame:
        """Fetch OHLCV bars for the given request with pagination.

        Args:
            request: OHLCVFetchRequest describing what to fetch.

        Returns:
            Polars DataFrame with schema (ts, open, high, low, close, volume).

        Raises:
            DataIntegrityError: If the fetched data fails invariant checks.
        """
        since_ms = int(request.since.replace(tzinfo=UTC).timestamp() * 1000)
        until_ms: int | None = None
        if request.until is not None:
            until_ms = int(request.until.replace(tzinfo=UTC).timestamp() * 1000)

        rows: list = []
        logger.info(
            "Fetching {} {} {} from {} since {}",
            request.exchange,
            request.symbol,
            request.timeframe,
            request.exchange,
            request.since.date(),
        )

        while True:
            page = self._fetch_page(request.symbol, request.timeframe.value, since_ms)
            if not page:
                break
            if until_ms is not None:
                page = [r for r in page if r[0] <= until_ms]
                rows.extend(page)
                if len(page) < 1000:
                    break
                since_ms = page[-1][0] + 1
                if since_ms > until_ms:
                    break
            else:
                rows.extend(page)
                if len(page) < 1000:
                    break
                since_ms = page[-1][0] + 1

        if not rows:
            logger.warning("No data returned for {}", request.symbol)
            return pl.DataFrame(schema=_OHLCV_SCHEMA)

        raw_cols = ["ts_ms", "open", "high", "low", "close", "volume"]
        df = pl.DataFrame(rows, schema=raw_cols, orient="row")
        df = (
            df.with_columns(
                pl.from_epoch(pl.col("ts_ms"), time_unit="ms")
                .dt.replace_time_zone("UTC")
                .alias("ts")
            )
            .drop("ts_ms")
            .select(_OHLCV_COLS)
            .cast(
                {
                    "open": pl.Float64,
                    "high": pl.Float64,
                    "low": pl.Float64,
                    "close": pl.Float64,
                    "volume": pl.Float64,
                }
            )
        )

        _assert_invariants(df, request.symbol)
        logger.info("Fetched {} bars for {}", len(df), request.symbol)
        return df

    @tenacity.retry(
        wait=tenacity.wait_exponential(multiplier=1, min=2, max=30),
        stop=tenacity.stop_after_attempt(5),
        retry=tenacity.retry_if_exception_type(Exception),
        before_sleep=lambda rs: logger.warning(
            "Rate-limited or transient error, retrying in {}s…",
            rs.next_action.sleep if rs.next_action else 0,
        ),
    )
    def _fetch_page(self, symbol: str, timeframe: str, since_ms: int, limit: int = 1000) -> list:
        return self._exchange_obj.fetch_ohlcv(
            symbol, timeframe=timeframe, since=since_ms, limit=limit
        )


def _assert_invariants(df: pl.DataFrame, symbol: str) -> None:
    """Check OHLCV quality invariants.

    Args:
        df: DataFrame to validate.
        symbol: Trading pair (used in error messages).

    Raises:
        DataIntegrityError: On any invariant violation.
    """
    if df.is_empty():
        return

    if df["ts"].is_duplicated().any():
        dupes = df.filter(df["ts"].is_duplicated())["ts"].head(3).to_list()
        raise DataIntegrityError(f"[{symbol}] Duplicate timestamps: {dupes}")

    ts_sorted = df["ts"].sort()
    if not (df["ts"] == ts_sorted).all():
        raise DataIntegrityError(f"[{symbol}] Timestamps are not strictly monotone increasing")

    violations: list[str] = []
    if (df["high"] < df["low"]).any():
        violations.append("high < low")
    if (df["high"] < df["open"]).any():
        violations.append("high < open")
    if (df["high"] < df["close"]).any():
        violations.append("high < close")
    if (df["low"] > df["open"]).any():
        violations.append("low > open")
    if (df["low"] > df["close"]).any():
        violations.append("low > close")
    if (df["volume"] < 0).any():
        violations.append("volume < 0")

    if violations:
        raise DataIntegrityError(f"[{symbol}] OHLCV invariant violations: {violations}")


def save_parquet(df: pl.DataFrame, request: OHLCVFetchRequest) -> Path:
    """Save OHLCV DataFrame as parquet with metadata columns.

    Args:
        df: OHLCV DataFrame to save.
        request: The fetch request that produced this DataFrame.

    Returns:
        Path to the written parquet file.
    """
    safe_symbol = request.symbol.replace("/", "_")
    out_dir = PATHS.DATA_RAW / request.exchange.value / safe_symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{request.timeframe.value}.parquet"

    fetched_at = datetime.now(tz=UTC).isoformat()
    df_with_meta = df.with_columns([
        pl.lit(fetched_at).alias("fetched_at"),
        pl.lit("ccxt").alias("source_version"),
    ])
    df_with_meta.write_parquet(out_path)
    logger.info("Saved {} rows → {}", len(df), out_path)
    return out_path


def load_raw_parquet(request: OHLCVFetchRequest) -> pl.DataFrame:
    """Load a previously saved raw OHLCV parquet file.

    Args:
        request: Identifies which file to load.

    Returns:
        DataFrame with OHLCV columns only (metadata stripped).

    Raises:
        DataNotFoundError: If the file does not exist.
    """
    from src.data.exceptions import DataNotFoundError

    safe_symbol = request.symbol.replace("/", "_")
    fname = f"{request.timeframe.value}.parquet"
    path = PATHS.DATA_RAW / request.exchange.value / safe_symbol / fname
    if not path.exists():
        raise DataNotFoundError(f"No parquet at {path}")
    df = pl.read_parquet(path)
    return df.select(_OHLCV_COLS)
