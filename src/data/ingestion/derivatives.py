"""Binance USDT-margined futures derivatives data ingestion (OI, LSR).

Funding rate ingestion is handled by src.data.ingestion.funding.
This module adds Open Interest and Long/Short Ratio via the public
fapi.binance.com REST endpoints — no API key required.
"""
from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import httpx
import polars as pl
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.data.exceptions import DataIntegrityError

_FAPI_BASE = "https://fapi.binance.com"
_PAGE_LIMIT = 500
_SLEEP_ON_RATE_LIMIT = 10.0


def _to_symbol(symbol: str) -> str:
    """Convert 'BTC/USDT' or 'BTC/USDT:USDT' to 'BTCUSDT'."""
    return symbol.replace("/", "").replace(":USDT", "").split(":")[0]


class BinanceDerivativesFetcher:
    """Fetches Open Interest and Long/Short Ratio history from Binance fapi.

    Uses the public fapi.binance.com endpoints — no API key required.
    Rate limit: 1200 weight/min. Each historical data request costs 20 weight.

    Args:
        timeout: HTTP request timeout in seconds.
    """

    def __init__(self, timeout: float = 30.0) -> None:
        self._client = httpx.Client(base_url=_FAPI_BASE, timeout=timeout)

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> BinanceDerivativesFetcher:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @retry(
        retry=retry_if_exception_type((httpx.NetworkError, httpx.TimeoutException)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        reraise=True,
    )
    def _get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        resp = self._client.get(path, params=params)
        if resp.status_code == 429:
            logger.warning("Rate limit hit on {}, sleeping {}s", path, _SLEEP_ON_RATE_LIMIT)
            time.sleep(_SLEEP_ON_RATE_LIMIT)
            resp = self._client.get(path, params=params)
        resp.raise_for_status()
        data: list[dict[str, Any]] = resp.json()
        return data

    def fetch_open_interest(
        self,
        symbol: str,
        since: datetime,
        until: datetime | None = None,
        period: str = "1d",
    ) -> pl.DataFrame:
        """Fetch open interest history for a symbol.

        Args:
            symbol: Symbol string, e.g. ``'BTC/USDT'``.
            since: Start datetime (UTC).
            until: End datetime (UTC); defaults to now.
            period: Bar period — ``'1d'`` for daily.

        Returns:
            DataFrame with columns: ``ts`` (UTC Datetime), ``open_interest`` (Float64),
            ``open_interest_value`` (Float64, in USD).
        """
        if until is None:
            until = datetime.now(UTC)

        sym = _to_symbol(symbol)
        since_ms = int(since.timestamp() * 1000)
        until_ms = int(until.timestamp() * 1000)

        rows: list[dict[str, Any]] = []
        current_ms = since_ms

        while current_ms < until_ms:
            batch = self._get(
                "/futures/data/openInterestHist",
                {"symbol": sym, "period": period, "limit": _PAGE_LIMIT,
                 "startTime": current_ms, "endTime": until_ms},
            )
            if not batch:
                break
            rows.extend(batch)
            last_ts = int(batch[-1]["timestamp"])
            if last_ts >= until_ms or len(batch) < _PAGE_LIMIT:
                break
            current_ms = last_ts + 1

        if not rows:
            logger.warning("No OI data for {} between {} and {}", symbol, since, until)
            return _empty_oi_df()

        df = pl.DataFrame(
            {
                "ts": [datetime.fromtimestamp(int(r["timestamp"]) / 1000, tz=UTC) for r in rows],
                "open_interest": [float(r["sumOpenInterest"]) for r in rows],
                "open_interest_value": [float(r["sumOpenInterestValue"]) for r in rows],
            }
        ).filter(
            (pl.col("ts") >= since) & (pl.col("ts") <= until)
        ).unique(subset=["ts"]).sort("ts")

        _assert_oi_invariants(df, symbol)
        logger.info("Fetched {} OI rows for {}", len(df), symbol)
        return df

    def fetch_long_short_ratio(
        self,
        symbol: str,
        since: datetime,
        until: datetime | None = None,
        period: str = "1d",
    ) -> pl.DataFrame:
        """Fetch global long/short account ratio history.

        Args:
            symbol: Symbol string, e.g. ``'BTC/USDT'``.
            since: Start datetime (UTC).
            until: End datetime (UTC); defaults to now.
            period: Bar period — ``'1d'`` for daily.

        Returns:
            DataFrame with columns: ``ts`` (UTC Datetime),
            ``long_short_ratio`` (Float64), ``long_account`` (Float64),
            ``short_account`` (Float64).
        """
        if until is None:
            until = datetime.now(UTC)

        sym = _to_symbol(symbol)
        since_ms = int(since.timestamp() * 1000)
        until_ms = int(until.timestamp() * 1000)

        rows: list[dict[str, Any]] = []
        current_ms = since_ms

        while current_ms < until_ms:
            batch = self._get(
                "/futures/data/globalLongShortAccountRatio",
                {"symbol": sym, "period": period, "limit": _PAGE_LIMIT,
                 "startTime": current_ms, "endTime": until_ms},
            )
            if not batch:
                break
            rows.extend(batch)
            last_ts = int(batch[-1]["timestamp"])
            if last_ts >= until_ms or len(batch) < _PAGE_LIMIT:
                break
            current_ms = last_ts + 1

        if not rows:
            logger.warning("No LSR data for {} between {} and {}", symbol, since, until)
            return _empty_lsr_df()

        df = pl.DataFrame(
            {
                "ts": [datetime.fromtimestamp(int(r["timestamp"]) / 1000, tz=UTC) for r in rows],
                "long_short_ratio": [float(r["longShortRatio"]) for r in rows],
                "long_account": [float(r["longAccount"]) for r in rows],
                "short_account": [float(r["shortAccount"]) for r in rows],
            }
        ).filter(
            (pl.col("ts") >= since) & (pl.col("ts") <= until)
        ).unique(subset=["ts"]).sort("ts")

        _assert_lsr_invariants(df, symbol)
        logger.info("Fetched {} LSR rows for {}", len(df), symbol)
        return df


def align_derivatives_to_d1(
    df_deriv: pl.DataFrame,
    df_d1: pl.DataFrame,
    value_cols: list[str],
    date_col: str = "date",
    ts_col: str = "ts",
    age_col_prefix: str = "deriv",
) -> pl.DataFrame:
    """Forward-fill derivative data onto a D1 OHLCV grid (causal).

    Each D1 bar at date D receives the most recently observed derivative
    value at or before D (backward asof join on UTC midnight). This is
    strictly causal — no future data visible at time t.

    Args:
        df_deriv: DataFrame with ``ts`` column (UTC Datetime) plus value columns.
        df_d1: D1 OHLCV DataFrame with ``date`` column (pl.Date).
        value_cols: Column names from ``df_deriv`` to forward-fill.
        date_col: Name of the date column in ``df_d1``.
        ts_col: Name of the timestamp column in ``df_deriv``.
        age_col_prefix: Prefix for the age-tracking column name.

    Returns:
        ``df_d1`` augmented with value columns and a ``{prefix}_age_days`` column.
    """
    if df_deriv.is_empty():
        return df_d1.with_columns(
            [pl.lit(None).cast(pl.Float64).alias(c) for c in value_cols]
            + [pl.lit(None).cast(pl.Float64).alias(f"{age_col_prefix}_age_days")]
        )

    # Convert D1 dates to UTC midnight for asof join
    df_d1_ts = df_d1.with_columns(
        pl.col(date_col).cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("_ts_midnight")
    ).sort("_ts_midnight")

    df_deriv_tagged = (
        df_deriv.sort(ts_col)
        .select([ts_col] + value_cols)
        .with_columns(pl.col(ts_col).alias("_deriv_ts"))
    )

    aligned = df_d1_ts.join_asof(
        df_deriv_tagged,
        left_on="_ts_midnight",
        right_on=ts_col,
        strategy="backward",
    ).with_columns(
        (
            (pl.col("_ts_midnight") - pl.col("_deriv_ts")).dt.total_seconds() / 86400.0
        ).cast(pl.Float64).alias(f"{age_col_prefix}_age_days")
    ).drop(["_ts_midnight", "_deriv_ts"])

    return aligned


def _empty_oi_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": pl.Series([], dtype=pl.Datetime("us", "UTC")),
            "open_interest": pl.Series([], dtype=pl.Float64),
            "open_interest_value": pl.Series([], dtype=pl.Float64),
        }
    )


def _empty_lsr_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": pl.Series([], dtype=pl.Datetime("us", "UTC")),
            "long_short_ratio": pl.Series([], dtype=pl.Float64),
            "long_account": pl.Series([], dtype=pl.Float64),
            "short_account": pl.Series([], dtype=pl.Float64),
        }
    )


def _assert_oi_invariants(df: pl.DataFrame, symbol: str) -> None:
    """Validate OI data integrity.

    Args:
        df: OI DataFrame.
        symbol: Symbol name for error messages.

    Raises:
        DataIntegrityError: If OI values are non-positive.
    """
    if df.is_empty():
        return
    min_oi_raw = df["open_interest"].cast(pl.Float64).min()
    min_oi = float(min_oi_raw) if min_oi_raw is not None else None  # type: ignore[arg-type]
    if min_oi is not None and min_oi <= 0:
        raise DataIntegrityError(f"Non-positive open interest for {symbol}: min={min_oi}")


def _assert_lsr_invariants(df: pl.DataFrame, symbol: str) -> None:
    """Validate LSR data integrity.

    Args:
        df: LSR DataFrame.
        symbol: Symbol name for error messages.

    Raises:
        DataIntegrityError: If long+short accounts don't sum to ~1.
    """
    if df.is_empty():
        return
    if "long_account" in df.columns and "short_account" in df.columns:
        total = df.with_columns(
            (pl.col("long_account") + pl.col("short_account")).alias("_sum")
        )["_sum"].cast(pl.Float64)
        max_dev_raw = (total - 1.0).abs().max()
        max_dev = float(max_dev_raw) if max_dev_raw is not None else 0.0  # type: ignore[arg-type]
        if max_dev > 0.01:
            raise DataIntegrityError(
                f"LSR long+short deviates from 1.0 by {max_dev:.4f} for {symbol}"
            )
