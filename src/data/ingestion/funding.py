"""Binance USDT-margined futures funding rate ingestion."""
from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import ccxt
import polars as pl
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.data.exceptions import DataIntegrityError

FUNDING_INTERVAL_HOURS: int = 8


class BinanceFundingFetcher:
    """Fetches historical funding rates from Binance USDT-margined futures.

    Uses the public endpoint — no API key required.

    Args:
        rate_limit: Whether to respect ccxt rate limiting.
    """

    def __init__(self, rate_limit: bool = True) -> None:
        self._exchange = ccxt.binanceusdm({"enableRateLimit": rate_limit})

    @retry(
        retry=retry_if_exception_type(ccxt.NetworkError),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        reraise=True,
    )
    def fetch(
        self,
        symbol: str,
        since: datetime,
        until: datetime | None = None,
    ) -> pl.DataFrame:
        """Fetch funding rate history for a symbol.

        Args:
            symbol: Symbol string, e.g. ``'BTC/USDT'``.
            since: Start datetime (UTC).
            until: End datetime (UTC); defaults to now.

        Returns:
            DataFrame with columns: ``ts`` (UTC Datetime), ``funding_rate`` (Float64).
        """
        if until is None:
            until = datetime.now(UTC)

        # Normalize spot symbol to USDT-margined futures format
        if ":" not in symbol:
            symbol = f"{symbol}:USDT"

        since_ms = int(since.timestamp() * 1000)
        until_ms = int(until.timestamp() * 1000)

        rows: list[dict[str, Any]] = []
        current_since = since_ms

        while current_since < until_ms:
            try:
                batch: list[dict[str, Any]] = self._exchange.fetch_funding_rate_history(
                    symbol, since=current_since, limit=1000
                )
            except ccxt.RateLimitExceeded:
                logger.warning("Rate limit exceeded, sleeping 5s…")
                time.sleep(5)
                continue

            if not batch:
                break

            rows.extend(batch)
            last_ts = batch[-1]["timestamp"]
            if last_ts >= until_ms:
                break
            current_since = last_ts + 1

        if not rows:
            logger.warning(
                "No funding rate data for {} between {} and {}", symbol, since, until
            )
            return pl.DataFrame(
                {
                    "ts": pl.Series([], dtype=pl.Datetime("us", "UTC")),
                    "funding_rate": pl.Series([], dtype=pl.Float64),
                }
            )

        df = pl.DataFrame(
            {
                "ts": [
                    datetime.fromtimestamp(r["timestamp"] / 1000, tz=UTC) for r in rows
                ],
                "funding_rate": [float(r["fundingRate"]) for r in rows],
            }
        ).filter(
            (pl.col("ts") >= since) & (pl.col("ts") <= until)
        ).unique(
            subset=["ts"]
        ).sort("ts")

        _assert_funding_invariants(df)
        logger.info("Fetched {} funding rate rows for {}", len(df), symbol)
        return df


def _assert_funding_invariants(df: pl.DataFrame) -> None:
    """Validate funding rate data integrity.

    Args:
        df: Funding rate DataFrame.

    Raises:
        DataIntegrityError: If funding rate exceeds plausible bounds.
    """
    if df.is_empty():
        return
    max_abs: float = df["funding_rate"].abs().cast(pl.Float64).max() or 0.0  # type: ignore[assignment]
    if max_abs > 0.01:
        raise DataIntegrityError("Funding rate magnitude exceeds 1% — suspect data.")


def align_funding_to_h1(
    df_funding: pl.DataFrame,
    df_h1: pl.DataFrame,
) -> pl.DataFrame:
    """Forward-fill 8-hourly funding rates onto an H1 price grid.

    Uses a backward asof join: each H1 bar receives the most recently
    published funding rate at or before that bar's timestamp. This is
    strictly causal — no future funding is visible at time t.

    Args:
        df_funding: DataFrame with (ts, funding_rate) at ~8h intervals.
        df_h1: OHLCV DataFrame with ts column at H1 frequency.

    Returns:
        df_h1 augmented with ``funding_rate`` and ``funding_age_hours`` columns.
        Rows before the first funding observation have null values.
    """
    if df_funding.is_empty():
        return df_h1.with_columns(
            pl.lit(None).cast(pl.Float64).alias("funding_rate"),
            pl.lit(None).cast(pl.Float64).alias("funding_age_hours"),
        )

    df_funding_tagged = df_funding.sort("ts").with_columns(
        pl.col("ts").alias("_funding_ts")
    )

    aligned = df_h1.sort("ts").join_asof(
        df_funding_tagged,
        on="ts",
        strategy="backward",
    ).with_columns(
        (
            (pl.col("ts") - pl.col("_funding_ts")).dt.total_seconds() / 3600.0
        ).cast(pl.Float64).alias("funding_age_hours")
    ).drop("_funding_ts")

    return aligned
