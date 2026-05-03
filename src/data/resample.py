"""Causal OHLCV resampling from H1 to D1.

All aggregations are strictly causal: the D1 bar at date ``d`` is built
exclusively from H1 bars whose UTC timestamp falls within that calendar day
(00:00 ≤ ts < 00:00 of next day).  No future information leaks into ``d``.
"""

from __future__ import annotations

import polars as pl
from loguru import logger


def resample_h1_to_d1(df: pl.DataFrame, ts_col: str = "ts") -> pl.DataFrame:
    """Aggregate an H1 OHLCV DataFrame to daily bars.

    Args:
        df: H1 OHLCV DataFrame with columns ``ts, open, high, low, close, volume``.
            ``ts`` must be UTC-aware and sorted ascending.
        ts_col: Name of the timestamp column.

    Returns:
        D1 DataFrame with columns ``date, open, high, low, close, volume``.
        ``date`` is a Polars ``Date`` representing the UTC calendar day.
        Sorted ascending.  Days with fewer than 12 valid H1 bars are flagged
        via the ``bar_count`` column but **not** dropped — callers decide the
        policy.

    Notes:
        - ``open``  = first H1 open of the day.
        - ``high``  = max H1 high of the day.
        - ``low``   = min H1 low of the day.
        - ``close`` = last H1 close of the day (causal — the bar that closes at 23:00).
        - ``volume``= sum of H1 volumes.
        - ``bar_count`` = number of H1 bars contributing to the day.
    """
    if df.is_empty():
        logger.warning("resample_h1_to_d1: input DataFrame is empty")
        return pl.DataFrame(
            {
                "date": pl.Series([], dtype=pl.Date),
                "open": pl.Series([], dtype=pl.Float64),
                "high": pl.Series([], dtype=pl.Float64),
                "low": pl.Series([], dtype=pl.Float64),
                "close": pl.Series([], dtype=pl.Float64),
                "volume": pl.Series([], dtype=pl.Float64),
                "bar_count": pl.Series([], dtype=pl.Int32),
            }
        )

    df = df.sort(ts_col)

    df_with_date = df.with_columns(pl.col(ts_col).dt.date().alias("_date"))

    daily = (
        df_with_date.group_by("_date")
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("volume").sum().alias("volume"),
            pl.col("open").count().cast(pl.Int32).alias("bar_count"),
        )
        .rename({"_date": "date"})
        .sort("date")
    )

    sparse_days = daily.filter(pl.col("bar_count") < 12).height
    if sparse_days > 0:
        logger.warning(
            "resample_h1_to_d1: {} day(s) have fewer than 12 H1 bars "
            "(possible data gaps)",
            sparse_days,
        )

    return daily
