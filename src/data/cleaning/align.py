"""Align OHLCV data to a regular H1 UTC grid."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl


def build_h1_grid(start: datetime, end: datetime) -> pl.DataFrame:
    """Build a complete hourly UTC timestamp grid from start to end (inclusive).

    Args:
        start: Grid start (UTC, truncated to the hour).
        end: Grid end (UTC, inclusive, truncated to the hour).

    Returns:
        DataFrame with a single column ``ts`` (Datetime UTC, 1h spacing).
    """
    start_h = start.replace(minute=0, second=0, microsecond=0, tzinfo=UTC)
    end_h = end.replace(minute=0, second=0, microsecond=0, tzinfo=UTC)

    timestamps: list[datetime] = []
    current = start_h
    while current <= end_h:
        timestamps.append(current)
        current += timedelta(hours=1)

    return pl.DataFrame(
        {"ts": pl.Series(timestamps).dt.replace_time_zone("UTC")}
    )


def align_to_grid(df: pl.DataFrame, grid: pl.DataFrame, ts_col: str = "ts") -> pl.DataFrame:
    """Left-join df onto a regular timestamp grid, preserving all grid timestamps.

    Bars missing from df appear with null values in all OHLCV columns.

    Args:
        df: OHLCV DataFrame with a datetime column.
        grid: Grid DataFrame produced by :func:`build_h1_grid`.
        ts_col: Name of the timestamp column in both frames.

    Returns:
        DataFrame aligned to the grid (same number of rows as grid).
    """
    return grid.join(df, on=ts_col, how="left")
