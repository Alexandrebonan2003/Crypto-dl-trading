"""Gap detection and filling strategies for OHLCV time series."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import polars as pl
from loguru import logger


@dataclass(frozen=True)
class Gap:
    """Represents a single gap in an hourly time series.

    Args:
        start_ts: First missing timestamp.
        end_ts: Last missing timestamp.
        duration_hours: Number of missing bars.
    """

    start_ts: datetime
    end_ts: datetime
    duration_hours: int


@dataclass
class GapReport:
    """Summary of gaps in a time series.

    Args:
        n_gaps: Number of distinct gap periods.
        total_missing_hours: Total missing bar-hours.
        coverage_pct: Fraction of expected bars that are present (0–100).
    """

    n_gaps: int
    total_missing_hours: int
    coverage_pct: float


def detect_gaps(df: pl.DataFrame, freq: str = "1h", ts_col: str = "ts") -> list[Gap]:
    """Detect gaps in a time series with a known expected frequency.

    Args:
        df: DataFrame with a datetime column (already sorted).
        freq: Expected bar frequency (only "1h" currently supported).
        ts_col: Name of the timestamp column.

    Returns:
        List of :class:`Gap` objects, one per contiguous missing period.
    """
    if freq != "1h":
        raise NotImplementedError(f"freq={freq!r} not yet supported (only '1h')")

    if df.is_empty() or len(df) < 2:
        return []

    timestamps = df[ts_col].to_list()
    expected_delta = timedelta(hours=1)
    gaps: list[Gap] = []

    for i in range(1, len(timestamps)):
        prev = timestamps[i - 1]
        curr = timestamps[i]
        if prev is None or curr is None:
            continue
        delta = curr - prev
        if delta > expected_delta:
            missing = int(delta.total_seconds() / 3600) - 1
            gap_start = prev + expected_delta
            gap_end = curr - expected_delta
            gaps.append(Gap(start_ts=gap_start, end_ts=gap_end, duration_hours=missing))

    return gaps


def fill_strategy(
    df: pl.DataFrame,
    col: str,
    strategy: Literal["ffill", "zero", "interp_linear", "leave_null"],
    max_hours: int = 24,
    ts_col: str = "ts",
) -> pl.DataFrame:
    """Fill missing values in a column according to the chosen strategy.

    Fills are only applied within runs of nulls whose length ≤ max_hours.
    Beyond max_hours the values remain null. Adds two tracking columns:
    - ``{col}_is_imputed`` (bool): True where a fill was applied.
    - ``{col}_imputed_age_hours`` (i64): How many bars ago the last real value was.

    Args:
        df: DataFrame with the column to fill. Must already be aligned to the H1 grid.
        col: Column name to fill.
        strategy: One of ``"ffill"``, ``"zero"``, ``"interp_linear"``, ``"leave_null"``.
        max_hours: Maximum number of consecutive null bars to fill.
        ts_col: Name of the timestamp column (used for ordering).

    Returns:
        DataFrame with ``{col}`` filled (where applicable) and two extra columns.
    """
    was_null = df[col].is_null()

    if strategy == "leave_null":
        filled = df[col]
    elif strategy == "zero":
        filled = df[col].fill_null(0.0)
    elif strategy == "ffill":
        filled = df[col].forward_fill()
    elif strategy == "interp_linear":
        filled = df[col].interpolate()
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    # Compute forward-fill age (how many bars since last real value)
    null_run = _null_run_lengths(was_null)

    # Only impute within max_hours; beyond that, revert to null
    filled_capped = pl.when(null_run <= max_hours).then(filled).otherwise(pl.lit(None))

    is_imputed = was_null & filled_capped.is_not_null()
    age = pl.when(is_imputed).then(null_run).otherwise(pl.lit(0).cast(pl.Int64))

    return df.with_columns([
        filled_capped.alias(col),
        is_imputed.alias(f"{col}_is_imputed"),
        age.alias(f"{col}_imputed_age_hours"),
    ])


def _null_run_lengths(is_null: pl.Series) -> pl.Series:
    """Compute the forward-fill run length for each null position.

    For each null, this is 1 + the run length of the preceding null (chain length).
    Non-null positions get 0.

    Args:
        is_null: Boolean series.

    Returns:
        Integer series of same length.
    """
    values = is_null.to_list()
    run: list[int] = []
    count = 0
    for v in values:
        if v:
            count += 1
        else:
            count = 0
        run.append(count)
    return pl.Series(run, dtype=pl.Int64)


def report_gaps(df: pl.DataFrame, ts_col: str = "ts") -> GapReport:
    """Summarise the gap content of an aligned DataFrame.

    Null rows in the DataFrame count as missing bars.

    Args:
        df: Aligned OHLCV DataFrame (from :func:`~src.data.cleaning.align.align_to_grid`).
        ts_col: Name of the timestamp column.

    Returns:
        A :class:`GapReport` with coverage statistics.
    """
    total_rows = len(df)
    if total_rows == 0:
        return GapReport(n_gaps=0, total_missing_hours=0, coverage_pct=100.0)

    # Use the first OHLCV column (open) to detect nulls; fallback to any col
    non_ts_cols = [c for c in df.columns if c != ts_col]
    if not non_ts_cols:
        return GapReport(n_gaps=0, total_missing_hours=0, coverage_pct=100.0)

    is_null = df[non_ts_cols[0]].is_null()
    missing_total = int(is_null.sum())
    coverage = 100.0 * (total_rows - missing_total) / total_rows

    # Count distinct gap runs
    n_gaps = 0
    in_gap = False
    for v in is_null.to_list():
        if v and not in_gap:
            n_gaps += 1
            in_gap = True
        elif not v:
            in_gap = False

    if missing_total > 0:
        logger.warning(
            "Gap report: {} missing bars ({:.2f}% coverage) across {} gap(s)",
            missing_total,
            coverage,
            n_gaps,
        )

    return GapReport(n_gaps=n_gaps, total_missing_hours=missing_total, coverage_pct=coverage)
