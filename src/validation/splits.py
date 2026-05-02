"""Temporal train/val/test splits for walk-forward validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import polars as pl
from loguru import logger


@dataclass(frozen=True)
class TemporalSplit:
    """A single temporal fold with non-overlapping train / val / test windows.

    Args:
        train_start: First timestamp included in the training set.
        train_end: Last timestamp included in the training set.
        val_start: First timestamp included in the validation set.
        val_end: Last timestamp included in the validation set.
        test_start: First timestamp included in the test set.
        test_end: Last timestamp included in the test set.
        fold_id: Zero-based fold index.
    """

    train_start: datetime
    train_end: datetime
    val_start: datetime
    val_end: datetime
    test_start: datetime
    test_end: datetime
    fold_id: int

    def __post_init__(self) -> None:
        assert self.train_end < self.val_start, (
            f"train_end ({self.train_end}) must be before val_start ({self.val_start})"
        )
        assert self.val_end < self.test_start, (
            f"val_end ({self.val_end}) must be before test_start ({self.test_start})"
        )


def simple_chronological_split(
    df: pl.DataFrame,
    train_pct: float = 0.7,
    val_pct: float = 0.15,
    embargo_bars: int = 24,
    ts_col: str = "ts",
) -> TemporalSplit:
    """Split a DataFrame into train / val / test by fixed proportions.

    An embargo gap of ``embargo_bars`` hours is inserted between each partition.

    Args:
        df: OHLCV or feature DataFrame sorted by ``ts``.
        train_pct: Fraction of rows for training.
        val_pct: Fraction of rows for validation (test gets the remainder).
        embargo_bars: Number of bars excluded between partitions to prevent leakage.
        ts_col: Name of the timestamp column.

    Returns:
        A :class:`TemporalSplit` with fold_id=0.
    """
    timestamps = df[ts_col].sort()
    n = len(timestamps)

    i_train_end = int(n * train_pct) - 1
    i_val_start = i_train_end + 1 + embargo_bars
    i_val_end = i_val_start + int(n * val_pct) - 1
    i_test_start = i_val_end + 1 + embargo_bars

    i_train_end = min(i_train_end, n - 1)
    i_val_start = min(i_val_start, n - 1)
    i_val_end = min(i_val_end, n - 1)
    i_test_start = min(i_test_start, n - 1)

    return TemporalSplit(
        train_start=timestamps[0],
        train_end=timestamps[i_train_end],
        val_start=timestamps[i_val_start],
        val_end=timestamps[i_val_end],
        test_start=timestamps[i_test_start],
        test_end=timestamps[-1],
        fold_id=0,
    )


def walk_forward_expanding(
    df: pl.DataFrame,
    n_folds: int = 5,
    min_train_bars: int = 8760,
    val_bars: int = 2190,
    test_bars: int = 2190,
    embargo_bars: int = 24,
    ts_col: str = "ts",
) -> list[TemporalSplit]:
    """Generate walk-forward expanding folds.

    Each fold's training set grows by adding the previous test window.
    Val and test windows are fixed-size.

    Args:
        df: DataFrame sorted by ``ts``.
        n_folds: Number of folds to generate.
        min_train_bars: Minimum number of training bars for the first fold.
        val_bars: Number of bars per validation window.
        test_bars: Number of bars per test window.
        embargo_bars: Bars excluded between train/val and val/test boundaries.
        ts_col: Name of the timestamp column.

    Returns:
        List of :class:`TemporalSplit` objects, one per fold.
    """
    timestamps = df[ts_col].sort().to_list()
    n = len(timestamps)

    splits: list[TemporalSplit] = []

    for fold in range(n_folds):
        i_train_end = min_train_bars - 1 + fold * test_bars
        if i_train_end >= n:
            logger.warning("Not enough data for fold {}, stopping early", fold)
            break

        i_val_start = i_train_end + 1 + embargo_bars
        i_val_end = i_val_start + val_bars - 1
        i_test_start = i_val_end + 1 + embargo_bars
        i_test_end = i_test_start + test_bars - 1

        if i_test_end >= n:
            logger.warning("Fold {} test window exceeds data length, stopping", fold)
            break

        splits.append(TemporalSplit(
            train_start=timestamps[0],
            train_end=timestamps[i_train_end],
            val_start=timestamps[i_val_start],
            val_end=timestamps[i_val_end],
            test_start=timestamps[i_test_start],
            test_end=timestamps[i_test_end],
            fold_id=fold,
        ))

    logger.info("Generated {} walk-forward expanding folds", len(splits))
    return splits


def walk_forward_rolling(
    df: pl.DataFrame,
    n_folds: int = 5,
    train_bars: int = 8760,
    val_bars: int = 2190,
    test_bars: int = 2190,
    embargo_bars: int = 24,
    ts_col: str = "ts",
) -> list[TemporalSplit]:
    """Generate walk-forward rolling (fixed-window) folds.

    Each fold's training set is a fixed-size window that slides forward.

    Args:
        df: DataFrame sorted by ``ts``.
        n_folds: Number of folds.
        train_bars: Fixed number of training bars per fold.
        val_bars: Fixed validation window size.
        test_bars: Fixed test window size.
        embargo_bars: Bars excluded between windows.
        ts_col: Name of the timestamp column.

    Returns:
        List of :class:`TemporalSplit` objects.
    """
    timestamps = df[ts_col].sort().to_list()
    n = len(timestamps)

    splits: list[TemporalSplit] = []

    for fold in range(n_folds):
        i_train_start = fold * test_bars
        i_train_end = i_train_start + train_bars - 1
        i_val_start = i_train_end + 1 + embargo_bars
        i_val_end = i_val_start + val_bars - 1
        i_test_start = i_val_end + 1 + embargo_bars
        i_test_end = i_test_start + test_bars - 1

        if i_test_end >= n:
            logger.warning("Fold {} exceeds data, stopping", fold)
            break

        splits.append(TemporalSplit(
            train_start=timestamps[i_train_start],
            train_end=timestamps[i_train_end],
            val_start=timestamps[i_val_start],
            val_end=timestamps[i_val_end],
            test_start=timestamps[i_test_start],
            test_end=timestamps[i_test_end],
            fold_id=fold,
        ))

    logger.info("Generated {} walk-forward rolling folds", len(splits))
    return splits


def split_dataframe(
    df: pl.DataFrame,
    split: TemporalSplit,
    ts_col: str = "ts",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Filter a DataFrame into the three partitions of a TemporalSplit.

    Args:
        df: Input DataFrame with a timestamp column.
        split: The temporal split defining the boundaries.
        ts_col: Name of the timestamp column.

    Returns:
        Tuple ``(df_train, df_val, df_test)`` — each filtered to its window.
    """
    ts = pl.col(ts_col)
    df_train = df.filter((ts >= split.train_start) & (ts <= split.train_end))
    df_val = df.filter((ts >= split.val_start) & (ts <= split.val_end))
    df_test = df.filter((ts >= split.test_start) & (ts <= split.test_end))
    return df_train, df_val, df_test
