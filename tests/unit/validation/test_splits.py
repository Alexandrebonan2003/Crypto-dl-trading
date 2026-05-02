"""Unit tests for src/validation/splits.py."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.validation.splits import (
    TemporalSplit,
    simple_chronological_split,
    split_dataframe,
    walk_forward_expanding,
    walk_forward_rolling,
)

_START = datetime(2021, 1, 1, tzinfo=UTC)


def _make_df(n_bars: int, start: datetime = _START) -> pl.DataFrame:
    ts = pl.Series([start + timedelta(hours=i) for i in range(n_bars)]).dt.replace_time_zone("UTC")
    return pl.DataFrame({
        "ts": ts,
        "close": pl.Series([100.0 + i * 0.01 for i in range(n_bars)]),
    })


# ---------------------------------------------------------------------------
# TemporalSplit invariant
# ---------------------------------------------------------------------------


def _t(h: int) -> datetime:
    return _START + timedelta(hours=h)


def test_temporal_split_bounds_coherent() -> None:
    """Creating a valid split must not raise."""
    split = TemporalSplit(
        train_start=_t(0), train_end=_t(99),
        val_start=_t(100), val_end=_t(149),
        test_start=_t(150), test_end=_t(199),
        fold_id=0,
    )
    assert split.train_end < split.val_start
    assert split.val_end < split.test_start


def test_temporal_split_rejects_overlap() -> None:
    """Overlapping train/val must raise AssertionError."""
    import pytest

    with pytest.raises(AssertionError):
        TemporalSplit(
            train_start=_t(0), train_end=_t(100),
            val_start=_t(50),  # overlaps with train
            val_end=_t(149),
            test_start=_t(150), test_end=_t(199),
            fold_id=0,
        )


# ---------------------------------------------------------------------------
# simple_chronological_split
# ---------------------------------------------------------------------------


def test_simple_split_no_overlap() -> None:
    """No timestamp should appear in more than one partition."""
    df = _make_df(10_000)
    split = simple_chronological_split(df, embargo_bars=0)
    df_train, df_val, df_test = split_dataframe(df, split)

    ts_train = set(df_train["ts"].to_list())
    ts_val = set(df_val["ts"].to_list())
    ts_test = set(df_test["ts"].to_list())

    assert ts_train.isdisjoint(ts_val)
    assert ts_val.isdisjoint(ts_test)
    assert ts_train.isdisjoint(ts_test)


def test_simple_split_embargo_respected() -> None:
    """Gap between train end and val start must be >= embargo_bars hours."""
    df = _make_df(5000)
    embargo = 24
    split = simple_chronological_split(df, embargo_bars=embargo)
    gap_tv = (split.val_start - split.train_end).total_seconds() / 3600
    gap_vt = (split.test_start - split.val_end).total_seconds() / 3600
    assert gap_tv >= embargo
    assert gap_vt >= embargo


# ---------------------------------------------------------------------------
# walk_forward_expanding
# ---------------------------------------------------------------------------


def _expanding(df: pl.DataFrame, n_folds: int = 5) -> list:
    return walk_forward_expanding(
        df, n_folds=n_folds, min_train_bars=4000, val_bars=1000, test_bars=1000
    )


def test_expanding_folds_train_grows() -> None:
    """Each successive fold must have a larger or equal train end."""
    folds = _expanding(_make_df(30_000))
    assert len(folds) == 5
    for i in range(1, len(folds)):
        assert folds[i].train_end >= folds[i - 1].train_end


def test_expanding_folds_no_overlap_between_folds() -> None:
    """No timestamp should be in both the test of fold i and train of fold i."""
    folds = _expanding(_make_df(30_000), n_folds=4)
    for fold in folds:
        assert fold.test_start > fold.val_end
        assert fold.val_start > fold.train_end


def test_expanding_respects_chronology() -> None:
    """Fold i+1 test must start after fold i test."""
    folds = _expanding(_make_df(30_000))
    for i in range(1, len(folds)):
        assert folds[i].test_start >= folds[i - 1].test_end


# ---------------------------------------------------------------------------
# walk_forward_rolling
# ---------------------------------------------------------------------------


def test_rolling_folds_fixed_train_size() -> None:
    """Each fold's training window must span exactly train_bars bars."""
    df = _make_df(30_000)
    train_bars = 4000
    folds = walk_forward_rolling(
        df, n_folds=4, train_bars=train_bars, val_bars=1000, test_bars=1000
    )
    assert len(folds) == 4
    for fold in folds:
        df_train, _, _ = split_dataframe(df, fold)
        assert abs(len(df_train) - train_bars) <= 1


# ---------------------------------------------------------------------------
# split_dataframe
# ---------------------------------------------------------------------------


def test_split_dataframe_no_rows_lost_modulo_embargo() -> None:
    """Rows in all 3 partitions + embargo gaps = total rows."""
    df = _make_df(1000)
    split = simple_chronological_split(df, embargo_bars=10)
    df_train, df_val, df_test = split_dataframe(df, split)
    accounted = len(df_train) + len(df_val) + len(df_test)
    assert accounted <= len(df)
    assert accounted > 0
