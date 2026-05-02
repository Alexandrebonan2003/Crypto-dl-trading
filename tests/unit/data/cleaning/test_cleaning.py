"""Unit tests for src/data/cleaning/align.py and gaps.py."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.data.cleaning.align import align_to_grid, build_h1_grid
from src.data.cleaning.gaps import detect_gaps, fill_strategy, report_gaps
from tests.fixtures.ohlcv_toy import make_ohlcv

_START = datetime(2021, 1, 1, 0, tzinfo=UTC)
_END = datetime(2021, 1, 1, 5, tzinfo=UTC)  # 6 bars


# ---------------------------------------------------------------------------
# build_h1_grid
# ---------------------------------------------------------------------------


def test_build_h1_grid_bounds() -> None:
    grid = build_h1_grid(_START, _END)
    assert len(grid) == 6
    assert grid["ts"][0] == _START
    assert grid["ts"][-1] == _END


def test_build_h1_grid_no_gaps() -> None:
    grid = build_h1_grid(_START, _END)
    diffs = grid["ts"].diff().drop_nulls()
    one_hour = timedelta(hours=1)
    assert all(d == one_hour for d in diffs.to_list())


def test_build_h1_grid_single_point() -> None:
    grid = build_h1_grid(_START, _START)
    assert len(grid) == 1


# ---------------------------------------------------------------------------
# align_to_grid
# ---------------------------------------------------------------------------


def test_align_to_grid_left_join() -> None:
    """Missing bars in df should appear as nulls after alignment."""
    grid = build_h1_grid(_START, _END)
    # df has only 3 of the 6 bars
    df = make_ohlcv(n_bars=3, start=_START)
    aligned = align_to_grid(df, grid)
    assert len(aligned) == 6
    # Last 3 rows have nulls
    assert aligned["close"][3] is None


def test_align_to_grid_all_present() -> None:
    """When df covers all grid bars, no nulls should appear."""
    grid = build_h1_grid(_START, _END)
    df = make_ohlcv(n_bars=6, start=_START)
    aligned = align_to_grid(df, grid)
    assert len(aligned) == 6
    assert aligned["close"].is_null().sum() == 0


# ---------------------------------------------------------------------------
# detect_gaps
# ---------------------------------------------------------------------------


def test_detect_gaps_synthetic_three_gaps() -> None:
    """Synthetically introduce 3 gaps and verify detection."""
    # Build 10 bars with gaps at positions 2 (1h), 5 (2h), 8 (1h)
    start = _START
    timestamps = [
        start,
        start + timedelta(hours=1),
        # gap of 1h here → position 2 missing
        start + timedelta(hours=3),
        start + timedelta(hours=4),
        start + timedelta(hours=5),
        # gap of 2h here → positions 6-7 missing
        start + timedelta(hours=8),
        start + timedelta(hours=9),
        # gap of 1h here → position 10 missing
        start + timedelta(hours=11),
    ]
    df = pl.DataFrame({"ts": pl.Series(timestamps).dt.replace_time_zone("UTC")})
    gaps = detect_gaps(df)
    assert len(gaps) == 3
    assert gaps[0].duration_hours == 1
    assert gaps[1].duration_hours == 2
    assert gaps[2].duration_hours == 1


def test_detect_gaps_none_when_complete() -> None:
    df = make_ohlcv(n_bars=5, start=_START)
    gaps = detect_gaps(df)
    assert gaps == []


def test_detect_gaps_empty_df() -> None:
    df = pl.DataFrame({"ts": pl.Series([], dtype=pl.Datetime("us", "UTC"))})
    assert detect_gaps(df) == []


# ---------------------------------------------------------------------------
# fill_strategy
# ---------------------------------------------------------------------------


def test_fill_ffill_respects_max_hours() -> None:
    """A gap longer than max_hours should NOT be forward-filled beyond the limit."""
    grid = build_h1_grid(_START, _START + timedelta(hours=29))
    df = make_ohlcv(n_bars=1, start=_START)  # only the first bar has data
    aligned = align_to_grid(df, grid)

    filled = fill_strategy(aligned, col="close", strategy="ffill", max_hours=24)
    # The bar at index 24 (24h after) should still have a value
    assert filled["close"][24] is not None
    # The bar at index 25 (25h after) must be null (beyond max_hours)
    assert filled["close"][25] is None


def test_fill_adds_imputed_columns() -> None:
    """Filled result should contain _is_imputed and _imputed_age_hours columns."""
    grid = build_h1_grid(_START, _START + timedelta(hours=5))
    df = make_ohlcv(n_bars=2, start=_START)
    aligned = align_to_grid(df, grid)
    filled = fill_strategy(aligned, col="close", strategy="ffill", max_hours=10)
    assert "close_is_imputed" in filled.columns
    assert "close_imputed_age_hours" in filled.columns


def test_fill_zero_strategy() -> None:
    grid = build_h1_grid(_START, _START + timedelta(hours=3))
    df = make_ohlcv(n_bars=1, start=_START)
    aligned = align_to_grid(df, grid)
    filled = fill_strategy(aligned, col="volume", strategy="zero", max_hours=100)
    assert (filled["volume"].drop_nulls() >= 0).all()


def test_fill_leave_null_strategy() -> None:
    grid = build_h1_grid(_START, _START + timedelta(hours=3))
    df = make_ohlcv(n_bars=1, start=_START)
    aligned = align_to_grid(df, grid)
    filled = fill_strategy(aligned, col="close", strategy="leave_null", max_hours=100)
    # Rows 1-3 should remain null
    assert filled["close"][1] is None


# ---------------------------------------------------------------------------
# report_gaps
# ---------------------------------------------------------------------------


def test_coverage_pct_five_percent_gaps() -> None:
    """DataFrame with 5% null rows should report coverage close to 95%."""
    n_total = 100
    n_missing = 5
    grid = build_h1_grid(_START, _START + timedelta(hours=n_total - 1))
    df = make_ohlcv(n_bars=n_total - n_missing, start=_START)
    aligned = align_to_grid(df, grid)
    report = report_gaps(aligned)
    assert abs(report.coverage_pct - 95.0) < 1.0


def test_report_gaps_no_gaps() -> None:
    df = make_ohlcv(n_bars=10, start=_START)
    grid = build_h1_grid(_START, _START + timedelta(hours=9))
    aligned = align_to_grid(df, grid)
    report = report_gaps(aligned)
    assert report.total_missing_hours == 0
    assert report.coverage_pct == pytest.approx(100.0)
