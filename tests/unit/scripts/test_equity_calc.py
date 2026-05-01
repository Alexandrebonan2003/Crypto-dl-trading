"""Unit tests for pure functions in scripts/demo_buyhold.py."""

import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.demo_buyhold import compute_equity, compute_max_drawdown


def test_equity_starts_at_initial_cash() -> None:
    close = pl.Series([100.0, 110.0, 120.0])
    equity = compute_equity(close, initial_cash=1000.0)
    assert equity[0] == pytest.approx(1000.0)


def test_equity_proportional_to_close() -> None:
    close = pl.Series([100.0, 200.0])
    equity = compute_equity(close, initial_cash=1.0)
    assert equity[-1] == pytest.approx(2.0)


def test_equity_flat_market() -> None:
    close = pl.Series([50.0, 50.0, 50.0])
    equity = compute_equity(close, initial_cash=100.0)
    assert all(v == pytest.approx(100.0) for v in equity.to_list())


def test_max_drawdown_no_drawdown() -> None:
    equity = pl.Series([1.0, 2.0, 3.0, 4.0])
    dd = compute_max_drawdown(equity)
    assert dd == pytest.approx(0.0)


def test_max_drawdown_v_shape() -> None:
    # Peak at 100, drops to 50 (50% drawdown), recovers to 100
    equity = pl.Series([100.0, 80.0, 50.0, 70.0, 100.0])
    dd = compute_max_drawdown(equity)
    assert dd == pytest.approx(-0.5)


def test_max_drawdown_monotone_down() -> None:
    equity = pl.Series([100.0, 90.0, 80.0, 70.0])
    dd = compute_max_drawdown(equity)
    assert dd == pytest.approx(-0.3)


def test_equity_length_matches_input() -> None:
    close = pl.Series([10.0, 20.0, 15.0, 25.0, 30.0])
    equity = compute_equity(close)
    assert len(equity) == len(close)
