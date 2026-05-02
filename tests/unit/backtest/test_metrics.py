"""Tests for performance metrics."""

import math
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from src.backtest.engine import BacktestResult
from src.backtest.metrics import (
    calmar_ratio,
    compute_all,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    total_return,
    win_rate,
)

UTC = UTC
START = datetime(2024, 1, 1, tzinfo=UTC)


def _ec(values: list[float]) -> pl.DataFrame:
    """Build a minimal equity curve DataFrame."""
    ts = [START + timedelta(hours=i) for i in range(len(values))]
    n = len(values)
    return pl.DataFrame({
        "ts": ts, "equity": values, "cash": values,
        "unrealized": [0.0] * n, "realized": [0.0] * n,
    })


def _make_trade(pnl: float) -> object:
    """Fake trade with pnl_net."""
    class _FakeTrade:
        def __init__(self, p: float) -> None:
            self.pnl_net: float | None = p
            self.status = "closed"
    return _FakeTrade(pnl)


# ------------------------------------------------------------------
# total_return
# ------------------------------------------------------------------

def test_total_return_positive() -> None:
    ec = _ec([10_000, 11_000])
    assert total_return(ec) == pytest.approx(0.10)


def test_total_return_negative() -> None:
    ec = _ec([10_000, 9_000])
    assert total_return(ec) == pytest.approx(-0.10)


# ------------------------------------------------------------------
# Sharpe ratio
# ------------------------------------------------------------------

def test_sharpe_constant_return() -> None:
    """Constant positive return → Sharpe > 0."""
    values = [10_000.0 * (1.0001 ** i) for i in range(100)]
    ec = _ec(values)
    sr = sharpe_ratio(ec, freq_per_year=100)  # 100 bars = 1 "year"
    assert sr > 0


def test_sharpe_flat_returns_zero() -> None:
    """Flat equity → zero returns → Sharpe = 0."""
    ec = _ec([10_000.0] * 50)
    assert sharpe_ratio(ec) == pytest.approx(0.0)


# ------------------------------------------------------------------
# Max drawdown
# ------------------------------------------------------------------

def test_max_drawdown_v_shape() -> None:
    """Peak at 10k, trough at 5k → DD = 50%."""
    values = [10_000, 9_000, 8_000, 7_000, 5_000, 6_000, 8_000, 10_000]
    ec = _ec(values)
    mdd, peak_ts, trough_ts = max_drawdown(ec)
    assert mdd == pytest.approx(0.5)
    assert peak_ts is not None
    assert trough_ts is not None
    assert trough_ts > peak_ts


def test_max_drawdown_monotone_up() -> None:
    """Monotonically rising equity → DD = 0."""
    ec = _ec([10_000 + i * 100 for i in range(20)])
    mdd, _, _ = max_drawdown(ec)
    assert mdd == pytest.approx(0.0)


# ------------------------------------------------------------------
# Calmar
# ------------------------------------------------------------------

def test_calmar_negative_cagr() -> None:
    """Negative CAGR → Calmar < 0."""
    # Declining equity over full year
    n = 8760
    values = [10_000.0 * (0.9999 ** i) for i in range(n)]
    ec = _ec(values)
    cal = calmar_ratio(ec, freq_per_year=n)
    assert cal < 0


# ------------------------------------------------------------------
# Profit factor
# ------------------------------------------------------------------

def test_profit_factor_winning_set() -> None:
    """5 winning trades only → PF = inf."""
    trades = [_make_trade(100.0) for _ in range(5)]
    pf = profit_factor(trades)
    assert pf == float("inf")


def test_profit_factor_mixed() -> None:
    """2 winners (200 each) vs 1 loser (100) → PF = 4."""
    trades = [_make_trade(200.0), _make_trade(200.0), _make_trade(-100.0)]
    pf = profit_factor(trades)
    assert pf == pytest.approx(4.0)


# ------------------------------------------------------------------
# Win rate
# ------------------------------------------------------------------

def test_win_rate_all_winners() -> None:
    trades = [_make_trade(100.0)] * 5
    assert win_rate(trades) == pytest.approx(1.0)


def test_win_rate_no_trades() -> None:
    assert math.isnan(win_rate([]))


def test_profit_factor_no_closed_trades() -> None:
    """No closed trades → profit factor is not applicable (nan)."""
    assert math.isnan(profit_factor([]))


# ------------------------------------------------------------------
# compute_all
# ------------------------------------------------------------------

def test_compute_all_returns_report() -> None:
    ec = _ec([10_000 + i * 10 for i in range(100)])
    result = BacktestResult(equity_curve=ec, trades=[], orders=[], fills=[], metadata={})
    report = compute_all(result, freq_per_year=100)
    assert report.total_return > 0
    assert report.n_trades == 0
