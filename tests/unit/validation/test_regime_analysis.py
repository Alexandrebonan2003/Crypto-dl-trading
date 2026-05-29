"""Unit tests for src/validation/regime_analysis.py."""
from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.strategies.funding_carry.strategy import FundingCarryResult, TradeRecord
from src.validation.regime_analysis import (
    DEFAULT_REGIMES,
    RegimeAnalysisResult,
    RegimeDef,
    _filter_trades,
    _max_dd_pct,
    _sharpe,
    evaluate_by_regime,
)

# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

_FULL_START = datetime(2021, 1, 1, tzinfo=UTC)


def _make_equity_curve(
    start: datetime,
    n_days: int,
    daily_pnl: list[float],
    initial_cash: float = 10_000.0,
) -> pl.DataFrame:
    """Build a synthetic equity DataFrame (ts, equity, daily_pnl)."""
    dates = [start + timedelta(days=i) for i in range(n_days)]
    equity: list[float] = [initial_cash]
    for pnl in daily_pnl[:n_days]:
        equity.append(equity[-1] + pnl)
    equity = equity[:n_days]  # trim to n_days rows

    return pl.DataFrame(
        {
            "ts": pl.Series(dates).cast(pl.Datetime("us", "UTC")),
            "equity": equity,
            "daily_pnl": [0.0] + list(daily_pnl[: n_days - 1]),
        }
    )


def _make_trade(
    exit_date: str,
    net_pnl: float = 10.0,
    funding_income: float = 20.0,
    entry_cost: float = 5.0,
    exit_cost: float = 5.0,
    funding_was_positive: bool = True,
    hold_days: int = 12,
    symbol: str = "BTC/USDT",
) -> TradeRecord:
    return TradeRecord(
        symbol=symbol,
        entry_date="",  # always empty in engine
        exit_date=exit_date,
        hold_days=hold_days,
        notional_usd=4_000.0,
        funding_income=funding_income,
        entry_cost=entry_cost,
        exit_cost=exit_cost,
        spot_pnl=0.0,
        perp_pnl=0.0,
        net_pnl=net_pnl,
        funding_was_positive=funding_was_positive,
        n_positive_funding_days=hold_days,
        exit_reason="funding_normalized",
    )


def _make_flat_btc(
    start: datetime = _FULL_START, n_days: int = 1947, close: float = 50_000.0
) -> pl.DataFrame:
    """BTC D1 DataFrame with constant close (zero returns for beta tests)."""
    dates = [start + timedelta(days=i) for i in range(n_days)]
    return pl.DataFrame(
        {
            "ts": pl.Series(dates).cast(pl.Datetime("us", "UTC")),
            "close": [close] * n_days,
        }
    )


def _make_full_result(
    equity_curve: pl.DataFrame,
    trades: list[TradeRecord],
    symbol: str = "BTC/USDT",
) -> FundingCarryResult:
    return FundingCarryResult(
        symbol=symbol,
        equity_curve=equity_curve,
        trades=trades,
        total_funding_income=sum(t.funding_income for t in trades),
        total_fees=sum(t.entry_cost + t.exit_cost for t in trades),
        n_trades=len(trades),
        n_positive_funding_trades=sum(1 for t in trades if t.funding_was_positive),
        metadata={},
    )


# ---------------------------------------------------------------------------
# Tests for internal helpers
# ---------------------------------------------------------------------------


class TestSharpe:
    def test_flat_equity_returns_zero(self) -> None:
        eq = np.full(100, 10_000.0)
        assert _sharpe(eq) == 0.0

    def test_trending_equity_positive_sharpe(self) -> None:
        eq = np.linspace(10_000, 11_000, 200)
        assert _sharpe(eq) > 0.0

    def test_too_short_returns_zero(self) -> None:
        assert _sharpe(np.array([10_000.0, 10_100.0])) == 0.0


class TestMaxDdPct:
    def test_monotone_increase_no_drawdown(self) -> None:
        eq = np.linspace(10_000, 11_000, 100)
        assert _max_dd_pct(eq) == 0.0

    def test_drop_10_pct(self) -> None:
        eq = np.array([10_000.0, 10_000.0, 9_000.0, 9_000.0])
        dd = _max_dd_pct(eq)
        assert dd < 0.0
        assert abs(dd - (-10.0)) < 0.01

    def test_too_short_returns_zero(self) -> None:
        assert _max_dd_pct(np.array([10_000.0])) == 0.0


class TestFilterTrades:
    def test_trade_in_range_included(self) -> None:
        rd = RegimeDef("r", date(2021, 6, 1), date(2021, 12, 31), "test")
        t = _make_trade("2021-07-01")
        assert len(_filter_trades([t], rd)) == 1

    def test_trade_before_start_excluded(self) -> None:
        rd = RegimeDef("r", date(2022, 1, 1), date(2022, 12, 31), "test")
        t = _make_trade("2021-12-31")
        assert len(_filter_trades([t], rd)) == 0

    def test_trade_after_end_excluded(self) -> None:
        rd = RegimeDef("r", date(2021, 1, 1), date(2021, 12, 31), "test")
        t = _make_trade("2022-01-01")
        assert len(_filter_trades([t], rd)) == 0

    def test_trade_on_boundary_dates_included(self) -> None:
        rd = RegimeDef("r", date(2022, 1, 1), date(2022, 12, 31), "test")
        t_start = _make_trade("2022-01-01")
        t_end = _make_trade("2022-12-31")
        result = _filter_trades([t_start, t_end], rd)
        assert len(result) == 2

    def test_empty_exit_date_skipped(self) -> None:
        rd = RegimeDef("r", date(2021, 1, 1), date(2021, 12, 31), "test")
        t = _make_trade("")
        assert len(_filter_trades([t], rd)) == 0

    def test_malformed_exit_date_skipped(self) -> None:
        rd = RegimeDef("r", date(2021, 1, 1), date(2021, 12, 31), "test")
        t = _make_trade("not-a-date")
        assert len(_filter_trades([t], rd)) == 0


# ---------------------------------------------------------------------------
# Tests for evaluate_by_regime
# ---------------------------------------------------------------------------


class TestEvaluateByRegime:
    def _make_multi_year_equity(self, n_days: int = 1947) -> pl.DataFrame:
        """Flat equity curve spanning 2021-2026."""
        return _make_equity_curve(_FULL_START, n_days, [0.0] * n_days)

    def test_returns_regime_analysis_result(self) -> None:
        ec = self._make_multi_year_equity()
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        assert isinstance(out, RegimeAnalysisResult)
        assert out.symbol == "BTC/USDT"

    def test_default_five_regimes(self) -> None:
        ec = self._make_multi_year_equity()
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        assert out.n_regimes_total == 5
        assert len(out.regimes) == 5

    def test_regime_names_match_defs(self) -> None:
        ec = self._make_multi_year_equity()
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        names = {r.regime for r in out.regimes}
        expected = {rd.name for rd in DEFAULT_REGIMES}
        assert names == expected

    def test_flat_equity_is_not_positive(self) -> None:
        ec = self._make_multi_year_equity()
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        for r in out.regimes:
            if r.n_days > 0:
                assert not r.is_positive

    def test_growing_equity_is_positive(self) -> None:
        # Simulate equity that grows by $1/day for 5 years
        n = 1947
        daily = [1.0] * n
        ec = _make_equity_curve(_FULL_START, n, daily)
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        for r in out.regimes:
            if r.n_days > 0:
                assert r.is_positive

    def test_gate_pass_three_positive(self) -> None:
        # Bull, bear, range regimes get positive PnL; recovery, latest stay flat
        # We'll use a step-up equity approach
        n = 1947
        daily = [0.0] * n
        # Add $50 in 2021 (bull): days 0-364
        for i in range(0, 365):
            daily[i] = 50.0 / 365
        # Add $50 in 2022 (bear): days 365-729
        for i in range(365, 730):
            daily[i] = 50.0 / 365
        # Add $50 in range_2023 (2023-01-01 to 2023-10-31): days 730-1033
        for i in range(730, 1034):
            daily[i] = 50.0 / 304
        ec = _make_equity_curve(_FULL_START, n, daily)
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        assert out.n_regimes_positive >= 3
        assert out.gate_pass

    def test_gate_fail_one_positive(self) -> None:
        # Only 2021 gets positive PnL
        n = 1947
        daily = [0.0] * n
        for i in range(0, 365):
            daily[i] = 50.0 / 365
        ec = _make_equity_curve(_FULL_START, n, daily)
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        assert out.n_regimes_positive < 3
        assert not out.gate_pass

    def test_n_trades_per_regime_correct(self) -> None:
        ec = self._make_multi_year_equity()
        trades = [
            _make_trade("2021-07-01"),
            _make_trade("2021-11-01"),
            _make_trade("2022-05-01"),
        ]
        result = _make_full_result(ec, trades)
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)

        bull = next(r for r in out.regimes if r.regime == "bull_2021")
        bear = next(r for r in out.regimes if r.regime == "bear_2022")
        assert bull.n_trades == 2
        assert bear.n_trades == 1

    def test_hit_rate_nan_when_no_trades(self) -> None:
        ec = self._make_multi_year_equity()
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        for r in out.regimes:
            assert math.isnan(r.hit_rate_pct)

    def test_hit_rate_100_pct_all_winners(self) -> None:
        ec = self._make_multi_year_equity()
        trades = [_make_trade("2021-07-01", net_pnl=10.0)]
        result = _make_full_result(ec, trades)
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        bull = next(r for r in out.regimes if r.regime == "bull_2021")
        assert bull.hit_rate_pct == pytest.approx(100.0)

    def test_hit_rate_0_pct_all_losers(self) -> None:
        ec = self._make_multi_year_equity()
        trades = [_make_trade("2021-07-01", net_pnl=-5.0)]
        result = _make_full_result(ec, trades)
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        bull = next(r for r in out.regimes if r.regime == "bull_2021")
        assert bull.hit_rate_pct == pytest.approx(0.0)

    def test_funding_income_aggregated(self) -> None:
        ec = self._make_multi_year_equity()
        trades = [
            _make_trade("2021-06-01", funding_income=30.0),
            _make_trade("2021-09-01", funding_income=50.0),
        ]
        result = _make_full_result(ec, trades)
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        bull = next(r for r in out.regimes if r.regime == "bull_2021")
        assert bull.funding_income_usd == pytest.approx(80.0)

    def test_fees_aggregated(self) -> None:
        ec = self._make_multi_year_equity()
        trades = [
            _make_trade("2021-06-01", entry_cost=5.0, exit_cost=5.0),
            _make_trade("2021-09-01", entry_cost=6.0, exit_cost=6.0),
        ]
        result = _make_full_result(ec, trades)
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        bull = next(r for r in out.regimes if r.regime == "bull_2021")
        assert bull.fees_usd == pytest.approx(22.0)

    def test_no_data_in_regime_returns_zero_days(self) -> None:
        # Equity only covers 2021
        n = 365
        ec = _make_equity_curve(_FULL_START, n, [0.0] * n)
        result = _make_full_result(ec, [])
        btc = _make_flat_btc(n_days=365)
        # Only ONE regime def that's outside the data range
        custom_rd = [RegimeDef("far_future", date(2030, 1, 1), date(2030, 12, 31), "test")]
        out = evaluate_by_regime(result, btc, regime_defs=custom_rd)
        assert out.regimes[0].n_days == 0
        assert not out.regimes[0].is_positive

    def test_custom_regime_defs(self) -> None:
        ec = self._make_multi_year_equity()
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        custom = [
            RegimeDef("q1_2021", date(2021, 1, 1), date(2021, 3, 31), "Q1 2021"),
            RegimeDef("q2_2021", date(2021, 4, 1), date(2021, 6, 30), "Q2 2021"),
        ]
        out = evaluate_by_regime(result, btc, regime_defs=custom)
        assert out.n_regimes_total == 2
        assert {r.regime for r in out.regimes} == {"q1_2021", "q2_2021"}

    def test_gate_threshold_respected(self) -> None:
        # 3 positive regimes: should pass with threshold=3 but fail with threshold=4
        n = 1947
        daily = [2.0] * n  # positive everywhere
        ec = _make_equity_curve(_FULL_START, n, daily)
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out3 = evaluate_by_regime(result, btc, gate_threshold=3)
        out6 = evaluate_by_regime(result, btc, gate_threshold=6)
        assert out3.gate_pass
        assert not out6.gate_pass

    def test_total_return_pct_correct(self) -> None:
        # +$100 on $10_000 in 2021 window
        n = 1947
        daily = [0.0] * n
        # 2021 spans days 0-364 (365 days)
        for i in range(365):
            daily[i] = 100.0 / 365
        ec = _make_equity_curve(_FULL_START, n, daily)
        result = _make_full_result(ec, [])
        btc = _make_flat_btc()
        out = evaluate_by_regime(result, btc)
        bull = next(r for r in out.regimes if r.regime == "bull_2021")
        # Should be close to +1% (100/10000)
        assert 0.5 < bull.total_return_pct < 1.5
