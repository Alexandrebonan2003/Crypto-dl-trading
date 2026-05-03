"""Tests for volatility-targeted position sizing."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from src.risk.vol_sizing import VolSizedDLStrategy, vol_target_fraction


def test_vol_target_fraction_basic() -> None:
    """target / realized = expected fraction."""
    frac = vol_target_fraction(0.15, 0.30, max_fraction=0.95, min_fraction=0.05)
    assert frac == pytest.approx(0.50)


def test_vol_target_fraction_capped() -> None:
    """Low vol → fraction capped at max_fraction."""
    frac = vol_target_fraction(0.15, 0.01, max_fraction=0.95)
    assert frac == pytest.approx(0.95)


def test_vol_target_fraction_min() -> None:
    """Zero vol → min_fraction returned."""
    frac = vol_target_fraction(0.15, 0.0, min_fraction=0.05)
    assert frac == pytest.approx(0.05)


def test_vol_target_fraction_high_vol_reduces_size() -> None:
    """Higher realized vol → smaller fraction."""
    frac_low = vol_target_fraction(0.15, 0.10)
    frac_high = vol_target_fraction(0.15, 0.40)
    assert frac_low > frac_high


def _make_preds(n: int = 50, prob: float = 0.70) -> pl.DataFrame:
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame({"ts": ts, "prob_up": [prob] * n})


def _make_vol_data(n: int = 50, vol: float = 0.30) -> pl.DataFrame:
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame({"ts": ts, "realized_vol_std_24h": [vol] * n})


def test_vol_sized_strategy_buys_on_signal(tmp_path) -> None:
    """Signal ≥ threshold_long triggers a BUY order."""
    from src.backtest.portfolio import Portfolio
    from src.config.costs import DEFAULT_COSTS

    preds = _make_preds(prob=0.70)
    vol_data = _make_vol_data()
    strat = VolSizedDLStrategy(preds, vol_data, "BTC/USDT", threshold_long=0.55)

    portfolio = Portfolio(10_000.0, DEFAULT_COSTS)
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    bar = {"open": 40000.0, "high": 40100.0, "low": 39900.0, "close": 40000.0, "volume": 1.0}
    orders = strat.on_bar(ts, bar, portfolio, [])
    assert len(orders) == 1
    assert orders[0].side.value == "BUY"


def test_vol_sized_strategy_no_order_neutral(tmp_path) -> None:
    """Neutral signal (prob in band) produces no orders."""
    from src.backtest.portfolio import Portfolio
    from src.config.costs import DEFAULT_COSTS

    preds = _make_preds(prob=0.50)  # neutral
    vol_data = _make_vol_data()
    strat = VolSizedDLStrategy(
        preds, vol_data, "BTC/USDT", threshold_long=0.55, threshold_short=0.45
    )

    portfolio = Portfolio(10_000.0, DEFAULT_COSTS)
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    bar = {"open": 40000.0, "high": 40100.0, "low": 39900.0, "close": 40000.0, "volume": 1.0}
    orders = strat.on_bar(ts, bar, portfolio, [])
    assert len(orders) == 0


def test_vol_sized_strategy_smaller_position_high_vol() -> None:
    """High vol → position_pct is smaller → qty is smaller."""
    from src.backtest.portfolio import Portfolio
    from src.config.costs import DEFAULT_COSTS

    n = 10
    ts_list = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]
    preds = pl.DataFrame({"ts": ts_list, "prob_up": [0.70] * n})

    low_vol = pl.DataFrame({"ts": ts_list, "realized_vol_std_24h": [0.05] * n})   # 5%
    high_vol = pl.DataFrame({"ts": ts_list, "realized_vol_std_24h": [0.80] * n})  # 80%

    strat_low = VolSizedDLStrategy(preds, low_vol, "BTC/USDT", target_vol_annual=0.15)
    strat_high = VolSizedDLStrategy(preds, high_vol, "BTC/USDT", target_vol_annual=0.15)

    ts = datetime(2024, 1, 1, tzinfo=UTC)
    bar = {"close": 40000.0}

    port_low = Portfolio(10_000.0, DEFAULT_COSTS)
    port_high = Portfolio(10_000.0, DEFAULT_COSTS)
    orders_low = strat_low.on_bar(ts, bar, port_low, [])
    orders_high = strat_high.on_bar(ts, bar, port_high, [])

    assert len(orders_low) == 1
    assert len(orders_high) == 1
    assert orders_low[0].qty > orders_high[0].qty
