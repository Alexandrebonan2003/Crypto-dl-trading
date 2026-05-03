"""Tests for D1 perpetual-futures backtest engine."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from src.backtest.cost_model import D1_DIRECTIONAL_COSTS
from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.perp_engine import (
    PerpBacktestEngine,
    PerpPortfolio,
)


def _make_d1(n: int = 10, base_price: float = 40_000.0) -> pl.DataFrame:
    """Create a minimal D1 OHLCV DataFrame."""
    start = date(2022, 1, 1)
    from datetime import timedelta

    dates = [start + timedelta(days=i) for i in range(n)]
    prices = [base_price + i * 100.0 for i in range(n)]
    return pl.DataFrame(
        {
            "date": pl.Series(dates, dtype=pl.Date),
            "open": pl.Series([p - 50.0 for p in prices], dtype=pl.Float64),
            "high": pl.Series([p + 200.0 for p in prices], dtype=pl.Float64),
            "low": pl.Series([p - 200.0 for p in prices], dtype=pl.Float64),
            "close": pl.Series(prices, dtype=pl.Float64),
            "volume": pl.Series([1000.0] * n, dtype=pl.Float64),
        }
    )


class _BuyHoldD1:
    """Simple buy & hold for D1 testing."""

    def __init__(self, symbol: str = "BTC/USDT") -> None:
        self._symbol = symbol
        self._bought = False

    def on_bar(
        self, dt: date, bar: dict, portfolio: PerpPortfolio, pending_orders: list[Order]
    ) -> list[Order]:
        if not self._bought and portfolio.cash > 0:
            self._bought = True
            qty = portfolio.cash * 0.99 / bar["close"]
            ts = datetime(dt.year, dt.month, dt.day, tzinfo=UTC)
            return [make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)]
        return []


class _DoNothingD1:
    def on_bar(
        self, dt: date, bar: dict, portfolio: PerpPortfolio, pending_orders: list[Order]
    ) -> list[Order]:
        return []


class TestPerpPortfolio:
    def test_equity_equals_cash_when_no_position(self) -> None:
        p = PerpPortfolio(10_000.0, D1_DIRECTIONAL_COSTS)
        assert p.equity() == pytest.approx(10_000.0)

    def test_apply_buy_fill_reduces_cash(self) -> None:
        from datetime import datetime

        from src.backtest.orders import Fill

        p = PerpPortfolio(10_000.0, D1_DIRECTIONAL_COSTS)
        fill = Fill(
            order_id="1",
            symbol="BTC/USDT",
            ts_filled=datetime(2022, 1, 1, tzinfo=UTC),
            price=40_000.0,
            qty=0.1,
            fee_paid=30.0,
            slippage_bps=2.0,
        )
        p.apply_fill(fill, OrderSide.BUY)
        # cash reduced by fee only (perp: no notional deducted from cash directly)
        assert p.cash < 10_000.0

    def test_funding_long_pays(self) -> None:
        from datetime import datetime

        from src.backtest.orders import Fill

        p = PerpPortfolio(10_000.0, D1_DIRECTIONAL_COSTS)
        fill = Fill(
            order_id="1",
            symbol="BTC/USDT",
            ts_filled=datetime(2022, 1, 1, tzinfo=UTC),
            price=40_000.0,
            qty=0.1,
            fee_paid=0.0,
            slippage_bps=0.0,
        )
        p.apply_fill(fill, OrderSide.BUY)
        p.mark_to_market({"BTC/USDT": 40_000.0})
        cash_before = p.cash
        p.settle_funding("BTC/USDT", 0.0001)
        # Long pays funding → cash decreases
        assert p.cash < cash_before


class TestPerpBacktestEngine:
    def test_equity_curve_has_correct_length(self) -> None:
        data = _make_d1(10)
        engine = PerpBacktestEngine(data, _DoNothingD1(), D1_DIRECTIONAL_COSTS, "BTC/USDT")
        result = engine.run()
        assert result.equity_curve.height == 10

    def test_buyhold_equity_positive(self) -> None:
        data = _make_d1(10)
        engine = PerpBacktestEngine(
            data, _BuyHoldD1(), D1_DIRECTIONAL_COSTS, "BTC/USDT", initial_cash=10_000.0
        )
        result = engine.run()
        final_equity = result.equity_curve["equity"][-1]
        assert float(final_equity) > 0.0

    def test_donoting_equity_unchanged(self) -> None:
        data = _make_d1(5)
        engine = PerpBacktestEngine(data, _DoNothingD1(), D1_DIRECTIONAL_COSTS, "BTC/USDT")
        result = engine.run()
        # No trades, no fees, no funding (no position) → equity remains 10000
        # But funding is settled even with no position (payment = 0)
        assert float(result.equity_curve["equity"][-1]) == pytest.approx(10_000.0)

    def test_equity_curve_columns(self) -> None:
        result = PerpBacktestEngine(
            _make_d1(3), _DoNothingD1(), D1_DIRECTIONAL_COSTS, "BTC/USDT"
        ).run()
        assert "date" in result.equity_curve.columns
        assert "equity" in result.equity_curve.columns
        assert "funding_paid" in result.equity_curve.columns

    def test_reproducibility(self) -> None:
        data = _make_d1(10)
        r1 = PerpBacktestEngine(data, _BuyHoldD1(), D1_DIRECTIONAL_COSTS, "BTC/USDT").run()
        r2 = PerpBacktestEngine(data, _BuyHoldD1(), D1_DIRECTIONAL_COSTS, "BTC/USDT").run()
        eq1 = r1.equity_curve["equity"].to_list()
        eq2 = r2.equity_curve["equity"].to_list()
        assert eq1 == pytest.approx(eq2)

    def test_orders_logged(self) -> None:
        data = _make_d1(5)
        result = PerpBacktestEngine(
            data, _BuyHoldD1(), D1_DIRECTIONAL_COSTS, "BTC/USDT"
        ).run()
        assert len(result.orders) >= 1
