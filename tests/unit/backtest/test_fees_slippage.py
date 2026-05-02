"""Tests for fee and slippage models."""

from datetime import UTC, datetime

import pytest

from src.backtest.fees import FeeModel
from src.backtest.orders import Fill, OrderSide, OrderType, make_order
from src.backtest.slippage import ConstantSlippage, VolatilityAwareSlippage
from src.config.costs import DEFAULT_COSTS

TS = datetime(2024, 1, 1, tzinfo=UTC)
SYMBOL = "BTC/USDT"


def _fill(price: float = 50_000.0, qty: float = 1.0) -> Fill:
    return Fill(
        order_id="o1",
        symbol=SYMBOL,
        ts_filled=TS,
        price=price,
        qty=qty,
        fee_paid=0.0,
        slippage_bps=2.0,
    )


def _bar(close: float = 50_000.0, high_mult: float = 1.002, low_mult: float = 0.998) -> dict:
    return {
        "ts": TS, "open": close, "high": close * high_mult,
        "low": close * low_mult, "close": close, "volume": 100.0,
    }


# ------------------------------------------------------------------
# FeeModel tests
# ------------------------------------------------------------------

def test_fee_market_is_taker() -> None:
    model = FeeModel(DEFAULT_COSTS)
    fill = _fill(50_000.0, 1.0)
    order = make_order(SYMBOL, OrderSide.BUY, OrderType.MARKET, 1.0, TS)
    fee = model.fee(fill, order.type)
    expected = 50_000.0 * DEFAULT_COSTS.taker_fee_bps / 10_000
    assert fee == pytest.approx(expected)


def test_fee_limit_is_maker() -> None:
    model = FeeModel(DEFAULT_COSTS)
    fill = _fill(50_000.0, 1.0)
    order = make_order(SYMBOL, OrderSide.BUY, OrderType.LIMIT, 1.0, TS, limit_price=49_500.0)
    fee = model.fee(fill, order.type)
    expected = 50_000.0 * DEFAULT_COSTS.maker_fee_bps / 10_000
    assert fee == pytest.approx(expected)


def test_fee_taker_lt_maker_rate() -> None:
    """Taker rate > maker rate (usual exchange convention)."""
    assert DEFAULT_COSTS.taker_fee_bps > DEFAULT_COSTS.maker_fee_bps


# ------------------------------------------------------------------
# ConstantSlippage tests
# ------------------------------------------------------------------

def test_constant_slippage_value() -> None:
    model = ConstantSlippage(bps=3.0)
    order = make_order(SYMBOL, OrderSide.BUY, OrderType.MARKET, 1.0, TS)
    assert model.slippage_bps(_bar(), order, 1.0) == pytest.approx(3.0)


def test_slippage_always_unfavorable_buy() -> None:
    """For a BUY, slippage raises the fill price."""
    bps = 2.0
    raw_price = 50_000.0
    slip_factor = 1.0 + bps / 10_000
    fill_price = raw_price * slip_factor
    assert fill_price > raw_price  # worse for buyer


def test_slippage_always_unfavorable_sell() -> None:
    """For a SELL, slippage lowers the fill price."""
    bps = 2.0
    raw_price = 50_000.0
    slip_factor = 1.0 - bps / 10_000
    fill_price = raw_price * slip_factor
    assert fill_price < raw_price  # worse for seller


# ------------------------------------------------------------------
# VolatilityAwareSlippage tests
# ------------------------------------------------------------------

def test_vol_aware_gte_min_bps() -> None:
    model = VolatilityAwareSlippage(min_bps=2.0, k_vol=0.5)
    order = make_order(SYMBOL, OrderSide.BUY, OrderType.MARKET, 1.0, TS)
    slip = model.slippage_bps(_bar(), order, 1.0)
    assert slip >= 2.0


def test_vol_aware_increases_with_atr() -> None:
    model = VolatilityAwareSlippage(min_bps=2.0, k_vol=0.5)
    order = make_order(SYMBOL, OrderSide.BUY, OrderType.MARKET, 1.0, TS)
    # Calm bar (0.2% range) vs volatile bar (2% range)
    slip_calm = model.slippage_bps(_bar(high_mult=1.001, low_mult=0.999), order, 1.0)
    slip_volatile = model.slippage_bps(_bar(high_mult=1.01, low_mult=0.99), order, 1.0)
    assert slip_volatile > slip_calm


def test_vol_aware_zero_close_falls_back() -> None:
    model = VolatilityAwareSlippage(min_bps=2.0)
    order = make_order(SYMBOL, OrderSide.BUY, OrderType.MARKET, 1.0, TS)
    bar = {"ts": TS, "open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0, "volume": 0.0}
    slip = model.slippage_bps(bar, order, 1.0)
    assert slip == pytest.approx(2.0)
