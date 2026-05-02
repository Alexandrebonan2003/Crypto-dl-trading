"""Tests for order, fill, and trade data structures."""

from datetime import UTC, datetime

import pytest

from src.backtest.orders import (
    Fill,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioSnapshot,
    make_order,
    make_trade,
)

TS = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)


def _fill(order_id: str, price: float = 50_000.0, qty: float = 1.0) -> Fill:
    return Fill(
        order_id=order_id,
        symbol="BTC/USDT",
        ts_filled=TS,
        price=price,
        qty=qty,
        fee_paid=price * qty * 0.00075,
        slippage_bps=2.0,
    )


def test_make_order_defaults() -> None:
    order = make_order("BTC/USDT", OrderSide.BUY, OrderType.MARKET, qty=1.0, ts_created=TS)
    assert order.status == OrderStatus.PENDING
    assert order.limit_price is None
    assert order.stop_price is None
    assert len(order.id) > 0


def test_make_order_limit() -> None:
    order = make_order(
        "BTC/USDT",
        OrderSide.BUY,
        OrderType.LIMIT,
        qty=0.5,
        ts_created=TS,
        limit_price=49_000.0,
    )
    assert order.limit_price == 49_000.0
    assert order.type == OrderType.LIMIT


def test_order_is_frozen() -> None:
    order = make_order("BTC/USDT", OrderSide.BUY, OrderType.MARKET, qty=1.0, ts_created=TS)
    with pytest.raises((AttributeError, TypeError)):
        order.qty = 2.0  # type: ignore[misc]


def test_fill_is_frozen() -> None:
    fill = _fill("order-1")
    with pytest.raises((AttributeError, TypeError)):
        fill.price = 99_000.0  # type: ignore[misc]


def test_trade_pnl_net_buy_winner() -> None:
    entry = _fill("o1", price=50_000.0, qty=1.0)
    exit_ = _fill("o2", price=55_000.0, qty=1.0)
    trade = make_trade("BTC/USDT", OrderSide.BUY, qty=1.0, entry_fill=entry)
    trade.exit_fill = exit_
    trade.status = "closed"

    assert trade.pnl_net is not None
    assert trade.pnl_net > 0
    assert trade.is_winner is True


def test_trade_pnl_net_buy_loser() -> None:
    entry = _fill("o1", price=55_000.0, qty=1.0)
    exit_ = _fill("o2", price=50_000.0, qty=1.0)
    trade = make_trade("BTC/USDT", OrderSide.BUY, qty=1.0, entry_fill=entry)
    trade.exit_fill = exit_
    trade.status = "closed"

    assert trade.pnl_net is not None
    assert trade.pnl_net < 0
    assert trade.is_winner is False


def test_trade_pnl_open_returns_none() -> None:
    entry = _fill("o1")
    trade = make_trade("BTC/USDT", OrderSide.BUY, qty=1.0, entry_fill=entry)
    assert trade.pnl_net is None
    assert trade.is_winner is None


def test_trade_pnl_net_sell() -> None:
    # Short: enter at 55k, exit at 50k → profit
    entry = _fill("o1", price=55_000.0, qty=1.0)
    exit_ = _fill("o2", price=50_000.0, qty=1.0)
    trade = make_trade("BTC/USDT", OrderSide.SELL, qty=1.0, entry_fill=entry)
    trade.exit_fill = exit_
    trade.status = "closed"

    assert trade.pnl_net is not None
    assert trade.pnl_net > 0
    assert trade.is_winner is True


def test_portfolio_snapshot_fields() -> None:
    snap = PortfolioSnapshot(
        ts=TS,
        cash=9_000.0,
        equity=10_000.0,
        unrealized_pnl=1_000.0,
        realized_pnl=500.0,
        n_positions=1,
    )
    assert snap.equity == 10_000.0
    assert snap.n_positions == 1
