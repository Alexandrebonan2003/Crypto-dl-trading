"""Tests for Portfolio bookkeeping."""

from datetime import UTC, datetime

import pytest

from src.backtest.orders import Fill, OrderSide
from src.backtest.portfolio import Portfolio
from src.config.costs import DEFAULT_COSTS

TS = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
TS2 = datetime(2024, 1, 1, 13, 0, tzinfo=UTC)


def _fill(order_id: str, price: float, qty: float, side: OrderSide) -> Fill:
    notional = price * qty
    fee = notional * DEFAULT_COSTS.taker_fee_bps / 10_000
    return Fill(
        order_id=order_id,
        symbol="BTC/USDT",
        ts_filled=TS,
        price=price,
        qty=qty,
        fee_paid=fee,
        slippage_bps=DEFAULT_COSTS.slippage_bps_min,
    )


def test_round_trip_buy_sell_pnl() -> None:
    """Buy 1 BTC @ 50k, sell @ 55k. PnL net = 5000 - fees."""
    port = Portfolio(initial_cash_usd=100_000.0, costs=DEFAULT_COSTS)

    buy_fill = _fill("o1", price=50_000.0, qty=1.0, side=OrderSide.BUY)
    port.apply_fill(buy_fill, OrderSide.BUY)

    sell_fill = _fill("o2", price=55_000.0, qty=1.0, side=OrderSide.SELL)
    port.apply_fill(sell_fill, OrderSide.SELL)

    assert len(port.closed_trades) == 1
    trade = port.closed_trades[0]
    assert trade.pnl_net is not None
    # Gross = 5000, fees ~ 2 * 50000 * 0.00075 = 75 USD total
    assert trade.pnl_net == pytest.approx(5000.0 - buy_fill.fee_paid - sell_fill.fee_paid, abs=1e-6)
    assert trade.is_winner is True


def test_partial_fill_qty_correct() -> None:
    """Buy 2 BTC in two 1-BTC fills — position should be 2."""
    port = Portfolio(initial_cash_usd=200_000.0, costs=DEFAULT_COSTS)

    port.apply_fill(_fill("o1", 50_000.0, 1.0, OrderSide.BUY), OrderSide.BUY)
    port.apply_fill(_fill("o2", 51_000.0, 1.0, OrderSide.BUY), OrderSide.BUY)

    pos = port.positions.get("BTC/USDT")
    assert pos is not None
    assert pos.qty_net == pytest.approx(2.0)


def test_mark_to_market_unrealized_pnl() -> None:
    """Buy 1 BTC @ 50k, mark at 52k → unrealized = 2000."""
    port = Portfolio(initial_cash_usd=100_000.0, costs=DEFAULT_COSTS)
    port.apply_fill(_fill("o1", 50_000.0, 1.0, OrderSide.BUY), OrderSide.BUY)

    port.mark_to_market({"BTC/USDT": 52_000.0})

    pos = port.positions["BTC/USDT"]
    assert pos.unrealized_pnl == pytest.approx(2_000.0)


def test_equity_invariant_holds() -> None:
    """Equity = cash + market_value (qty × mark). check_invariant must not raise."""
    port = Portfolio(initial_cash_usd=100_000.0, costs=DEFAULT_COSTS)
    port.apply_fill(_fill("o1", 50_000.0, 1.0, OrderSide.BUY), OrderSide.BUY)
    port.mark_to_market({"BTC/USDT": 53_000.0})

    port.check_invariant()  # should not raise

    # Correct formula: cash + qty * mark_price, NOT cash + unrealized_pnl
    pos = port.positions["BTC/USDT"]
    expected_equity = port.cash + pos.qty_net * pos.last_mark_price
    assert port.equity() == pytest.approx(expected_equity)


def test_initial_equity_equals_cash() -> None:
    port = Portfolio(initial_cash_usd=10_000.0, costs=DEFAULT_COSTS)
    assert port.equity() == pytest.approx(10_000.0)
    assert port.cash == pytest.approx(10_000.0)


def test_snapshot_fields() -> None:
    port = Portfolio(initial_cash_usd=10_000.0, costs=DEFAULT_COSTS)
    port.apply_fill(_fill("o1", 50_000.0, 0.1, OrderSide.BUY), OrderSide.BUY)
    port.mark_to_market({"BTC/USDT": 52_000.0})

    snap = port.to_snapshot(TS2)
    assert snap.ts == TS2
    assert snap.n_positions == 1
    assert snap.equity == pytest.approx(port.equity())
    assert snap.unrealized_pnl == pytest.approx(port.unrealized_pnl())


def test_no_position_after_round_trip() -> None:
    """After buy + sell same qty, position should be gone."""
    port = Portfolio(initial_cash_usd=100_000.0, costs=DEFAULT_COSTS)
    port.apply_fill(_fill("o1", 50_000.0, 1.0, OrderSide.BUY), OrderSide.BUY)
    port.apply_fill(_fill("o2", 55_000.0, 1.0, OrderSide.SELL), OrderSide.SELL)

    assert len(port.positions) == 0
    assert len(port.open_trades) == 0


def test_equity_correct_after_buy() -> None:
    """equity = initial_cash - fees + (mark - avg_entry)*qty after a buy and MTM."""
    initial = 100_000.0
    entry_price = 50_000.0
    qty = 1.0
    mark = 48_000.0  # price drops 4%

    port = Portfolio(initial_cash_usd=initial, costs=DEFAULT_COSTS)
    buy_fill = _fill("o1", entry_price, qty, OrderSide.BUY)
    port.apply_fill(buy_fill, OrderSide.BUY)
    port.mark_to_market({"BTC/USDT": mark})

    expected = initial - buy_fill.fee_paid + (mark - entry_price) * qty
    assert port.equity() == pytest.approx(expected, rel=1e-6)


def test_equity_nonnegative_spot_long_only() -> None:
    """In spot long-only, equity must never be negative even after a large price drop."""
    port = Portfolio(initial_cash_usd=10_000.0, costs=DEFAULT_COSTS)
    buy_fill = _fill("o1", 50_000.0, 0.198, OrderSide.BUY)  # ~99% of cash
    port.apply_fill(buy_fill, OrderSide.BUY)

    # Price drops 99% — equity must remain > 0
    port.mark_to_market({"BTC/USDT": 500.0})
    assert port.equity() > 0.0
    port.check_invariant()  # must not raise
