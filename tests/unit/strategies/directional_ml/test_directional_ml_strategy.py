"""Tests for DirectionalMLStrategy."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl

from src.backtest.orders import OrderSide, OrderType
from src.backtest.portfolio import Portfolio
from src.config.costs import DEFAULT_COSTS
from src.strategies.directional_ml.strategy import DirectionalMLStrategy


def _make_portfolio(cash: float = 10_000.0) -> Portfolio:
    return Portfolio(initial_cash_usd=cash, costs=DEFAULT_COSTS)


def _make_signals_df(signals: list[int], start_date: str = "2024-01-01") -> pl.DataFrame:
    dates = pl.date_range(
        pl.date(*[int(x) for x in start_date.split("-")]),
        pl.date(*[int(x) for x in start_date.split("-")]) + pl.duration(days=len(signals) - 1),
        "1d",
        eager=True,
    )
    return pl.DataFrame(
        {
            "date": dates,
            "signal": pl.Series(signals, dtype=pl.Int8),
        }
    )


def _bar(close: float = 40000.0) -> dict:
    return {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1e6}


def _ts(date_str: str) -> datetime:
    y, m, d = [int(x) for x in date_str.split("-")]
    return datetime(y, m, d, 0, 0, 0, tzinfo=UTC)


def test_long_signal_issues_buy_order():
    df_signals = _make_signals_df([1, 0, 0])
    strategy = DirectionalMLStrategy(df_signals, symbol="BTC/USDT", use_meta=False)
    portfolio = _make_portfolio()

    orders = strategy.on_bar(_ts("2024-01-01"), _bar(), portfolio, [])
    assert len(orders) == 1
    assert orders[0].side == OrderSide.BUY
    assert orders[0].type == OrderType.MARKET


def test_flat_after_long_issues_sell():
    df_signals = _make_signals_df([1, -1, 0])
    strategy = DirectionalMLStrategy(df_signals, symbol="BTC/USDT", use_meta=False)
    portfolio = _make_portfolio()

    # Enter position
    orders = strategy.on_bar(_ts("2024-01-01"), _bar(), portfolio, [])
    assert len(orders) == 1
    from src.backtest.fees import FeeModel
    fee_model = FeeModel(DEFAULT_COSTS)
    from src.backtest.orders import Fill
    fill = Fill(
        order_id=orders[0].id,
        symbol="BTC/USDT",
        ts_filled=_ts("2024-01-01"),
        price=40000.0,
        qty=orders[0].qty,
        fee_paid=fee_model.fee(
            Fill(
                order_id=orders[0].id,
                symbol="BTC/USDT",
                ts_filled=_ts("2024-01-01"),
                price=40000.0,
                qty=orders[0].qty,
                fee_paid=0.0,
                slippage_bps=0.0,
            ),
            orders[0].type,
        ),
        slippage_bps=0.0,
    )
    portfolio.apply_fill(fill, OrderSide.BUY)

    # Signal = -1 → exit
    exit_orders = strategy.on_bar(_ts("2024-01-02"), _bar(), portfolio, [])
    assert len(exit_orders) == 1
    assert exit_orders[0].side == OrderSide.SELL


def test_no_double_entry():
    df_signals = _make_signals_df([1, 1, 1])
    strategy = DirectionalMLStrategy(df_signals, symbol="BTC/USDT", use_meta=False)
    portfolio = _make_portfolio()

    # First signal → entry
    orders1 = strategy.on_bar(_ts("2024-01-01"), _bar(), portfolio, [])
    assert len(orders1) == 1

    # Second signal → already in position → no new order
    orders2 = strategy.on_bar(_ts("2024-01-02"), _bar(), portfolio, [])
    assert len(orders2) == 0


def test_zero_signal_no_position_no_order():
    df_signals = _make_signals_df([0, 0, 0])
    strategy = DirectionalMLStrategy(df_signals, symbol="BTC/USDT", use_meta=False)
    portfolio = _make_portfolio()

    for d in ["2024-01-01", "2024-01-02", "2024-01-03"]:
        orders = strategy.on_bar(_ts(d), _bar(), portfolio, [])
        assert len(orders) == 0


def test_zero_signal_holds_position():
    """Signal=0 means hold — should NOT exit an existing long."""
    df_signals = _make_signals_df([1, 0, 0])
    strategy = DirectionalMLStrategy(df_signals, symbol="BTC/USDT", use_meta=False)
    portfolio = _make_portfolio()

    # Enter on bar 1
    orders = strategy.on_bar(_ts("2024-01-01"), _bar(), portfolio, [])
    assert len(orders) == 1
    assert orders[0].side == OrderSide.BUY
    # signal=0 → hold, no exit order
    hold_orders = strategy.on_bar(_ts("2024-01-02"), _bar(), portfolio, [])
    assert len(hold_orders) == 0


def test_uses_final_signal_when_present():
    """Strategy should prefer 'final_signal' over 'signal' when use_meta=True."""
    df = pl.DataFrame(
        {
            "date": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 3), "1d", eager=True),
            "signal": pl.Series([1, 1, 1], dtype=pl.Int8),
            "final_signal": pl.Series([0, 0, 0], dtype=pl.Int8),  # meta suppresses
        }
    )
    strategy = DirectionalMLStrategy(df, symbol="BTC/USDT", use_meta=True)
    portfolio = _make_portfolio()

    orders = strategy.on_bar(_ts("2024-01-01"), _bar(), portfolio, [])
    assert len(orders) == 0  # final_signal=0 → no entry
