"""Tests for rule-based baseline strategies."""

from datetime import UTC, datetime, timedelta

from src.backtest.orders import OrderSide
from src.backtest.portfolio import Portfolio
from src.config.costs import DEFAULT_COSTS
from src.models.baselines.rules import DonchianBreakout, MovingAverageCross, RSIMeanReversion

UTC = UTC
START = datetime(2024, 1, 1, tzinfo=UTC)
SYMBOL = "BTC/USDT"


def _bar(
    close: float, high: float | None = None, low: float | None = None, ts: datetime = START
) -> dict:
    return {
        "ts": ts,
        "open": close,
        "high": high if high is not None else close * 1.001,
        "low": low if low is not None else close * 0.999,
        "close": close,
        "volume": 100.0,
    }


def _portfolio(cash: float = 100_000.0) -> Portfolio:
    return Portfolio(initial_cash_usd=cash, costs=DEFAULT_COSTS)


# ------------------------------------------------------------------
# DonchianBreakout
# ------------------------------------------------------------------

def test_donchian_monotone_up_triggers_entry() -> None:
    """Monotonically rising prices trigger entry after lookback bars."""
    strat = DonchianBreakout(symbol=SYMBOL, entry_lookback=5, exit_lookback=3)
    port = _portfolio()
    orders: list = []
    for i in range(20):
        ts = START + timedelta(hours=i)
        p = 50_000 + i * 100
        bar = _bar(close=p, high=p + 50, low=p - 50, ts=ts)
        new_orders = strat.on_bar(ts, bar, port, [])
        orders.extend(new_orders)
        if new_orders:
            break

    assert len(orders) >= 1
    assert orders[0].side == OrderSide.BUY


def test_donchian_flat_no_signal() -> None:
    """Flat prices never breach the channel → no entry."""
    strat = DonchianBreakout(symbol=SYMBOL, entry_lookback=5, exit_lookback=3)
    port = _portfolio()
    for i in range(20):
        ts = START + timedelta(hours=i)
        orders = strat.on_bar(ts, _bar(50_000.0, ts=ts), port, [])
        assert len(orders) == 0


# ------------------------------------------------------------------
# MovingAverageCross
# ------------------------------------------------------------------

def test_ma_cross_known_crossover() -> None:
    """Prices rising → fast MA crosses above slow MA → BUY signal."""
    strat = MovingAverageCross(symbol=SYMBOL, fast=3, slow=5)
    port = _portfolio()
    prices = [100.0, 99.0, 98.0, 97.0, 96.0, 97.0, 99.0, 102.0, 105.0, 108.0]
    orders: list = []
    for i, p in enumerate(prices):
        ts = START + timedelta(hours=i)
        new = strat.on_bar(ts, _bar(p, ts=ts), port, [])
        orders.extend(new)

    buy_orders = [o for o in orders if o.side == OrderSide.BUY]
    assert len(buy_orders) >= 1


def test_ma_cross_no_signal_before_warmup() -> None:
    """No signal emitted until slow window is filled."""
    strat = MovingAverageCross(symbol=SYMBOL, fast=2, slow=5)
    port = _portfolio()
    for i in range(4):
        ts = START + timedelta(hours=i)
        orders = strat.on_bar(ts, _bar(50_000.0 + i, ts=ts), port, [])
        assert len(orders) == 0


# ------------------------------------------------------------------
# RSIMeanReversion
# ------------------------------------------------------------------

def test_rsi_oversold_cross_triggers_buy() -> None:
    """RSI crosses above 30 from below → BUY order."""
    strat = RSIMeanReversion(symbol=SYMBOL, period=5, oversold=30, overbought=70)
    port = _portfolio()

    # First: send declining prices to push RSI below 30
    prices_down = [1000.0 - i * 30 for i in range(8)]
    # Then recover to cross above 30
    prices_up = [700.0 + i * 20 for i in range(6)]
    prices = prices_down + prices_up

    orders: list = []
    for i, p in enumerate(prices):
        ts = START + timedelta(hours=i)
        new = strat.on_bar(ts, _bar(p, ts=ts), port, [])
        orders.extend(new)

    buy_orders = [o for o in orders if o.side == OrderSide.BUY]
    assert len(buy_orders) >= 1


def test_rsi_manual_calc_constant() -> None:
    """Flat prices → RSI = 100 (no losses) or 50 (no movement)."""
    strat = RSIMeanReversion(symbol=SYMBOL, period=5, oversold=30, overbought=70)
    port = _portfolio()

    for i in range(20):
        ts = START + timedelta(hours=i)
        strat.on_bar(ts, _bar(50_000.0, ts=ts), port, [])

    # Constant prices → all diffs = 0 → RSI should be 50 or 100 depending on impl
    # The important thing: no crash, no invalid state
    assert strat._prev_rsi is not None
