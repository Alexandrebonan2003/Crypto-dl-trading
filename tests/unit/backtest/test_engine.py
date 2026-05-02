"""Tests for the BacktestEngine."""

from datetime import UTC, datetime, timedelta

import polars as pl

from src.backtest.engine import BacktestEngine
from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.portfolio import Portfolio
from src.config.costs import DEFAULT_COSTS

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

UTC = UTC
START = datetime(2024, 1, 1, tzinfo=UTC)
SYMBOL = "BTC/USDT"


def _make_bars(
    n: int,
    start_price: float = 50_000.0,
    delta: float = 0.0,
    start_ts: datetime = START,
) -> pl.DataFrame:
    """Build a synthetic OHLCV DataFrame."""
    rows = []
    for i in range(n):
        p = start_price + i * delta
        rows.append(
            {
                "ts": start_ts + timedelta(hours=i),
                "open": p,
                "high": p * 1.001,
                "low": p * 0.999,
                "close": p,
                "volume": 100.0,
                "symbol": SYMBOL,
            }
        )
    return pl.DataFrame(rows)


class _ConstantSlippage:
    def slippage_bps(self, bar: dict, order: Order, qty: float) -> float:
        return 2.0


class _BuyOnceStrategy:
    """Buys 99% of cash at bar 0, never sells."""

    def __init__(self, symbol: str = SYMBOL) -> None:
        self._symbol = symbol
        self._bought = False

    def on_bar(self, ts: datetime, bar: dict, portfolio: Portfolio, pending_orders: list) -> list:
        if not self._bought and len(pending_orders) == 0:
            cash = portfolio.cash
            qty = cash * 0.99 / bar["close"]
            order = make_order(
                self._symbol, OrderSide.BUY, OrderType.MARKET, qty=qty, ts_created=ts
            )
            self._bought = True
            return [order]
        return []


class _BuyThenSellStrategy:
    """Buys at bar 0, sells at bar N-1."""

    def __init__(self, sell_at: int, symbol: str = SYMBOL) -> None:
        self._symbol = symbol
        self._sell_at = sell_at
        self._bar_idx = 0
        self._bought = False

    def on_bar(self, ts: datetime, bar: dict, portfolio: Portfolio, pending_orders: list) -> list:
        orders = []
        pos = portfolio.positions.get(self._symbol)

        if self._bar_idx == 0 and not self._bought:
            cash = portfolio.cash
            qty = cash * 0.99 / bar["close"]
            orders.append(
                make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty=qty, ts_created=ts)
            )
            self._bought = True

        elif self._bar_idx >= self._sell_at and pos is not None and pos.qty_net > 0:
            orders.append(
                make_order(
                    self._symbol, OrderSide.SELL, OrderType.MARKET,
                    qty=pos.qty_net, ts_created=ts,
                )
            )

        self._bar_idx += 1
        return orders


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

def test_buy_at_t0_sell_at_tn_positive_pnl() -> None:
    """Price rises from 50k to 55k → closed trade PnL > 0."""
    bars = _make_bars(100, start_price=50_000.0, delta=50.0)

    strategy = _BuyThenSellStrategy(sell_at=90)
    engine = BacktestEngine(
        data=bars,
        strategy=strategy,
        costs=DEFAULT_COSTS,
        slippage_model=_ConstantSlippage(),
        symbol=SYMBOL,
        initial_cash=10_000.0,
    )
    result = engine.run()

    closed = [t for t in result.trades if t.status == "closed"]
    assert len(closed) >= 1
    assert closed[0].pnl_net is not None
    assert closed[0].pnl_net > 0


def test_limit_never_touched() -> None:
    """Limit BUY at 40k on a 50k market → never fills."""

    class _LimitStrategy:
        def __init__(self) -> None:
            self._submitted = False

        def on_bar(self, ts, bar, portfolio, pending_orders):
            if not self._submitted:
                self._submitted = True
                return [
                    make_order(SYMBOL, OrderSide.BUY, OrderType.LIMIT, qty=1.0,
                               ts_created=ts, limit_price=40_000.0)
                ]
            return []

    bars = _make_bars(20, start_price=50_000.0)
    engine = BacktestEngine(
        data=bars, strategy=_LimitStrategy(), costs=DEFAULT_COSTS,
        slippage_model=_ConstantSlippage(), symbol=SYMBOL, initial_cash=100_000.0,
    )
    result = engine.run()
    assert len(result.fills) == 0


def test_execution_delay_one_bar() -> None:
    """Signal at bar 0 → fill at bar 1 (open of bar 1)."""

    class _LogFillTs:
        def __init__(self) -> None:
            self._submitted = False
            self.signal_ts: datetime | None = None

        def on_bar(self, ts, bar, portfolio, pending_orders):
            if not self._submitted:
                self._submitted = True
                self.signal_ts = ts
                return [make_order(SYMBOL, OrderSide.BUY, OrderType.MARKET, qty=0.1, ts_created=ts)]
            return []

    bars = _make_bars(10)
    strat = _LogFillTs()
    engine = BacktestEngine(
        data=bars, strategy=strat, costs=DEFAULT_COSTS,
        slippage_model=_ConstantSlippage(), symbol=SYMBOL,
        initial_cash=100_000.0, execution_delay_bars=1,
    )
    result = engine.run()

    assert len(result.fills) == 1
    assert strat.signal_ts is not None
    fill_ts = result.fills[0].ts_filled
    # fill should happen at least 1 bar after signal
    assert fill_ts > strat.signal_ts


def test_reproducibility_same_seed() -> None:
    """Two runs with same data → identical equity curves."""
    bars = _make_bars(50, delta=100.0)

    def run_once() -> pl.DataFrame:
        strat = _BuyThenSellStrategy(sell_at=40)
        engine = BacktestEngine(
            data=bars, strategy=strat, costs=DEFAULT_COSTS,
            slippage_model=_ConstantSlippage(), symbol=SYMBOL, initial_cash=10_000.0,
        )
        return engine.run().equity_curve

    ec1 = run_once()
    ec2 = run_once()
    assert ec1["equity"].to_list() == ec2["equity"].to_list()


def test_invariant_equity_holds() -> None:
    """Invariant check should pass at end of run without error."""
    bars = _make_bars(50, delta=50.0)
    strat = _BuyOnceStrategy()
    engine = BacktestEngine(
        data=bars, strategy=strat, costs=DEFAULT_COSTS,
        slippage_model=_ConstantSlippage(), symbol=SYMBOL, initial_cash=10_000.0,
    )
    result = engine.run()
    # If invariant was violated, run() would raise BacktestInvariantError
    assert result.metadata["n_bars"] == 50


def test_equity_curve_length_equals_bars() -> None:
    bars = _make_bars(30)
    strat = _BuyOnceStrategy()
    engine = BacktestEngine(
        data=bars, strategy=strat, costs=DEFAULT_COSTS,
        slippage_model=_ConstantSlippage(), symbol=SYMBOL, initial_cash=10_000.0,
    )
    result = engine.run()
    assert len(result.equity_curve) == 30


# ------------------------------------------------------------------
# Financial invariant tests
# ------------------------------------------------------------------

def test_buyhold_equity_never_negative() -> None:
    """Buy & Hold spot long-only: equity must never drop below 0, even on falling prices."""
    bars = _make_bars(100, start_price=50_000.0, delta=-400.0)  # price falls 40%

    from src.models.baselines.buyhold import BuyHoldStrategy
    strat = BuyHoldStrategy(symbol=SYMBOL)
    engine = BacktestEngine(
        data=bars, strategy=strat, costs=DEFAULT_COSTS,
        slippage_model=_ConstantSlippage(), symbol=SYMBOL, initial_cash=10_000.0,
    )
    result = engine.run()

    equities = result.equity_curve["equity"].to_list()
    assert all(eq >= 0.0 for eq in equities), (
        f"Equity went negative: min={min(equities):.2f}"
    )


def test_buyhold_maxdd_bounded_100pct() -> None:
    """Buy & Hold spot: max drawdown must be <= 100% (equity cannot go below zero)."""
    from src.backtest.metrics import max_drawdown
    bars = _make_bars(200, start_price=50_000.0, delta=-200.0)  # falling market

    from src.models.baselines.buyhold import BuyHoldStrategy
    strat = BuyHoldStrategy(symbol=SYMBOL)
    engine = BacktestEngine(
        data=bars, strategy=strat, costs=DEFAULT_COSTS,
        slippage_model=_ConstantSlippage(), symbol=SYMBOL, initial_cash=10_000.0,
    )
    result = engine.run()

    mdd, _, _ = max_drawdown(result.equity_curve)
    assert mdd <= 1.0, f"Max drawdown exceeded 100%: {mdd:.2%}"
    assert mdd >= 0.0


def test_strategy_cannot_buy_more_than_cash() -> None:
    """Strategy sizing by cash * fraction should never result in negative cash."""
    bars = _make_bars(50, start_price=50_000.0, delta=100.0)

    from src.models.baselines.buyhold import BuyHoldStrategy
    strat = BuyHoldStrategy(symbol=SYMBOL)
    engine = BacktestEngine(
        data=bars, strategy=strat, costs=DEFAULT_COSTS,
        slippage_model=_ConstantSlippage(), symbol=SYMBOL, initial_cash=10_000.0,
    )
    result = engine.run()

    cash_values = result.equity_curve["cash"].to_list()
    assert all(c >= -1e-6 for c in cash_values), (
        f"Cash went negative: min={min(cash_values):.4f}"
    )
