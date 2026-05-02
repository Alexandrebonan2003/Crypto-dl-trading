"""Event-driven backtest engine."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import polars as pl

from src.backtest.orders import Fill, Order, OrderSide, OrderType
from src.backtest.portfolio import Portfolio
from src.config.costs import TradingCosts


class SlippageModel(Protocol):
    """Protocol for slippage models used by the engine."""

    def slippage_bps(self, bar: dict, order: Order, qty: float) -> float:
        """Return slippage in basis points for a given order and bar.

        Args:
            bar: OHLCV bar dict (keys: open, high, low, close, volume).
            order: The order being executed.
            qty: The fill quantity.

        Returns:
            Slippage in basis points (always non-negative).
        """
        ...


class Strategy(Protocol):
    """Protocol for backtest strategies."""

    def on_bar(
        self,
        ts: datetime,
        bar: dict,
        portfolio: Portfolio,
        pending_orders: list[Order],
    ) -> list[Order]:
        """Called for each completed bar. Returns new orders to submit.

        Args:
            ts: Bar close timestamp.
            bar: OHLCV dict for the current bar.
            portfolio: Current portfolio state.
            pending_orders: Orders pending execution.

        Returns:
            List of new Order objects to submit.
        """
        ...


@dataclass
class BacktestResult:
    """Container for all outputs of a completed backtest run.

    Args:
        equity_curve: DataFrame with columns (ts, equity, cash, unrealized, realized).
        trades: All trades (open and closed).
        orders: All orders submitted.
        fills: All fills executed.
        metadata: Arbitrary run metadata dict.
    """

    equity_curve: pl.DataFrame
    trades: list
    orders: list[Order]
    fills: list[Fill]
    metadata: dict


@dataclass
class _DelayedOrder:
    """Internal wrapper: order queued for execution at a specific bar index."""

    order: Order
    execute_at_idx: int


class BacktestEngine:
    """Event-driven backtest engine.

    Execution timeline (delay=1, the default):
      Bar i  → strategy sees bar i → submits orders
      Bar i+1 → orders matched against bar i+1's OHLCV (open ± slippage)

    Order matching rules:
      MARKET      → fill at open ± slippage
      LIMIT BUY   → fill if low ≤ limit_price  (at min(open, limit))
      LIMIT SELL  → fill if high ≥ limit_price (at max(open, limit))
      STOP_MARKET BUY  → fill if high ≥ stop_price (at max(open, stop))
      STOP_MARKET SELL → fill if low  ≤ stop_price (at min(open, stop))

    Args:
        data: OHLCV DataFrame sorted by `ts`. Required columns:
              ts, open, high, low, close, volume.
        strategy: Strategy implementing on_bar.
        costs: Fee model parameters.
        slippage_model: Slippage model.
        symbol: Asset symbol (e.g. 'BTC/USDT') used for mark-to-market.
        initial_cash: Starting capital in USD.
        execution_delay_bars: Bars between signal and execution (default 1).
    """

    def __init__(
        self,
        data: pl.DataFrame,
        strategy: Strategy,
        costs: TradingCosts,
        slippage_model: SlippageModel,
        symbol: str = "",
        initial_cash: float = 10_000.0,
        execution_delay_bars: int = 1,
    ) -> None:
        self._data = data.sort("ts")
        self._strategy = strategy
        self._costs = costs
        self._slippage = slippage_model
        self._symbol = symbol
        self._initial_cash = initial_cash
        self._delay = execution_delay_bars

        self._portfolio = Portfolio(initial_cash, costs)
        self._pending_orders: list[Order] = []   # due, waiting to match
        self._delayed_orders: list[_DelayedOrder] = []  # queued, not yet due
        self._all_orders: list[Order] = []
        self._equity_rows: list[dict] = []

    def run(self) -> BacktestResult:
        """Execute the backtest over the full dataset.

        Returns:
            BacktestResult with equity curve, trades, orders, fills, and metadata.
        """
        rows = self._data.to_dicts()
        n = len(rows)

        for i, row in enumerate(rows):
            ts: datetime = row["ts"]

            # 1. Promote delayed orders that are now due at bar i
            due: list[Order] = []
            still_delayed: list[_DelayedOrder] = []
            for do in self._delayed_orders:
                if do.execute_at_idx <= i:
                    due.append(do.order)
                else:
                    still_delayed.append(do)
            self._pending_orders.extend(due)
            self._delayed_orders = still_delayed

            # 2. Try to match all pending orders against this bar
            still_pending: list[Order] = []
            for order in self._pending_orders:
                filled = self._try_match(order, row)
                if not filled:
                    still_pending.append(order)
            self._pending_orders = still_pending

            # 3. Mark to market at close
            sym = row.get("symbol", self._symbol)
            self._portfolio.mark_to_market({sym: row["close"]})

            # 4. Record equity snapshot
            snap = self._portfolio.to_snapshot(ts)
            self._equity_rows.append(
                {
                    "ts": ts,
                    "equity": snap.equity,
                    "cash": snap.cash,
                    "unrealized": snap.unrealized_pnl,
                    "realized": snap.realized_pnl,
                }
            )

            # 5. Strategy observes the closed bar and submits new orders
            new_orders = self._strategy.on_bar(
                ts=ts,
                bar=row,
                portfolio=self._portfolio,
                pending_orders=list(self._pending_orders),
            )
            for order in new_orders:
                self._all_orders.append(order)
                self._delayed_orders.append(
                    _DelayedOrder(order=order, execute_at_idx=i + self._delay)
                )

        # End-of-run invariant check
        self._portfolio.check_invariant()

        return BacktestResult(
            equity_curve=pl.DataFrame(self._equity_rows),
            trades=self._portfolio.all_trades,
            orders=self._all_orders,
            fills=self._portfolio.fills,
            metadata={
                "initial_cash": self._initial_cash,
                "execution_delay_bars": self._delay,
                "n_bars": n,
            },
        )

    def _try_match(self, order: Order, bar: dict) -> bool:
        """Attempt to fill an order against a bar.

        Args:
            order: The pending order.
            bar: Current OHLCV bar dict.

        Returns:
            True if the order was filled, False otherwise.
        """
        open_price: float = bar["open"]
        high: float = bar["high"]
        low: float = bar["low"]

        if order.type == OrderType.MARKET:
            return self._execute(order, open_price, order.qty, bar)

        elif order.type == OrderType.LIMIT:
            lp = order.limit_price
            if lp is None:
                return False
            if order.side == OrderSide.BUY and low <= lp:
                fill_price = min(open_price, lp)
                return self._execute(order, fill_price, order.qty, bar)
            elif order.side == OrderSide.SELL and high >= lp:
                fill_price = max(open_price, lp)
                return self._execute(order, fill_price, order.qty, bar)

        elif order.type == OrderType.STOP_MARKET:
            sp = order.stop_price
            if sp is None:
                return False
            if order.side == OrderSide.BUY and high >= sp:
                fill_price = max(open_price, sp)
                return self._execute(order, fill_price, order.qty, bar)
            elif order.side == OrderSide.SELL and low <= sp:
                fill_price = min(open_price, sp)
                return self._execute(order, fill_price, order.qty, bar)

        return False

    def _execute(self, order: Order, raw_price: float, qty: float, bar: dict) -> bool:
        """Apply slippage, compute fee, create fill, and update portfolio.

        Args:
            order: The order being executed.
            raw_price: Pre-slippage execution price.
            qty: Fill quantity.
            bar: Current OHLCV bar.

        Returns:
            True always (execution succeeded).
        """
        slip_bps = self._slippage.slippage_bps(bar, order, qty)
        if order.side == OrderSide.BUY:
            fill_price = raw_price * (1.0 + slip_bps / 10_000)
        else:
            fill_price = raw_price * (1.0 - slip_bps / 10_000)

        notional = fill_price * qty
        fee = notional * self._costs.taker_fee_bps / 10_000

        fill = Fill(
            order_id=order.id,
            symbol=order.symbol,
            ts_filled=bar["ts"],
            price=fill_price,
            qty=qty,
            fee_paid=fee,
            slippage_bps=slip_bps,
        )

        self._portfolio.apply_fill(fill, order.side)
        return True
