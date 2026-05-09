"""D1 perpetual-futures backtest engine.

Extends the core V1 engine with:
- Long/short support (no short-selling constraint).
- Funding payments debited at each bar proportional to the holding period.
- PerpCostConfig for fee/slippage/funding.
- ``date``-indexed equity curve (D1 frequency).

The engine executes at D1 granularity.  Each day:
  1. Pending funding payments are settled (deducted from cash for long
     positions, credited for short positions that pay/receive funding).
  2. Pending orders from the previous day are matched against today's open.
  3. Equity is marked to market at today's close.
  4. The strategy observes the closed bar and submits orders for tomorrow.

Execution delay is fixed at 1 bar (same as V1 engine).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal, Protocol

import polars as pl
from loguru import logger

from src.backtest.cost_model import PerpCostConfig, fee_bps, slippage_bps
from src.backtest.orders import Fill, Order, OrderSide, OrderType

# ---------------------------------------------------------------------------
# Portfolio for perp (supports long / short)
# ---------------------------------------------------------------------------


@dataclass
class PerpPosition:
    """A single-symbol perp position (long > 0, short < 0)."""

    symbol: str
    qty: float = 0.0           # positive = long, negative = short
    avg_entry_price: float = 0.0
    realized_pnl: float = 0.0
    last_mark_price: float = 0.0

    @property
    def notional(self) -> float:
        """Absolute notional value at mark price."""
        return abs(self.qty) * self.last_mark_price

    @property
    def unrealized_pnl(self) -> float:
        """Unrealised PnL: mark vs average entry (sign-aware)."""
        if self.qty == 0.0:
            return 0.0
        return self.qty * (self.last_mark_price - self.avg_entry_price)


@dataclass
class PerpPortfolioSnapshot:
    """Immutable snapshot of portfolio state at one point in time."""

    cash: float
    unrealized_pnl: float
    realized_pnl: float
    equity: float
    date: date | None = None


class PerpPortfolio:
    """Portfolio for perpetual-futures strategies (long/short).

    Equity formula (margin account):
        equity = cash + sum(qty_i * mark_i)   [for all open positions]

    Args:
        initial_cash: Starting capital.
        config: Cost configuration.
    """

    def __init__(self, initial_cash: float, config: PerpCostConfig) -> None:
        self._cash = initial_cash
        self._config = config
        self._positions: dict[str, PerpPosition] = {}
        self._fills: list[Fill] = []
        self._realized_pnl: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply_fill(self, fill: Fill, side: OrderSide) -> None:
        """Apply an executed fill to the portfolio.

        Args:
            fill: The completed fill.
            side: BUY (open long / close short) or SELL (open short / close long).
        """
        self._fills.append(fill)
        pos = self._positions.setdefault(fill.symbol, PerpPosition(symbol=fill.symbol))

        signed_qty = fill.qty if side == OrderSide.BUY else -fill.qty
        cost = fill.fee_paid

        if pos.qty == 0.0:
            # Opening a fresh position
            pos.qty = signed_qty
            pos.avg_entry_price = fill.price
        elif (pos.qty > 0) == (signed_qty > 0):
            # Adding to an existing position (same direction)
            total_qty = pos.qty + signed_qty
            pos.avg_entry_price = (
                pos.avg_entry_price * abs(pos.qty) + fill.price * abs(signed_qty)
            ) / abs(total_qty)
            pos.qty = total_qty
        else:
            # Reducing or reversing the position
            close_qty = min(abs(signed_qty), abs(pos.qty))
            direction = 1.0 if pos.qty > 0 else -1.0
            pnl = direction * close_qty * (fill.price - pos.avg_entry_price)
            self._realized_pnl += pnl
            pos.realized_pnl += pnl

            remaining = pos.qty + signed_qty
            if abs(remaining) < 1e-9:
                pos.qty = 0.0
                pos.avg_entry_price = 0.0
            else:
                # Reversal: residual qty in the new direction
                pos.qty = remaining
                pos.avg_entry_price = fill.price

        # Deduct fees from cash
        self._cash -= cost

    def settle_funding(self, symbol: str, funding_rate: float) -> float:
        """Settle one funding period for a symbol.

        For a long position, funding is paid (cash reduced).
        For a short position, funding is received (cash increased).

        Args:
            symbol: Asset symbol.
            funding_rate: Funding rate for this period (fraction, e.g. 0.0001).

        Returns:
            Funding payment (negative = paid by long, positive = received by short).
        """
        pos = self._positions.get(symbol)
        if pos is None or pos.qty == 0.0:
            return 0.0
        payment = -pos.qty * pos.last_mark_price * funding_rate
        self._cash += payment
        return payment

    def mark_to_market(self, prices: dict[str, float]) -> None:
        """Update mark prices for all positions.

        Args:
            prices: Mapping symbol → current price.
        """
        for symbol, price in prices.items():
            if symbol in self._positions:
                self._positions[symbol].last_mark_price = price

    def equity(self) -> float:
        """Total portfolio equity (futures margin account): cash + unrealized PnL.

        In perpetual-futures accounting the notional is NOT deducted from cash on
        entry — only fees reduce cash.  Equity is therefore the margin balance
        (cash) plus the running mark-to-market gain/loss on open positions.
        """
        unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        return self._cash + unrealized

    def to_snapshot(self, dt: date | None = None) -> PerpPortfolioSnapshot:
        """Capture an immutable portfolio snapshot."""
        unrealized = sum(p.unrealized_pnl for p in self._positions.values())
        return PerpPortfolioSnapshot(
            cash=self._cash,
            unrealized_pnl=unrealized,
            realized_pnl=self._realized_pnl,
            equity=self.equity(),
            date=dt,
        )

    @property
    def positions(self) -> dict[str, PerpPosition]:
        """Read-only view of open positions."""
        return dict(self._positions)

    @property
    def fills(self) -> list[Fill]:
        return list(self._fills)

    @property
    def cash(self) -> float:
        return self._cash


# ---------------------------------------------------------------------------
# Strategy protocol (D1)
# ---------------------------------------------------------------------------


class D1Strategy(Protocol):
    """Protocol for D1 perpetual-futures strategies."""

    def on_bar(
        self,
        dt: date,
        bar: dict,
        portfolio: PerpPortfolio,
        pending_orders: list[Order],
    ) -> list[Order]:
        """Called after each D1 bar closes.

        Args:
            dt: UTC calendar date of the closed bar.
            bar: D1 OHLCV dict (keys: date, open, high, low, close, volume).
            portfolio: Current portfolio state.
            pending_orders: Orders still waiting for execution.

        Returns:
            New orders to submit.
        """
        ...


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class PerpBacktestResult:
    """Container for all D1 perp backtest outputs.

    Attributes:
        equity_curve: DataFrame with (date, equity, cash, unrealized, realized,
                      funding_paid).
        trades: All completed (closed) positions as dicts.
        orders: All orders submitted.
        fills: All fills executed.
        metadata: Arbitrary run metadata.
    """

    equity_curve: pl.DataFrame
    trades: list[dict]
    orders: list[Order]
    fills: list[Fill]
    metadata: dict


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@dataclass
class _DelayedOrder:
    order: Order
    execute_at_idx: int


class PerpBacktestEngine:
    """D1 perpetual-futures backtest engine.

    Args:
        data: D1 OHLCV DataFrame. Required columns:
              ``date`` (pl.Date), ``open``, ``high``, ``low``, ``close``, ``volume``.
              If a ``symbol`` column is present it is used for mark-to-market;
              otherwise ``symbol`` argument is used.
        strategy: D1Strategy.
        config: PerpCostConfig.
        symbol: Asset symbol (e.g. 'BTC/USDT').
        initial_cash: Starting capital in USD.
        funding_rate_override: If provided, this fixed rate is used for every
            funding settlement instead of ``config.funding_rate_8h``.
    """

    def __init__(
        self,
        data: pl.DataFrame,
        strategy: D1Strategy,
        config: PerpCostConfig,
        symbol: str = "",
        initial_cash: float = 10_000.0,
        funding_rate_override: float | None = None,
    ) -> None:
        self._data = data.sort("date")
        self._strategy = strategy
        self._config = config
        self._symbol = symbol
        self._initial_cash = initial_cash
        self._funding_rate = (
            funding_rate_override
            if funding_rate_override is not None
            else config.funding_rate_8h
        )

        self._portfolio = PerpPortfolio(initial_cash, config)
        self._pending_orders: list[Order] = []
        self._delayed_orders: list[_DelayedOrder] = []
        self._all_orders: list[Order] = []
        self._equity_rows: list[dict] = []
        self._total_funding_paid: float = 0.0

    # ------------------------------------------------------------------

    def run(self) -> PerpBacktestResult:
        """Execute the backtest and return results.

        Returns:
            PerpBacktestResult with equity curve, trades, orders, fills, metadata.
        """
        rows = self._data.to_dicts()
        n = len(rows)

        for i, row in enumerate(rows):
            dt: date = row["date"]
            sym = row.get("symbol", self._symbol)

            # 1. Settle funding (3 periods per day by default)
            for _ in range(self._config.funding_periods_per_day):
                payment = self._portfolio.settle_funding(sym, self._funding_rate)
                self._total_funding_paid -= payment  # track total paid by longs

            # 2. Promote delayed orders due at bar i
            due: list[Order] = []
            still_delayed: list[_DelayedOrder] = []
            for do in self._delayed_orders:
                if do.execute_at_idx <= i:
                    due.append(do.order)
                else:
                    still_delayed.append(do)
            self._pending_orders.extend(due)
            self._delayed_orders = still_delayed

            # 3. Try to match pending orders against today's open
            still_pending: list[Order] = []
            for order in self._pending_orders:
                filled = self._try_match(order, row)
                if not filled:
                    still_pending.append(order)
            self._pending_orders = still_pending

            # 4. Mark to market at close
            self._portfolio.mark_to_market({sym: row["close"]})

            # 5. Record equity snapshot
            snap = self._portfolio.to_snapshot(dt)
            self._equity_rows.append(
                {
                    "date": dt,
                    "equity": snap.equity,
                    "cash": snap.cash,
                    "unrealized": snap.unrealized_pnl,
                    "realized": snap.realized_pnl,
                    "funding_paid": self._total_funding_paid,
                }
            )

            # 6. Strategy observes bar, submits orders for tomorrow
            new_orders = self._strategy.on_bar(
                dt=dt,
                bar=row,
                portfolio=self._portfolio,
                pending_orders=list(self._pending_orders),
            )
            for order in new_orders:
                self._all_orders.append(order)
                self._delayed_orders.append(
                    _DelayedOrder(order=order, execute_at_idx=i + 1)
                )

        # Final equity check
        final_equity = self._portfolio.equity()
        if final_equity < -1.0:
            logger.warning(
                "PerpBacktestEngine: negative final equity {:.2f} — "
                "check funding/fee configuration",
                final_equity,
            )

        # Collect closed trades from fills
        closed_trades = self._build_trades()

        return PerpBacktestResult(
            equity_curve=pl.DataFrame(self._equity_rows),
            trades=closed_trades,
            orders=self._all_orders,
            fills=self._portfolio.fills,
            metadata={
                "initial_cash": self._initial_cash,
                "symbol": self._symbol,
                "n_bars": n,
                "total_funding_paid": self._total_funding_paid,
            },
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _try_match(self, order: Order, bar: dict) -> bool:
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
                return self._execute(order, min(open_price, lp), order.qty, bar)
            elif order.side == OrderSide.SELL and high >= lp:
                return self._execute(order, max(open_price, lp), order.qty, bar)
        elif order.type == OrderType.STOP_MARKET:
            sp = order.stop_price
            if sp is None:
                return False
            if order.side == OrderSide.BUY and high >= sp:
                return self._execute(order, max(open_price, sp), order.qty, bar)
            elif order.side == OrderSide.SELL and low <= sp:
                return self._execute(order, min(open_price, sp), order.qty, bar)
        return False

    def _execute(self, order: Order, raw_price: float, qty: float, bar: dict) -> bool:
        atr_pct: float | None = None
        if "high" in bar and "low" in bar and bar.get("close", 0) > 0:
            atr_pct = (bar["high"] - bar["low"]) / bar["close"]

        slip = slippage_bps(self._config, atr_pct)
        if order.side == OrderSide.BUY:
            fill_price = raw_price * (1.0 + slip / 10_000)
        else:
            fill_price = raw_price * (1.0 - slip / 10_000)

        notional = fill_price * qty
        side_label: Literal["entry", "exit"] = (
            "entry"
            if self._portfolio.positions.get(order.symbol) is None
            or self._portfolio.positions[order.symbol].qty == 0.0
            else "exit"
        )
        fee = notional * fee_bps(self._config, side_label) / 10_000

        dt_val = bar.get("date")
        if isinstance(dt_val, date) and not isinstance(dt_val, datetime):
            ts_filled = datetime(dt_val.year, dt_val.month, dt_val.day, tzinfo=UTC)
        else:
            ts_filled = dt_val if isinstance(dt_val, datetime) else datetime.now(tz=UTC)

        fill = Fill(
            order_id=order.id,
            symbol=order.symbol,
            ts_filled=ts_filled,
            price=fill_price,
            qty=qty,
            fee_paid=fee,
            slippage_bps=slip,
        )
        self._portfolio.apply_fill(fill, order.side)
        return True

    def _build_trades(self) -> list[dict]:
        """Build a minimal trade summary from fills (entry/exit pairs)."""
        fills = self._portfolio.fills
        open_fills: dict[str, Fill] = {}
        trades: list[dict] = []
        for fill in fills:
            sym = fill.symbol
            if sym not in open_fills:
                open_fills[sym] = fill
            else:
                entry = open_fills.pop(sym)
                trades.append(
                    {
                        "symbol": sym,
                        "entry_price": entry.price,
                        "exit_price": fill.price,
                        "qty": fill.qty,
                        "pnl_gross": fill.qty * (fill.price - entry.price),
                        "fees": entry.fee_paid + fill.fee_paid,
                    }
                )
        return trades
