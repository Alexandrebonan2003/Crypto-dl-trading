"""Portfolio state management for the backtest engine."""

from dataclasses import dataclass
from datetime import datetime

from src.backtest.orders import Fill, OrderSide, PortfolioSnapshot, Trade, make_trade
from src.config.costs import TradingCosts


class BacktestInvariantError(Exception):
    """Raised when the portfolio equity invariant is violated."""


@dataclass
class Position:
    """Open position for a single symbol.

    Args:
        symbol: Trading pair.
        qty_net: Net signed quantity (positive = long, negative = short).
        avg_entry_price: Volume-weighted average entry price.
        realized_pnl: Cumulative realized PnL on this position (excludes fees).
        unrealized_pnl: Current mark-to-market unrealized PnL.
        last_mark_price: Most recent mark price used for MTM.
    """

    symbol: str
    qty_net: float
    avg_entry_price: float
    realized_pnl: float
    unrealized_pnl: float
    last_mark_price: float


class Portfolio:
    """Tracks cash, positions, trades, and fills during a backtest.

    Args:
        initial_cash_usd: Starting capital in USD.
        costs: Fee model parameters (kept for reference; fees are pre-computed in fills).
    """

    def __init__(self, initial_cash_usd: float, costs: TradingCosts) -> None:
        self._initial_cash = initial_cash_usd
        self._cash: float = initial_cash_usd
        self._costs = costs
        self._positions: dict[str, Position] = {}
        self._open_trades: list[Trade] = []
        self._closed_trades: list[Trade] = []
        self._fills: list[Fill] = []
        self._realized_pnl: float = 0.0

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def cash(self) -> float:
        """Current cash balance in USD."""
        return self._cash

    @property
    def positions(self) -> dict[str, Position]:
        """Currently open positions keyed by symbol."""
        return dict(self._positions)

    @property
    def open_trades(self) -> list[Trade]:
        """All currently open trades."""
        return list(self._open_trades)

    @property
    def closed_trades(self) -> list[Trade]:
        """All closed trades."""
        return list(self._closed_trades)

    @property
    def all_trades(self) -> list[Trade]:
        """All trades (open + closed)."""
        return self._open_trades + self._closed_trades

    @property
    def fills(self) -> list[Fill]:
        """All fills recorded."""
        return list(self._fills)

    def equity(self) -> float:
        """Total equity = cash + market value of all open positions (qty × mark price).

        Note: NOT cash + unrealized_pnl. Cash already had notional deducted on buy,
        so the correct formula uses absolute market value, not relative PnL.
        """
        market_value = sum(
            pos.qty_net * pos.last_mark_price for pos in self._positions.values()
        )
        return self._cash + market_value

    def unrealized_pnl(self) -> float:
        """Sum of unrealized PnL (relative to avg entry) across all open positions."""
        return sum(p.unrealized_pnl for p in self._positions.values())

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def apply_fill(self, fill: Fill, side: OrderSide) -> None:
        """Apply a fill to the portfolio, updating cash, position, and trades.

        The fill must carry a `symbol` field (same as the originating order).

        Args:
            fill: The executed fill record (includes symbol, price, qty, fee).
            side: The order side (BUY or SELL).
        """
        self._fills.append(fill)
        symbol = fill.symbol
        notional = fill.price * fill.qty

        pos = self._positions.get(symbol)

        if side == OrderSide.BUY:
            self._cash -= notional + fill.fee_paid
            if pos is None or pos.qty_net < -1e-10:
                if pos is not None and pos.qty_net < -1e-10:
                    # Closing / reducing a short
                    close_qty = min(fill.qty, abs(pos.qty_net))
                    rpnl = (pos.avg_entry_price - fill.price) * close_qty
                    self._realized_pnl += rpnl
                    pos.realized_pnl += rpnl
                    pos.qty_net += close_qty
                    self._close_oldest_trade(symbol, fill)
                    if abs(pos.qty_net) < 1e-10:
                        del self._positions[symbol]
                else:
                    # Open new long
                    self._positions[symbol] = Position(
                        symbol=symbol,
                        qty_net=fill.qty,
                        avg_entry_price=fill.price,
                        realized_pnl=0.0,
                        unrealized_pnl=0.0,
                        last_mark_price=fill.price,
                    )
                    self._open_trades.append(make_trade(symbol, OrderSide.BUY, fill.qty, fill))
            else:
                # Adding to existing long
                total_qty = pos.qty_net + fill.qty
                pos.avg_entry_price = (
                    pos.avg_entry_price * pos.qty_net + fill.price * fill.qty
                ) / total_qty
                pos.qty_net = total_qty
                self._open_trades.append(make_trade(symbol, OrderSide.BUY, fill.qty, fill))

        else:  # SELL
            self._cash += notional - fill.fee_paid
            if pos is None or pos.qty_net > 1e-10:
                if pos is not None and pos.qty_net > 1e-10:
                    # Closing / reducing a long
                    close_qty = min(fill.qty, pos.qty_net)
                    rpnl = (fill.price - pos.avg_entry_price) * close_qty
                    self._realized_pnl += rpnl
                    pos.realized_pnl += rpnl
                    pos.qty_net -= close_qty
                    self._close_oldest_trade(symbol, fill)
                    if abs(pos.qty_net) < 1e-10:
                        del self._positions[symbol]
                else:
                    # Open new short
                    self._positions[symbol] = Position(
                        symbol=symbol,
                        qty_net=-fill.qty,
                        avg_entry_price=fill.price,
                        realized_pnl=0.0,
                        unrealized_pnl=0.0,
                        last_mark_price=fill.price,
                    )
                    self._open_trades.append(make_trade(symbol, OrderSide.SELL, fill.qty, fill))
            else:
                # Adding to existing short
                total_qty = abs(pos.qty_net) + fill.qty
                pos.avg_entry_price = (
                    pos.avg_entry_price * abs(pos.qty_net) + fill.price * fill.qty
                ) / total_qty
                pos.qty_net = -total_qty
                self._open_trades.append(make_trade(symbol, OrderSide.SELL, fill.qty, fill))

    def mark_to_market(self, prices: dict[str, float]) -> None:
        """Update unrealized PnL for all positions using current prices.

        Args:
            prices: Dict of symbol -> current mark price.
        """
        for symbol, pos in self._positions.items():
            mark = prices.get(symbol)
            if mark is None:
                continue
            pos.last_mark_price = mark
            if pos.qty_net > 0:
                pos.unrealized_pnl = (mark - pos.avg_entry_price) * pos.qty_net
            else:
                pos.unrealized_pnl = (pos.avg_entry_price - mark) * abs(pos.qty_net)

    def to_snapshot(self, ts: datetime) -> PortfolioSnapshot:
        """Return a point-in-time snapshot of portfolio state.

        Args:
            ts: The timestamp for this snapshot.

        Returns:
            A PortfolioSnapshot capturing current state.
        """
        unrealized = self.unrealized_pnl()
        return PortfolioSnapshot(
            ts=ts,
            cash=self._cash,
            equity=self.equity(),
            unrealized_pnl=unrealized,
            realized_pnl=self._realized_pnl,
            n_positions=len(self._positions),
        )

    def check_invariant(self) -> None:
        """Assert equity >= 0 (long-only spot) and unrealized PnL is internally consistent.

        equity = cash + sum(qty × mark_price) must never be negative in a spot
        long-only backtest where no leverage or shorting is used.

        Raises:
            BacktestInvariantError: If equity is negative or unrealized PnL is stale.
        """
        eq = self.equity()
        if eq < -1e-6:
            raise BacktestInvariantError(
                f"Equity invariant violated: equity={eq:.6f} "
                f"(cash={self._cash:.6f}, positions={list(self._positions.keys())})"
            )
        # Verify each position's stored unrealized_pnl matches recomputed value
        for sym, pos in self._positions.items():
            if pos.qty_net > 0:
                expected = (pos.last_mark_price - pos.avg_entry_price) * pos.qty_net
            else:
                expected = (pos.avg_entry_price - pos.last_mark_price) * abs(pos.qty_net)
            if abs(expected - pos.unrealized_pnl) > 1e-4:
                raise BacktestInvariantError(
                    f"Unrealized PnL inconsistent for {sym}: "
                    f"expected {expected:.4f}, stored {pos.unrealized_pnl:.4f}"
                )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _close_oldest_trade(self, symbol: str, exit_fill: Fill) -> None:
        """Mark the oldest open trade for this symbol as closed.

        Args:
            symbol: The symbol being closed.
            exit_fill: The fill that triggered the close.
        """
        for i, trade in enumerate(self._open_trades):
            if trade.symbol == symbol:
                trade.exit_fill = exit_fill
                trade.status = "closed"
                trade.reason_close = "signal"
                self._closed_trades.append(trade)
                self._open_trades.pop(i)
                return
