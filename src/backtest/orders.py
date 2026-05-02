"""Order, Fill, and Trade data structures for the backtest engine."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class OrderSide(StrEnum):
    """Direction of an order."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    """Execution type of an order."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_MARKET = "STOP_MARKET"


class OrderStatus(StrEnum):
    """Lifecycle status of an order."""

    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class Order:
    """An instruction to buy or sell an asset.

    Args:
        id: Unique order identifier.
        ts_created: UTC timestamp when the order was created.
        symbol: Trading pair (e.g. 'BTC/USDT').
        side: BUY or SELL.
        type: MARKET, LIMIT, or STOP_MARKET.
        qty: Quantity in base asset.
        limit_price: Required for LIMIT orders.
        stop_price: Required for STOP_MARKET orders.
        status: Current lifecycle status.
    """

    id: str
    ts_created: datetime
    symbol: str
    side: OrderSide
    type: OrderType
    qty: float
    limit_price: float | None = None
    stop_price: float | None = None
    status: OrderStatus = OrderStatus.PENDING


def make_order(
    symbol: str,
    side: OrderSide,
    order_type: OrderType,
    qty: float,
    ts_created: datetime,
    limit_price: float | None = None,
    stop_price: float | None = None,
) -> Order:
    """Create an Order with an auto-generated UUID.

    Args:
        symbol: Trading pair.
        side: BUY or SELL.
        order_type: MARKET, LIMIT, or STOP_MARKET.
        qty: Quantity in base asset.
        ts_created: UTC creation timestamp.
        limit_price: Optional limit price.
        stop_price: Optional stop trigger price.

    Returns:
        A new Order with PENDING status.
    """
    return Order(
        id=str(uuid.uuid4()),
        ts_created=ts_created,
        symbol=symbol,
        side=side,
        type=order_type,
        qty=qty,
        limit_price=limit_price,
        stop_price=stop_price,
    )


@dataclass(frozen=True)
class Fill:
    """The execution record of an order.

    Args:
        order_id: ID of the corresponding Order.
        symbol: Trading pair (carried from Order for portfolio bookkeeping).
        ts_filled: UTC timestamp of the fill.
        price: Executed price (including slippage).
        qty: Filled quantity.
        fee_paid: Absolute fee in quote currency (USD).
        slippage_bps: Slippage applied in basis points.
    """

    order_id: str
    symbol: str
    ts_filled: datetime
    price: float
    qty: float
    fee_paid: float
    slippage_bps: float


@dataclass
class Trade:
    """A round-trip trade from entry to exit.

    Args:
        id: Unique trade identifier.
        symbol: Trading pair.
        side: Opening side (BUY = long, SELL = short).
        qty: Trade size in base asset.
        entry_fill: Fill that opened the trade.
        exit_fill: Fill that closed the trade (None if open).
        status: 'open' or 'closed'.
        reason_close: Why the trade was closed (e.g. 'signal', 'stop', 'eod').
    """

    id: str
    symbol: str
    side: OrderSide
    qty: float
    entry_fill: Fill
    exit_fill: Fill | None = None
    status: str = "open"
    reason_close: str | None = None

    @property
    def pnl_net(self) -> float | None:
        """Net PnL after fees, or None if the trade is still open."""
        if self.exit_fill is None:
            return None
        if self.side == OrderSide.BUY:
            gross = (self.exit_fill.price - self.entry_fill.price) * self.qty
        else:
            gross = (self.entry_fill.price - self.exit_fill.price) * self.qty
        return gross - self.entry_fill.fee_paid - self.exit_fill.fee_paid

    @property
    def is_winner(self) -> bool | None:
        """True if PnL > 0, False if <= 0, None if open."""
        pnl = self.pnl_net
        if pnl is None:
            return None
        return pnl > 0


def make_trade(symbol: str, side: OrderSide, qty: float, entry_fill: Fill) -> Trade:
    """Create a new open Trade from an entry fill.

    Args:
        symbol: Trading pair.
        side: Opening side.
        qty: Trade size.
        entry_fill: Execution record of the entry.

    Returns:
        A new Trade with status='open'.
    """
    return Trade(
        id=str(uuid.uuid4()),
        symbol=symbol,
        side=side,
        qty=qty,
        entry_fill=entry_fill,
    )


@dataclass
class PortfolioSnapshot:
    """Point-in-time snapshot of portfolio state.

    Args:
        ts: Snapshot timestamp.
        cash: Available cash in USD.
        equity: Total equity (cash + unrealized PnL).
        unrealized_pnl: Sum of unrealized PnL across open positions.
        realized_pnl: Cumulative realized PnL since inception.
        n_positions: Number of open positions.
    """

    ts: datetime
    cash: float
    equity: float
    unrealized_pnl: float
    realized_pnl: float
    n_positions: int = field(default=0)
