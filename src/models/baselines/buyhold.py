"""Buy & Hold strategy — buys 99% of cash at first bar, holds forever."""

from datetime import datetime

from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.portfolio import Portfolio


class BuyHoldStrategy:
    """Buys 99% of available cash at the first bar as a MARKET order, then holds.

    Args:
        symbol: Trading pair to buy and hold.
    """

    def __init__(self, symbol: str) -> None:
        self._symbol = symbol
        self._entered = False

    def on_bar(
        self,
        ts: datetime,
        bar: dict,
        portfolio: Portfolio,
        pending_orders: list[Order],
    ) -> list[Order]:
        """Submit a MARKET BUY on the first bar, nothing afterwards.

        Args:
            ts: Bar close timestamp.
            bar: OHLCV dict.
            portfolio: Current portfolio state.
            pending_orders: Pending (unfilled) orders.

        Returns:
            A single MARKET BUY on the first bar, empty list thereafter.
        """
        if self._entered or pending_orders:
            return []
        self._entered = True
        qty = portfolio.cash * 0.99 / bar["close"]
        return [
            make_order(
                symbol=self._symbol,
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                qty=qty,
                ts_created=ts,
            )
        ]
