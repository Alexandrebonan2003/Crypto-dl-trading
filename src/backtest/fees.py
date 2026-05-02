"""Fee model for the backtest engine."""

from src.backtest.orders import Fill, OrderType
from src.config.costs import TradingCosts


class FeeModel:
    """Computes fees for fills based on order type.

    MARKET orders pay taker fee.
    LIMIT orders pay maker fee if they add liquidity (posted), taker if crossing.
    In practice we assume LIMIT orders are always maker (posted to book).

    Args:
        costs: TradingCosts with taker_fee_bps and maker_fee_bps.
    """

    def __init__(self, costs: TradingCosts) -> None:
        self._costs = costs

    def fee(self, fill: Fill, order_type: OrderType) -> float:
        """Compute fee for a given fill.

        Args:
            fill: The executed fill (price and qty already set).
            order_type: Type of the originating order.

        Returns:
            Fee amount in quote currency (USD).
        """
        notional = fill.price * fill.qty
        if order_type == OrderType.MARKET:
            rate = self._costs.taker_fee_bps / 10_000
        elif order_type == OrderType.LIMIT:
            rate = self._costs.maker_fee_bps / 10_000
        else:
            # STOP_MARKET triggers as taker
            rate = self._costs.taker_fee_bps / 10_000
        return notional * rate
