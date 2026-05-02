"""Rule-based trading strategies: Donchian Breakout, MA Cross, RSI Mean Reversion."""

from collections import deque
from datetime import datetime

import numpy as np

from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.portfolio import Portfolio


class DonchianBreakout:
    """Donchian channel breakout strategy.

    Long if close > max(high[-entry_lookback:-1]).
    Exit if close < min(low[-exit_lookback:-1]).

    Args:
        symbol: Trading pair.
        entry_lookback: Lookback period for entry channel high (bars).
        exit_lookback: Lookback period for exit channel low (bars).
    """

    def __init__(
        self,
        symbol: str,
        entry_lookback: int = 55,
        exit_lookback: int = 20,
    ) -> None:
        self._symbol = symbol
        self._entry_lookback = entry_lookback
        self._exit_lookback = exit_lookback
        self._highs: deque[float] = deque(maxlen=entry_lookback)
        self._lows: deque[float] = deque(maxlen=exit_lookback)
        self._in_position = False

    def on_bar(
        self, ts: datetime, bar: dict, portfolio: Portfolio, pending_orders: list[Order]
    ) -> list[Order]:
        """Generate orders based on Donchian breakout logic.

        Args:
            ts: Bar close timestamp.
            bar: OHLCV dict.
            portfolio: Current portfolio.
            pending_orders: Pending unfilled orders.

        Returns:
            List of orders to submit (0 or 1).
        """
        self._highs.append(bar["high"])
        self._lows.append(bar["low"])

        if pending_orders:
            return []

        pos = portfolio.positions.get(self._symbol)
        close = bar["close"]
        orders: list[Order] = []

        if not self._in_position:
            if len(self._highs) == self._entry_lookback:
                # Use all but the last bar for the channel (exclude current bar)
                channel_high = max(list(self._highs)[:-1])
                if close > channel_high:
                    cash = portfolio.cash
                    qty = cash * 0.95 / close
                    if qty > 1e-8:
                        orders.append(
                            make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)
                        )
                        self._in_position = True
        else:
            if len(self._lows) == self._exit_lookback and pos is not None:
                channel_low = min(list(self._lows)[:-1])
                if close < channel_low:
                    orders.append(
                        make_order(
                            self._symbol, OrderSide.SELL, OrderType.MARKET, pos.qty_net, ts
                        )
                    )
                    self._in_position = False

        return orders


class MovingAverageCross:
    """Simple moving average crossover strategy.

    Long when fast MA > slow MA; flat when fast MA < slow MA.

    Args:
        symbol: Trading pair.
        fast: Fast MA period in bars.
        slow: Slow MA period in bars.
    """

    def __init__(self, symbol: str, fast: int = 20, slow: int = 100) -> None:
        self._symbol = symbol
        self._fast = fast
        self._slow = slow
        self._closes: deque[float] = deque(maxlen=slow)
        self._prev_signal: int = 0  # 1 = long, 0 = flat

    def on_bar(
        self, ts: datetime, bar: dict, portfolio: Portfolio, pending_orders: list[Order]
    ) -> list[Order]:
        """Generate orders based on MA crossover logic.

        Args:
            ts: Bar close timestamp.
            bar: OHLCV dict.
            portfolio: Current portfolio.
            pending_orders: Pending unfilled orders.

        Returns:
            List of orders to submit (0 or 1).
        """
        self._closes.append(bar["close"])

        if pending_orders or len(self._closes) < self._slow:
            return []

        closes = list(self._closes)
        ma_fast = float(np.mean(closes[-self._fast :]))
        ma_slow = float(np.mean(closes[-self._slow :]))

        signal = 1 if ma_fast > ma_slow else 0
        pos = portfolio.positions.get(self._symbol)
        orders: list[Order] = []
        close = bar["close"]

        if signal == 1 and self._prev_signal == 0 and pos is None:
            qty = portfolio.cash * 0.95 / close
            if qty > 1e-8:
                orders.append(
                    make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)
                )

        elif signal == 0 and self._prev_signal == 1 and pos is not None and pos.qty_net > 0:
            orders.append(
                make_order(self._symbol, OrderSide.SELL, OrderType.MARKET, pos.qty_net, ts)
            )

        self._prev_signal = signal
        return orders


class RSIMeanReversion:
    """RSI mean-reversion strategy.

    Long when RSI crosses above `oversold` from below.
    Exit when RSI > `overbought`.

    Args:
        symbol: Trading pair.
        period: RSI lookback period in bars.
        oversold: RSI level to enter long (crosses above from below).
        overbought: RSI level to exit long.
    """

    def __init__(
        self,
        symbol: str,
        period: int = 14,
        oversold: int = 30,
        overbought: int = 70,
    ) -> None:
        self._symbol = symbol
        self._period = period
        self._oversold = oversold
        self._overbought = overbought
        self._closes: deque[float] = deque(maxlen=period + 1)
        self._prev_rsi: float | None = None
        self._in_position = False

    def on_bar(
        self, ts: datetime, bar: dict, portfolio: Portfolio, pending_orders: list[Order]
    ) -> list[Order]:
        """Generate orders based on RSI signal.

        Args:
            ts: Bar close timestamp.
            bar: OHLCV dict.
            portfolio: Current portfolio.
            pending_orders: Pending unfilled orders.

        Returns:
            List of orders to submit (0 or 1).
        """
        self._closes.append(bar["close"])

        if pending_orders or len(self._closes) < self._period + 1:
            return []

        rsi = self._compute_rsi()
        orders: list[Order] = []
        pos = portfolio.positions.get(self._symbol)
        close = bar["close"]

        if not self._in_position:
            # Enter when RSI crosses above oversold (was below, now above)
            if (
                self._prev_rsi is not None
                and self._prev_rsi <= self._oversold
                and rsi > self._oversold
            ):
                qty = portfolio.cash * 0.95 / close
                if qty > 1e-8:
                    orders.append(
                        make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)
                    )
                    self._in_position = True
        else:
            # Exit when RSI exceeds overbought
            if rsi > self._overbought and pos is not None and pos.qty_net > 0:
                orders.append(
                    make_order(self._symbol, OrderSide.SELL, OrderType.MARKET, pos.qty_net, ts)
                )
                self._in_position = False

        self._prev_rsi = rsi
        return orders

    def _compute_rsi(self) -> float:
        """Compute Wilder RSI over the current window."""
        closes = list(self._closes)
        diffs = np.diff(closes)
        gains = np.where(diffs > 0, diffs, 0.0)
        losses = np.where(diffs < 0, -diffs, 0.0)
        avg_gain = float(np.mean(gains))
        avg_loss = float(np.mean(losses))
        if avg_loss == 0.0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))
