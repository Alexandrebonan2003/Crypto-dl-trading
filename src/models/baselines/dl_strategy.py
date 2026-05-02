"""Backtest strategy wrapper for pre-computed DL model predictions."""

from __future__ import annotations

from datetime import datetime

import polars as pl
from loguru import logger

from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.portfolio import Portfolio


class DLDirectionStrategy:
    """Long-only strategy driven by pre-computed directional probabilities.

    At each bar the strategy looks up the pre-computed probability of an "up"
    move (class 1 of a binary DL classifier). Orders are generated using a
    symmetric threshold band:

    - prob_up ≥ threshold_long → enter long (if not already in position)
    - prob_up ≤ threshold_short → exit long (if in position)
    - Otherwise → hold

    Args:
        predictions: DataFrame with columns ``ts`` (UTC datetime) and
            ``prob_up`` (float in [0, 1]).
        symbol: Trading symbol, e.g. ``"BTC/USDT"``.
        threshold_long: Probability above which a long entry is triggered.
        threshold_short: Probability below which a long exit is triggered.
        position_pct: Fraction of available cash used per entry order.
    """

    def __init__(
        self,
        predictions: pl.DataFrame,
        symbol: str,
        threshold_long: float = 0.55,
        threshold_short: float = 0.45,
        position_pct: float = 0.95,
    ) -> None:
        self._symbol = symbol
        self._threshold_long = threshold_long
        self._threshold_short = threshold_short
        self._position_pct = position_pct

        # Pre-compute signal: ts → {-1, 0, 1}
        self._signals: dict[datetime, int] = {}
        for row in predictions.iter_rows(named=True):
            p = float(row["prob_up"])
            if p >= threshold_long:
                self._signals[row["ts"]] = 1
            elif p <= threshold_short:
                self._signals[row["ts"]] = -1
            else:
                self._signals[row["ts"]] = 0

        logger.debug(
            "DLDirectionStrategy {}: {} signal bars (long={:.0%} short={:.0%})",
            symbol,
            len(self._signals),
            sum(v == 1 for v in self._signals.values()) / max(1, len(self._signals)),
            sum(v == -1 for v in self._signals.values()) / max(1, len(self._signals)),
        )

    def on_bar(
        self,
        ts: datetime,
        bar: dict,
        portfolio: Portfolio,
        pending_orders: list[Order],
    ) -> list[Order]:
        """Generate orders based on the pre-computed signal for this bar.

        Args:
            ts: Timestamp of the current bar.
            bar: OHLCV data dict for the current bar.
            portfolio: Current portfolio state.
            pending_orders: Orders already pending execution.

        Returns:
            List of new orders to submit (may be empty).
        """
        signal = self._signals.get(ts, 0)
        pos = portfolio._positions.get(self._symbol)
        in_long = pos is not None and pos.qty_net > 1e-9

        orders: list[Order] = []

        if signal == 1 and not in_long:
            cash = portfolio._cash * self._position_pct
            price = bar.get("close", 0.0)
            if price > 1e-9 and cash > 1.0:
                qty = cash / price
                orders.append(
                    make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)
                )

        elif signal == -1 and in_long and pos is not None:
            orders.append(
                make_order(self._symbol, OrderSide.SELL, OrderType.MARKET, pos.qty_net, ts)
            )

        return orders
