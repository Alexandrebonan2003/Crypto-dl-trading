"""Volatility-targeted position sizing for DL direction strategies."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
from loguru import logger

from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.portfolio import Portfolio


def vol_target_fraction(
    target_vol_annual: float,
    realized_vol_annual: float,
    max_fraction: float = 0.95,
    min_fraction: float = 0.05,
) -> float:
    """Compute position fraction to target a given annualised volatility.

    Args:
        target_vol_annual: Desired annualised volatility (e.g., 0.15 for 15%).
        realized_vol_annual: Current realised annualised volatility.
        max_fraction: Upper bound — prevents leverage.
        min_fraction: Lower bound — prevents zero positions on extreme vol.

    Returns:
        Position fraction in [min_fraction, max_fraction].
    """
    if realized_vol_annual <= 1e-8:
        return min_fraction
    fraction = target_vol_annual / realized_vol_annual
    return float(np.clip(fraction, min_fraction, max_fraction))


class VolSizedDLStrategy:
    """DL direction strategy with volatility-targeted position sizing.

    Wraps pre-computed directional probabilities with dynamic position
    sizing based on realised volatility. When vol is high the position
    fraction decreases proportionally; when vol is low it increases up
    to ``max_position_pct`` (but never exceeds it — no leverage).

    Args:
        predictions: DataFrame with columns ``ts`` and ``prob_up``.
        vol_data: DataFrame with columns ``ts`` and ``realized_vol_std_24h``
            (annualised realised volatility). Must cover the prediction period.
        symbol: Trading symbol string.
        target_vol_annual: Target annualised volatility for sizing.
        max_position_pct: Upper cap on position fraction.
        threshold_long: Probability above which a long entry is triggered.
        threshold_short: Probability below which a long exit is triggered.
    """

    def __init__(
        self,
        predictions: pl.DataFrame,
        vol_data: pl.DataFrame,
        symbol: str,
        target_vol_annual: float = 0.15,
        max_position_pct: float = 0.95,
        threshold_long: float = 0.55,
        threshold_short: float = 0.45,
    ) -> None:
        self._symbol = symbol
        self._default_pct = max_position_pct

        # Pre-compute signal dict
        self._signals: dict[datetime, int] = {}
        for row in predictions.iter_rows(named=True):
            p = float(row["prob_up"])
            if p >= threshold_long:
                self._signals[row["ts"]] = 1
            elif p <= threshold_short:
                self._signals[row["ts"]] = -1
            else:
                self._signals[row["ts"]] = 0

        # Pre-compute vol-targeted position fraction dict
        self._position_pcts: dict[datetime, float] = {}
        for row in vol_data.iter_rows(named=True):
            rv = float(row.get("realized_vol_std_24h") or 0.0)
            pct = vol_target_fraction(target_vol_annual, rv, max_fraction=max_position_pct)
            self._position_pcts[row["ts"]] = pct

        n_long = sum(1 for v in self._signals.values() if v == 1)
        avg_pct = (
            float(np.mean(list(self._position_pcts.values())))
            if self._position_pcts
            else max_position_pct
        )
        logger.debug(
            "VolSizedDLStrategy {}: long_signals={} avg_position_pct={:.1%}",
            symbol,
            n_long,
            avg_pct,
        )

    def on_bar(
        self,
        ts: datetime,
        bar: dict,
        portfolio: Portfolio,
        pending_orders: list[Order],
    ) -> list[Order]:
        """Generate orders with vol-targeted position sizing.

        Args:
            ts: Timestamp of the current bar.
            bar: OHLCV dict for the current bar.
            portfolio: Current portfolio state.
            pending_orders: Already pending orders.

        Returns:
            List of new orders to submit.
        """
        signal = self._signals.get(ts, 0)
        pos = portfolio._positions.get(self._symbol)
        in_long = pos is not None and pos.qty_net > 1e-9

        orders: list[Order] = []

        if signal == 1 and not in_long:
            position_pct = self._position_pcts.get(ts, self._default_pct)
            cash = portfolio._cash * position_pct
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
