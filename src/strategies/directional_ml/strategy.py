"""Directional ML Strategy wrapper for the V2 backtest and walk-forward engines.

Converts pre-computed LGBM signals (stored in the DataFrame) into BacktestEngine
``on_bar`` orders.  The strategy is stateless after construction: all signals are
pre-computed during the walk-forward factory call to avoid any leakage.

Signal → Order mapping (D1, long-only spot):
    +1  → MARKET BUY  (enter long, size = ``position_fraction`` × equity)
    -1  → MARKET SELL (exit long if in position)
     0  → HOLD (no new order; keep existing position if any)

A ``max_hold_bars`` time-stop closes any open position after N bars, matching
the label's horizon so that the strategy's hold period is consistent with training.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl
from loguru import logger

from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.portfolio import Portfolio


class DirectionalMLStrategy:
    """Backtest strategy driven by pre-computed signal column.

    Designed for the V1-compatible ``BacktestEngine`` (spot, long-only).
    Only long signals are executed (short signals are ignored for V1 engine).
    For full long/short, use ``PerpBacktestEngine``.

    Args:
        df_signals: DataFrame with ``ts`` (or ``date``) and ``signal`` columns.
            Signal column: i8 — +1 enter long, -1 exit long, 0 hold.
        symbol: Trading pair symbol string.
        position_fraction: Fraction of available equity to deploy per trade.
        use_meta: If True, uses ``final_signal``; otherwise uses ``signal``.
        max_hold_bars: Time-stop — close position after N bars (matches label horizon).
    """

    name: str = "DirectionalML"
    instrument_type: str = "spot"

    def __init__(
        self,
        df_signals: pl.DataFrame,
        symbol: str = "BTC/USDT",
        position_fraction: float = 0.95,
        use_meta: bool = True,
        max_hold_bars: int = 5,
    ) -> None:
        self._symbol = symbol
        self._frac = position_fraction
        self._max_hold_bars = max_hold_bars

        has_final = use_meta and "final_signal" in df_signals.columns
        signal_col = "final_signal" if has_final else "signal"
        ts_col = "ts" if "ts" in df_signals.columns else "date"

        self._signals: dict[str, int] = {}
        for row in df_signals.select([ts_col, signal_col]).to_dicts():
            key = str(row[ts_col])[:10]  # YYYY-MM-DD
            self._signals[key] = int(row[signal_col])

        self._in_position: bool = False
        self._bars_in_position: int = 0
        logger.info(
            "DirectionalMLStrategy: {} signals loaded ({} signal_col='{}')",
            len(self._signals),
            symbol,
            signal_col,
        )

    def on_bar(
        self,
        ts: datetime,
        bar: dict,
        portfolio: Portfolio,
        pending_orders: list[Order],
    ) -> list[Order]:
        """Generate orders for the current bar.

        Args:
            ts: Bar close timestamp (UTC).
            bar: OHLCV dict.
            portfolio: Current portfolio state.
            pending_orders: Already pending orders.

        Returns:
            List of new orders (0 or 1).
        """
        key = str(ts)[:10]
        signal = self._signals.get(key, 0)

        orders: list[Order] = []

        # Time-stop: close position after max_hold_bars bars
        time_stop = self._in_position and self._bars_in_position >= self._max_hold_bars

        if self._in_position:
            self._bars_in_position += 1

        if signal == 1 and not self._in_position:
            cash = portfolio.cash
            price = bar["close"]
            if cash > 10 and price > 0:
                qty = (cash * self._frac) / price
                orders.append(
                    make_order(
                        symbol=self._symbol,
                        side=OrderSide.BUY,
                        order_type=OrderType.MARKET,
                        qty=qty,
                        ts_created=ts,
                    )
                )
                self._in_position = True
                self._bars_in_position = 0

        elif (signal == -1 or time_stop) and self._in_position:
            pos = portfolio.positions.get(self._symbol)
            if pos and pos.qty_net > 0:
                orders.append(
                    make_order(
                        symbol=self._symbol,
                        side=OrderSide.SELL,
                        order_type=OrderType.MARKET,
                        qty=pos.qty_net,
                        ts_created=ts,
                    )
                )
            self._in_position = False
            self._bars_in_position = 0

        return orders

    def required_features(self) -> list[str]:
        """Return empty list — this strategy uses pre-computed signals."""
        return []
