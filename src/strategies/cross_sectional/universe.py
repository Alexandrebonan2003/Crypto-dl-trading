"""Liquidity-based universe filter for cross-sectional strategies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl
from loguru import logger


@dataclass
class LiquidityFilter:
    """Filter assets based on rolling 30-day dollar volume and minimum history.

    All filtering is strictly causal: only bars with date <= ts are considered.

    Args:
        min_volume_usd_30d: Minimum average daily dollar volume (close × volume)
            over the trailing 30 bars.
        min_history_days: Minimum number of D1 bars required before inclusion.
    """

    min_volume_usd_30d: float = 50_000_000.0
    min_history_days: int = 90

    def filter(
        self,
        df_assets: dict[str, pl.DataFrame],
        ts: date,
    ) -> list[str]:
        """Return symbols eligible at ts.

        Args:
            df_assets: Symbol → D1 OHLCV DataFrame. Must contain 'date', 'close',
                and 'volume' columns.
            ts: Reference date (inclusive). Only bars <= ts are used.

        Returns:
            Sorted list of eligible symbols.
        """
        eligible: list[str] = []
        for symbol, df in df_assets.items():
            df_past = df.filter(pl.col("date") <= ts)
            if len(df_past) < self.min_history_days:
                logger.debug(
                    "Universe: {} excluded — {} bars < {} required (ts={})",
                    symbol,
                    len(df_past),
                    self.min_history_days,
                    ts,
                )
                continue

            df_30d = df_past.tail(30)
            if len(df_30d) < 5:
                continue

            mean_val = (df_30d["close"] * df_30d["volume"]).mean()
            avg_vol_usd: float = mean_val if isinstance(mean_val, float) else 0.0  # type: ignore[assignment]
            if avg_vol_usd >= self.min_volume_usd_30d:
                eligible.append(symbol)
            else:
                logger.debug(
                    "Universe: {} excluded — avg vol ${:.0f} < ${:.0f} (ts={})",
                    symbol,
                    avg_vol_usd,
                    self.min_volume_usd_30d,
                    ts,
                )
        return sorted(eligible)
