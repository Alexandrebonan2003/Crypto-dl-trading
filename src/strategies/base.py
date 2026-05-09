"""Base protocol and data structures for V2 multi-strategy architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

import polars as pl


@dataclass
class Signal:
    """Trading signal emitted by a strategy.

    Args:
        symbol: Trading pair (e.g. 'BTC/USDT').
        side: 'long', 'short', or 'flat' (exit / no position).
        confidence: Model confidence in [0, 1].
        timestamp: UTC timestamp at which signal was generated.
        metadata: Optional diagnostic info (probabilities, feature values, etc.).
    """

    symbol: str
    side: Literal["long", "short", "flat"]
    confidence: float
    timestamp: datetime
    metadata: dict = field(default_factory=dict)


class Strategy(Protocol):
    """Common interface for all V2 strategies."""

    name: str
    instrument_type: Literal["spot", "perp", "spot_perp_pair"]

    def generate_signals(
        self,
        features: pl.DataFrame,
        ts: datetime,
    ) -> list[Signal]:
        """Generate trading signals at timestamp ts.

        Args:
            features: Feature DataFrame containing all available features up to ts.
            ts: Current UTC timestamp (bar close).

        Returns:
            List of Signal objects (may be empty if abstaining).
        """
        ...

    def required_features(self) -> list[str]:
        """Return list of feature column names required by this strategy.

        Returns:
            Feature column names the strategy needs in ``features`` DataFrame.
        """
        ...
