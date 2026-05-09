"""Cross-sectional momentum strategy with weekly rebalancing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import polars as pl
from loguru import logger

from src.strategies.base import Signal
from src.strategies.cross_sectional.ranker import MomentumRanker
from src.strategies.cross_sectional.universe import LiquidityFilter


@dataclass
class CrossSectionalConfig:
    """Configuration for the cross-sectional momentum strategy.

    Args:
        n_long: Number of assets in the long leg (top-ranked).
        n_short: Number of assets in the short leg (bottom-ranked).
            Set to 0 or use long_only=True for a long-only variant.
        long_only: If True the short leg is suppressed entirely.
        rebalance_weekday: Day of week for rebalancing (0=Mon … 6=Sun).
        min_dispersion: Minimum composite z-score spread (top − bottom)
            required to open a position.  Below this threshold the strategy
            emits only 'flat' signals.
        position_fraction: Fraction of equity allocated per leg.
            E.g. 0.45 means 45% long + 45% short = 90% deployed.
    """

    n_long: int = 1
    n_short: int = 1
    long_only: bool = False
    rebalance_weekday: int = 0  # Monday
    min_dispersion: float = 0.3
    position_fraction: float = 0.45


class CrossSectionalMomentumStrategy:
    """Weekly rebalancing cross-sectional momentum strategy.

    On each rebalancing day (default: Monday):
    1. Filter the universe for liquid assets (LiquidityFilter).
    2. Rank assets by composite momentum score (MomentumRanker).
    3. Emit 'long' for top-N, 'short' for bottom-N, 'flat' for the rest.
    4. If score dispersion is below min_dispersion, emit all 'flat' instead.

    On non-rebalancing days: returns an empty list (no action).

    Args:
        config: Strategy configuration.
        ranker: Momentum ranker instance.
        universe_filter: Liquidity filter instance.
    """

    name: str = "CrossSectionalMomentum"
    instrument_type: str = "perp"

    def __init__(
        self,
        config: CrossSectionalConfig,
        ranker: MomentumRanker,
        universe_filter: LiquidityFilter,
    ) -> None:
        self._config = config
        self._ranker = ranker
        self._universe_filter = universe_filter

    # ------------------------------------------------------------------

    def generate_signals(
        self,
        df_assets: dict[str, pl.DataFrame],
        ts: date,
    ) -> list[Signal]:
        """Generate rebalancing signals for a given date.

        Args:
            df_assets: Symbol → D1 OHLCV DataFrame (must contain 'date' column).
            ts: Current date (bar close, UTC).

        Returns:
            List of Signal objects.  Empty list on non-rebalancing days.
        """
        if ts.weekday() != self._config.rebalance_weekday:
            return []

        eligible = self._universe_filter.filter(df_assets, ts)
        min_assets = self._config.n_long + (
            0 if self._config.long_only else self._config.n_short
        )
        if len(eligible) < max(min_assets, 2):
            logger.debug(
                "CrossSectional: not enough eligible assets at {} ({} < {})",
                ts,
                len(eligible),
                min_assets,
            )
            return []

        ranking = self._ranker.rank(df_assets, ts, eligible)
        if len(ranking) == 0:
            return []

        scores = ranking["score"].to_numpy()
        dispersion = float(scores[0] - scores[-1])
        if dispersion < self._config.min_dispersion:
            logger.debug(
                "CrossSectional: low dispersion {:.3f} < {:.3f} at {} → flat",
                dispersion,
                self._config.min_dispersion,
                ts,
            )
            ts_dt = datetime.combine(ts, datetime.min.time())
            return [
                Signal(symbol=sym, side="flat", confidence=0.0, timestamp=ts_dt)
                for sym in eligible
            ]

        ts_dt = datetime.combine(ts, datetime.min.time())
        signals: list[Signal] = []

        syms = ranking["symbol"].to_list()
        top_symbols = syms[: self._config.n_long]
        bottom_symbols = [] if self._config.long_only else syms[-self._config.n_short :]

        for sym in top_symbols:
            signals.append(
                Signal(
                    symbol=sym,
                    side="long",
                    confidence=1.0 / self._config.n_long,
                    timestamp=ts_dt,
                    metadata={"dispersion": dispersion, "score": float(scores[0])},
                )
            )

        for sym in bottom_symbols:
            signals.append(
                Signal(
                    symbol=sym,
                    side="short",
                    confidence=1.0 / self._config.n_short,
                    timestamp=ts_dt,
                    metadata={"dispersion": dispersion, "score": float(scores[-1])},
                )
            )

        long_short_set = set(top_symbols + bottom_symbols)
        for sym in eligible:
            if sym not in long_short_set:
                signals.append(
                    Signal(symbol=sym, side="flat", confidence=0.0, timestamp=ts_dt)
                )

        logger.info(
            "CrossSectional rebalance {}: long={}, short={}, dispersion={:.3f}",
            ts,
            top_symbols,
            bottom_symbols,
            dispersion,
        )
        return signals

    def required_features(self) -> list[str]:
        """Return empty list — strategy uses raw OHLCV close prices."""
        return []
