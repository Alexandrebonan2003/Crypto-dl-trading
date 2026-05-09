"""Funding carry signal generator.

Entry: funding_8h_rate > entry_funding_threshold AND funding_zscore_30d > entry_zscore_threshold
Exit: rate < exit_threshold OR zscore < exit_zscore OR hold >= max_hold_days

All signals consume pre-computed causal features from the D1 feature store
(funding_zscore_30d uses shift(1) before rolling, so bar-t uses data t-1..t-N).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FundingCarrySignalConfig:
    """Configuration for the funding carry signal generator.

    Args:
        entry_funding_threshold: Minimum 8h funding rate to enter.  At 0.0001
            (0.01 % / 8 h) this equals ~10.95 % annualised — a conservative floor
            that screens out noise.
        entry_zscore_threshold: Minimum 30-day z-score of the 8h rate to enter.
            z > 1.0 means funding is meaningfully above its recent mean.
        exit_funding_threshold: Exit if 8h rate falls below this (covers the case
            where funding turns flat or negative).
        exit_zscore_threshold: Exit if z-score falls below this (mean reversion).
        max_hold_days: Hard time-stop in calendar days.
        min_history_days: Minimum days of z-score history required before the first
            entry signal is issued.
    """

    entry_funding_threshold: float = 0.0001
    entry_zscore_threshold: float = 1.0
    exit_funding_threshold: float = 0.0
    exit_zscore_threshold: float = 0.0
    max_hold_days: int = 21
    min_history_days: int = 35


@dataclass
class FundingCarrySignal:
    """Signal output for one asset on one day.

    Args:
        enter: Open a new delta-neutral pair.
        exit: Close an existing pair.
        symbol: Asset symbol.
        funding_rate: Latest 8h funding rate used for this decision.
        funding_zscore: 30-day z-score of the funding rate.
        annualized_funding: funding_rate × 3 × 365 (approximate annual carry).
        reason: Human-readable explanation of the decision.
    """

    enter: bool
    exit: bool
    symbol: str
    funding_rate: float
    funding_zscore: float
    annualized_funding: float
    reason: str = ""


class FundingCarrySignalGenerator:
    """Rule-based signal generator for the funding carry strategy.

    The generator is stateless: callers maintain position state and pass it
    as arguments.  This makes the logic straightforward to unit-test.

    Args:
        config: Signal configuration.
    """

    def __init__(self, config: FundingCarrySignalConfig | None = None) -> None:
        self.config = config or FundingCarrySignalConfig()

    def generate(
        self,
        symbol: str,
        funding_rate: float,
        funding_zscore: float,
        in_position: bool,
        days_in_position: int,
    ) -> FundingCarrySignal:
        """Generate signal for a single (symbol, day) observation.

        Args:
            symbol: Asset symbol (e.g. ``"BTC/USDT"``).
            funding_rate: Current 8h funding rate.
            funding_zscore: 30-day z-score of the funding rate.
            in_position: Whether we currently hold an open pair for this symbol.
            days_in_position: Days elapsed since entry (0 if not in position).

        Returns:
            :class:`FundingCarrySignal` with enter/exit flags and diagnostics.
        """
        cfg = self.config
        ann = funding_rate * 3 * 365

        if in_position:
            # --- Exit conditions (evaluated in priority order) ---
            if days_in_position >= cfg.max_hold_days:
                return FundingCarrySignal(
                    enter=False, exit=True, symbol=symbol,
                    funding_rate=funding_rate, funding_zscore=funding_zscore,
                    annualized_funding=ann,
                    reason=f"time_stop_{days_in_position}d",
                )
            if funding_rate < cfg.exit_funding_threshold:
                return FundingCarrySignal(
                    enter=False, exit=True, symbol=symbol,
                    funding_rate=funding_rate, funding_zscore=funding_zscore,
                    annualized_funding=ann,
                    reason="negative_funding",
                )
            if funding_zscore < cfg.exit_zscore_threshold:
                return FundingCarrySignal(
                    enter=False, exit=True, symbol=symbol,
                    funding_rate=funding_rate, funding_zscore=funding_zscore,
                    annualized_funding=ann,
                    reason="zscore_normalized",
                )
            # Hold
            return FundingCarrySignal(
                enter=False, exit=False, symbol=symbol,
                funding_rate=funding_rate, funding_zscore=funding_zscore,
                annualized_funding=ann,
                reason="hold",
            )

        # --- Entry conditions ---
        if (
            funding_rate >= cfg.entry_funding_threshold
            and funding_zscore >= cfg.entry_zscore_threshold
        ):
            return FundingCarrySignal(
                enter=True, exit=False, symbol=symbol,
                funding_rate=funding_rate, funding_zscore=funding_zscore,
                annualized_funding=ann,
                reason=f"enter_rate={funding_rate:.5f}_z={funding_zscore:.2f}",
            )

        return FundingCarrySignal(
            enter=False, exit=False, symbol=symbol,
            funding_rate=funding_rate, funding_zscore=funding_zscore,
            annualized_funding=ann,
            reason="no_signal",
        )
