"""Opportunistic portfolio allocator for the V2 Funding Carry strategy.

V2-P4 decision context
-----------------------
Only P3c (Funding Carry) passed validation gates.  P3a (Directional ML) and
P3b (Cross-Sectional Momentum) are explicitly excluded.

The allocator is therefore minimal by design:
- Default state: 100 % cash.
- Allocation happens ONLY when a valid Funding Carry signal exists for a symbol.
- Maximum notional per pair is capped at ``max_notional_per_pair_pct`` of equity.
- Total deployed capital across all open pairs is capped at ``max_total_exposure_pct``.
- No allocation to P3a / P3b (rule enforced in ``AllocationDecision.strategy``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AllocatorConfig:
    """Static allocation rules for the opportunistic carry portfolio.

    Args:
        max_notional_per_pair_pct: Maximum fraction of total equity allocated to
            one open perp/spot pair (default 0.40 = 40 %).
        max_total_exposure_pct: Maximum fraction of total equity deployed across
            all open pairs simultaneously (default 0.80 = 80 %).
        max_open_pairs: Hard cap on the number of simultaneously open pairs.
        allowed_strategies: Whitelist of strategy names that may receive
            allocations.  P3a and P3b are deliberately absent.
        cash_buffer_pct: Minimum fraction of equity to keep as cash at all times
            (ensures we can always meet exit costs).
    """

    max_notional_per_pair_pct: float = 0.40
    max_total_exposure_pct: float = 0.80
    max_open_pairs: int = 2
    allowed_strategies: tuple[str, ...] = ("funding_carry",)
    cash_buffer_pct: float = 0.10


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class PairAllocation:
    """Allocation decision for one perp/spot pair.

    Args:
        symbol: Asset symbol (e.g. ``"BTC/USDT"``).
        strategy: Strategy name that generated the signal.
        approved: Whether the allocation is approved after applying all rules.
        notional_usd: Dollar notional allocated to the pair (0 if not approved).
        rejection_reason: Human-readable reason when ``approved=False``.
    """

    symbol: str
    strategy: str
    approved: bool
    notional_usd: float
    rejection_reason: str = ""


@dataclass
class AllocationDecision:
    """Full allocation decision for one evaluation step.

    Args:
        total_equity: Portfolio equity at the time of the decision.
        pairs: Allocation decisions for each candidate signal.
        total_deployed_usd: Sum of approved notionals.
        cash_usd: Remaining cash after approved deployments.
        n_approved: Number of approved pairs.
        n_rejected: Number of rejected signals.
    """

    total_equity: float
    pairs: list[PairAllocation] = field(default_factory=list)
    total_deployed_usd: float = 0.0
    cash_usd: float = 0.0
    n_approved: int = 0
    n_rejected: int = 0


# ---------------------------------------------------------------------------
# Allocator
# ---------------------------------------------------------------------------


class OpportunisticCarryAllocator:
    """Allocates capital opportunistically to the Funding Carry strategy only.

    Usage::

        allocator = OpportunisticCarryAllocator(config)
        decision = allocator.decide(
            equity=10_000.0,
            candidate_signals=[("BTC/USDT", "funding_carry"), ...],
            currently_open=["ETH/USDT"],
        )

    Args:
        config: Allocation rules.
    """

    def __init__(self, config: AllocatorConfig | None = None) -> None:
        self.config = config or AllocatorConfig()

    def decide(
        self,
        equity: float,
        candidate_signals: list[tuple[str, str]],
        currently_open: list[str],
    ) -> AllocationDecision:
        """Compute allocation for a set of candidate signals.

        Args:
            equity: Current portfolio equity in USD.
            candidate_signals: List of ``(symbol, strategy)`` tuples representing
                signals that passed their own entry filters.
            currently_open: Symbols with an already-open pair position.

        Returns:
            :class:`AllocationDecision` with per-pair approvals.
        """
        cfg = self.config
        decision = AllocationDecision(total_equity=equity, cash_usd=equity)

        max_per_pair = equity * cfg.max_notional_per_pair_pct
        max_total = equity * cfg.max_total_exposure_pct
        cash_reserve = equity * cfg.cash_buffer_pct

        currently_deployed = len(currently_open) * max_per_pair
        available_budget = min(max_total - currently_deployed, equity - cash_reserve)

        for symbol, strategy in candidate_signals:
            rejection = _check_rejection(
                symbol=symbol,
                strategy=strategy,
                config=cfg,
                currently_open=currently_open,
                n_approved_so_far=decision.n_approved,
                available_budget=available_budget,
                max_per_pair=max_per_pair,
            )
            if rejection:
                decision.pairs.append(PairAllocation(
                    symbol=symbol,
                    strategy=strategy,
                    approved=False,
                    notional_usd=0.0,
                    rejection_reason=rejection,
                ))
                decision.n_rejected += 1
            else:
                notional = min(max_per_pair, available_budget)
                decision.pairs.append(PairAllocation(
                    symbol=symbol,
                    strategy=strategy,
                    approved=True,
                    notional_usd=notional,
                ))
                decision.n_approved += 1
                available_budget -= notional
                decision.total_deployed_usd += notional

        decision.cash_usd = equity - decision.total_deployed_usd
        return decision

    def max_notional_for_equity(self, equity: float) -> float:
        """Return the maximum per-pair notional for the given equity level."""
        return equity * self.config.max_notional_per_pair_pct


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _check_rejection(
    symbol: str,
    strategy: str,
    config: AllocatorConfig,
    currently_open: list[str],
    n_approved_so_far: int,
    available_budget: float,
    max_per_pair: float,
) -> str:
    """Return a rejection reason string, or '' if approved."""
    if strategy not in config.allowed_strategies:
        return f"strategy_not_allowed:{strategy}"
    if symbol in currently_open:
        return "already_open"
    total_open = len(currently_open) + n_approved_so_far
    if total_open >= config.max_open_pairs:
        return "max_open_pairs_reached"
    if available_budget < max_per_pair * 0.5:
        return "insufficient_budget"
    return ""


AllocationStrategyName = Literal["funding_carry"]
