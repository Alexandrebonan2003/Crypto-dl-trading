"""Risk overlay for the V2 Funding Carry opportunistic strategy.

The overlay is the last gate before any trade is executed.  It validates that
the expected carry edge after all costs exceeds a minimum threshold, that
position limits are respected, and that portfolio-level circuit breakers have
not been tripped.

Design principles
-----------------
- Conservative by default: when uncertain, block the trade.
- Carry-specific: rules are calibrated for a low-frequency delta-neutral strategy
  (10–15 trades / year / symbol), not for a high-frequency directional strategy.
- No leverage at portfolio level: max total exposure is 80 % of equity.
- The overlay does NOT manage positions already open — it only approves new ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskOverlayConfig:
    """Risk parameters for the Funding Carry overlay.

    Args:
        max_notional_per_pair_usd: Hard cap on notional for any single pair.
            Prevents oversizing when equity is large.
        max_total_exposure_pct: Maximum fraction of equity deployed (0.80).
        max_open_pairs: Maximum simultaneous open pairs (2 = BTC + ETH).
        min_funding_edge_net_bps: Minimum expected net carry edge in basis points
            per round trip before a trade is approved.  At 31 bps round-trip costs
            a minimum edge of 50 bps means expected funding must cover costs by
            at least 50 bps.
        max_basis_buffer_bps: Maximum tolerated adverse basis at entry.  If the
            current spot/perp basis already exceeds this, reject the trade.
        daily_drawdown_halt_pct: No new entries if today's equity loss exceeds
            this fraction of yesterday's equity (0.04 = 4 %).
        weekly_drawdown_halt_pct: No new entries if weekly equity loss exceeds
            this fraction (0.10 = 10 %).
        total_drawdown_halt_pct: Full halt if equity has declined more than this
            fraction from the peak equity recorded (0.20 = 20 %).
    """

    max_notional_per_pair_usd: float = 5_000.0
    max_total_exposure_pct: float = 0.80
    max_open_pairs: int = 2
    min_funding_edge_net_bps: float = 50.0
    max_basis_buffer_bps: float = 25.0
    daily_drawdown_halt_pct: float = 0.04
    weekly_drawdown_halt_pct: float = 0.10
    total_drawdown_halt_pct: float = 0.20


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class TradeProposal:
    """A proposed carry trade that the overlay evaluates.

    Args:
        symbol: Asset symbol (e.g. ``"BTC/USDT"``).
        notional_usd: Intended deployment notional.
        funding_rate_8h: Current 8h funding rate (fraction, e.g. 0.00015).
        max_hold_days: Expected maximum hold duration in calendar days.
        round_trip_cost_bps: Total expected round-trip cost in bps (fees + slippage).
        current_basis_bps: Observed spot/perp basis at entry time (abs value, bps).
    """

    symbol: str
    notional_usd: float
    funding_rate_8h: float
    max_hold_days: int = 21
    round_trip_cost_bps: float = 31.0
    current_basis_bps: float = 0.0


@dataclass
class OverlayDecision:
    """Result of one overlay evaluation.

    Args:
        approved: Whether the trade proposal is approved.
        rejection_reasons: List of rules that were violated.
        expected_edge_bps: Estimated net carry edge in bps (funding × 3 × hold_days × 10000
            minus round_trip_cost_bps).
        notes: Additional diagnostic information.
    """

    approved: bool
    rejection_reasons: list[str] = field(default_factory=list)
    expected_edge_bps: float = 0.0
    notes: dict[str, Any] = field(default_factory=dict)


@dataclass
class PortfolioRiskState:
    """Snapshot of portfolio-level risk state used by the overlay.

    Args:
        equity: Current portfolio equity in USD.
        peak_equity: All-time peak equity (for total DD calculation).
        equity_yesterday: Equity at previous day close.
        equity_7d_ago: Equity 7 calendar days ago.
        n_open_pairs: Number of currently open perp/spot pairs.
        total_deployed_usd: Sum of notionals currently deployed.
        halted: Whether the overlay is currently in a hard halt state.
        halted_until: Datetime until which the halt is active (None if no active halt).
    """

    equity: float
    peak_equity: float
    equity_yesterday: float
    equity_7d_ago: float
    n_open_pairs: int = 0
    total_deployed_usd: float = 0.0
    halted: bool = False
    halted_until: datetime | None = None


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------


class RiskOverlay:
    """Evaluates a trade proposal against all risk rules.

    The overlay is stateless: callers pass the current
    :class:`PortfolioRiskState` at each evaluation point.

    Args:
        config: Risk parameter configuration.
    """

    def __init__(self, config: RiskOverlayConfig | None = None) -> None:
        self.config = config or RiskOverlayConfig()

    def evaluate(
        self,
        proposal: TradeProposal,
        state: PortfolioRiskState,
        ts: datetime | None = None,
    ) -> OverlayDecision:
        """Evaluate a trade proposal against all risk rules.

        Args:
            proposal: The proposed carry trade.
            state: Current portfolio risk state.
            ts: Evaluation timestamp (used for halt expiry checks).

        Returns:
            :class:`OverlayDecision` with approval status and diagnostics.
        """
        cfg = self.config
        reasons: list[str] = []

        # --- Hard halt check ------------------------------------------------
        if state.halted:
            if ts is not None and state.halted_until is not None:
                if ts < state.halted_until:
                    reasons.append("portfolio_halted")
            else:
                reasons.append("portfolio_halted")

        # --- Circuit breakers -----------------------------------------------
        if state.equity_yesterday > 0:
            daily_dd = (state.equity_yesterday - state.equity) / state.equity_yesterday
            if daily_dd > cfg.daily_drawdown_halt_pct:
                reasons.append(
                    f"daily_dd_exceeded:{daily_dd:.1%}>{cfg.daily_drawdown_halt_pct:.1%}"
                )

        if state.equity_7d_ago > 0:
            weekly_dd = (state.equity_7d_ago - state.equity) / state.equity_7d_ago
            if weekly_dd > cfg.weekly_drawdown_halt_pct:
                reasons.append(
                    f"weekly_dd_exceeded:{weekly_dd:.1%}>{cfg.weekly_drawdown_halt_pct:.1%}"
                )

        if state.peak_equity > 0:
            total_dd = (state.peak_equity - state.equity) / state.peak_equity
            if total_dd > cfg.total_drawdown_halt_pct:
                reasons.append(
                    f"total_dd_exceeded:{total_dd:.1%}>{cfg.total_drawdown_halt_pct:.1%}"
                )

        # --- Position limits ------------------------------------------------
        if proposal.notional_usd > cfg.max_notional_per_pair_usd:
            reasons.append(
                f"notional_exceeds_cap:{proposal.notional_usd:.0f}>{cfg.max_notional_per_pair_usd:.0f}"
            )

        if state.n_open_pairs >= cfg.max_open_pairs:
            reasons.append(f"max_pairs_reached:{state.n_open_pairs}")

        remaining_budget = (
            state.equity * cfg.max_total_exposure_pct
            - state.total_deployed_usd
        )
        if proposal.notional_usd > remaining_budget:
            reasons.append(
                f"exposure_budget_exceeded:need={proposal.notional_usd:.0f}"
                f">available={remaining_budget:.0f}"
            )

        # --- Basis guard ----------------------------------------------------
        if proposal.current_basis_bps > cfg.max_basis_buffer_bps:
            reasons.append(
                f"basis_too_wide:{proposal.current_basis_bps:.1f}bps>"
                f"{cfg.max_basis_buffer_bps:.1f}bps"
            )

        # --- Funding edge check ---------------------------------------------
        # Expected funding income (bps) = rate × 3 payments/day × hold_days × 10000
        expected_funding_bps = (
            proposal.funding_rate_8h * 3 * proposal.max_hold_days * 10_000
        )
        expected_edge_bps = expected_funding_bps - proposal.round_trip_cost_bps
        if expected_edge_bps < cfg.min_funding_edge_net_bps:
            reasons.append(
                f"insufficient_edge:{expected_edge_bps:.1f}bps<{cfg.min_funding_edge_net_bps:.1f}bps"
            )

        approved = len(reasons) == 0
        return OverlayDecision(
            approved=approved,
            rejection_reasons=reasons,
            expected_edge_bps=expected_edge_bps,
            notes={
                "expected_funding_bps": round(expected_funding_bps, 2),
                "round_trip_cost_bps": proposal.round_trip_cost_bps,
                "daily_dd": round(
                    (state.equity_yesterday - state.equity) / max(state.equity_yesterday, 1.0), 4
                ),
                "total_dd": round(
                    (state.peak_equity - state.equity) / max(state.peak_equity, 1.0), 4
                ),
            },
        )

    def check_circuit_breakers(self, state: PortfolioRiskState) -> list[str]:
        """Return active circuit breaker names without evaluating a specific trade.

        Useful for portfolio-level monitoring independent of any signal.
        """
        triggered: list[str] = []
        cfg = self.config

        if state.halted:
            triggered.append("halted")

        if state.equity_yesterday > 0:
            daily_dd = (state.equity_yesterday - state.equity) / state.equity_yesterday
            if daily_dd > cfg.daily_drawdown_halt_pct:
                triggered.append("daily_dd")

        if state.equity_7d_ago > 0:
            weekly_dd = (state.equity_7d_ago - state.equity) / state.equity_7d_ago
            if weekly_dd > cfg.weekly_drawdown_halt_pct:
                triggered.append("weekly_dd")

        if state.peak_equity > 0:
            total_dd = (state.peak_equity - state.equity) / state.peak_equity
            if total_dd > cfg.total_drawdown_halt_pct:
                triggered.append("total_dd")

        return triggered
