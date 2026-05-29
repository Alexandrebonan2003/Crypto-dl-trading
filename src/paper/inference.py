"""Live inference service for the V2-P6 Funding Carry paper trading.

Architecture
------------
For each D1 bar, the service:
  1. Receives a :class:`~src.paper.feed.BarSnapshot` from the feed.
  2. Runs :class:`~src.strategies.funding_carry.signal.FundingCarrySignalGenerator`.
  3. Applies :class:`~src.portfolio.allocator.OpportunisticCarryAllocator`.
  4. Applies :class:`~src.portfolio.risk_overlay.RiskOverlay`.
  5. Returns a :class:`InferenceDecision` with action + reason.

Possible actions
----------------
``ENTER``    Signal to open a new delta-neutral pair.
``EXIT``     Signal to close an existing pair.
``HOLD``     Position open, conditions still valid, do nothing.
``NO_TRADE`` No entry signal or rejected by allocator / overlay.
``HALT``     Circuit breaker or overlay hard-halt active.

No ML model is involved.  P3c is a rule-based strategy.  P3a and P3b are
explicitly excluded — the ``ALLOWED_STRATEGIES`` constant ensures this.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from loguru import logger

from src.paper.feed import BarSnapshot
from src.portfolio.allocator import AllocatorConfig, OpportunisticCarryAllocator
from src.portfolio.risk_overlay import (
    PortfolioRiskState,
    RiskOverlay,
    RiskOverlayConfig,
    TradeProposal,
)
from src.strategies.funding_carry.signal import (
    FundingCarrySignalConfig,
    FundingCarrySignalGenerator,
)

# ---------------------------------------------------------------------------
# P3c validated parameters (frozen — do not re-tune)
# ---------------------------------------------------------------------------

VALIDATED_SIGNAL_CONFIG = FundingCarrySignalConfig(
    entry_funding_threshold=0.00015,  # grid-search optimised
    entry_zscore_threshold=1.5,
    exit_funding_threshold=0.0,
    exit_zscore_threshold=0.0,
    max_hold_days=21,
)

VALIDATED_ALLOCATOR_CONFIG = AllocatorConfig(
    max_notional_per_pair_pct=0.40,
    max_total_exposure_pct=0.80,
    max_open_pairs=2,
    allowed_strategies=("funding_carry",),
    cash_buffer_pct=0.10,
)

VALIDATED_OVERLAY_CONFIG = RiskOverlayConfig(
    max_notional_per_pair_usd=5_000.0,
    max_total_exposure_pct=0.80,
    max_open_pairs=2,
    min_funding_edge_net_bps=50.0,
    max_basis_buffer_bps=25.0,
    daily_drawdown_halt_pct=0.04,
    weekly_drawdown_halt_pct=0.10,
    total_drawdown_halt_pct=0.20,
)

ROUND_TRIP_COST_BPS: float = 31.0  # 7.5 spot + 4.0 perp + 2.0 slip×4 legs ≈ 23.5; rounded up


# ---------------------------------------------------------------------------
# Decision types
# ---------------------------------------------------------------------------


class Action(StrEnum):
    """Possible paper trading actions for one symbol on one bar."""

    ENTER = "ENTER"
    EXIT = "EXIT"
    HOLD = "HOLD"
    NO_TRADE = "NO_TRADE"
    HALT = "HALT"


@dataclass
class InferenceDecision:
    """Full inference output for one symbol on one D1 bar.

    Args:
        symbol: Asset symbol.
        ts: Bar timestamp (UTC).
        action: Recommended action.
        reason: Human-readable explanation.
        notional_usd: Dollar notional to deploy (only set when ``action=ENTER``).
        signal_funding_rate: Funding rate that triggered the decision.
        signal_zscore: Funding z-score at decision time.
        expected_edge_bps: Net expected carry edge (bps) as computed by the overlay.
        overlay_notes: Diagnostic notes from the risk overlay.
    """

    symbol: str
    ts: datetime
    action: Action
    reason: str
    notional_usd: float = 0.0
    signal_funding_rate: float = 0.0
    signal_zscore: float = 0.0
    expected_edge_bps: float = 0.0
    overlay_notes: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Inference service
# ---------------------------------------------------------------------------


class LiveInferenceService:
    """Inference service for the Funding Carry paper trading session.

    Maintains position state across bars (which symbols are open, how long
    they have been held).  Must be called once per symbol per D1 bar in
    chronological order.

    Args:
        signal_config: P3c signal parameters (default: validated grid-search values).
        allocator_config: Allocator parameters.
        overlay_config: Risk overlay parameters.
        equity: Starting equity in USD.
    """

    def __init__(
        self,
        signal_config: FundingCarrySignalConfig | None = None,
        allocator_config: AllocatorConfig | None = None,
        overlay_config: RiskOverlayConfig | None = None,
        equity: float = 10_000.0,
    ) -> None:
        self._signal_gen = FundingCarrySignalGenerator(
            signal_config or VALIDATED_SIGNAL_CONFIG
        )
        self._allocator = OpportunisticCarryAllocator(
            allocator_config or VALIDATED_ALLOCATOR_CONFIG
        )
        self._overlay = RiskOverlay(
            overlay_config or VALIDATED_OVERLAY_CONFIG
        )

        self._equity = equity
        self._peak_equity = equity
        self._equity_yesterday = equity
        self._equity_7d_ago = equity

        # Symbol → days in position (0 = not in position)
        self._days_in_position: dict[str, int] = {}
        # Symbol → notional currently deployed
        self._deployed_notional: dict[str, float] = {}

        self._equity_history: list[float] = []

    # ------------------------------------------------------------------
    # State accessors
    # ------------------------------------------------------------------

    @property
    def equity(self) -> float:
        return self._equity

    @property
    def open_symbols(self) -> list[str]:
        return [s for s, d in self._days_in_position.items() if d > 0]

    @property
    def total_deployed_usd(self) -> float:
        return sum(self._deployed_notional.values())

    # ------------------------------------------------------------------
    # Equity update (called by executor after each bar settles)
    # ------------------------------------------------------------------

    def update_equity(self, new_equity: float) -> None:
        """Update portfolio equity after bar settlement.

        Must be called after the executor settles a bar so that
        circuit-breaker drawdown calculations remain accurate.
        """
        self._equity_history.append(new_equity)
        self._equity_yesterday = self._equity
        if len(self._equity_history) >= 7:
            self._equity_7d_ago = self._equity_history[-7]
        self._peak_equity = max(self._peak_equity, new_equity)
        self._equity = new_equity

    # ------------------------------------------------------------------
    # Main inference method
    # ------------------------------------------------------------------

    def infer(self, snapshot: BarSnapshot) -> InferenceDecision:
        """Compute the recommended action for one symbol on one bar.

        Args:
            snapshot: Market data snapshot from the feed.

        Returns:
            :class:`InferenceDecision` with action and full diagnostics.
        """
        symbol = snapshot.symbol
        ts = snapshot.ts
        days = self._days_in_position.get(symbol, 0)
        in_position = days > 0

        # --- Step 1: signal ---
        signal = self._signal_gen.generate(
            symbol=symbol,
            funding_rate=snapshot.funding_rate_8h,
            funding_zscore=snapshot.funding_zscore_30d,
            in_position=in_position,
            days_in_position=days,
        )

        # --- Step 2: handle exits immediately (no allocator/overlay needed) ---
        if in_position and signal.exit:
            self._days_in_position.pop(symbol, None)
            notional = self._deployed_notional.pop(symbol, 0.0)
            logger.info(f"[{ts.date()}] {symbol} EXIT reason={signal.reason}")
            return InferenceDecision(
                symbol=symbol,
                ts=ts,
                action=Action.EXIT,
                reason=signal.reason,
                notional_usd=notional,
                signal_funding_rate=signal.funding_rate,
                signal_zscore=signal.funding_zscore,
            )

        # --- Step 3: hold ---
        if in_position and not signal.exit:
            self._days_in_position[symbol] = days + 1
            return InferenceDecision(
                symbol=symbol,
                ts=ts,
                action=Action.HOLD,
                reason=signal.reason,
                notional_usd=self._deployed_notional.get(symbol, 0.0),
                signal_funding_rate=signal.funding_rate,
                signal_zscore=signal.funding_zscore,
            )

        # --- Step 4: no entry signal ---
        if not signal.enter:
            return InferenceDecision(
                symbol=symbol,
                ts=ts,
                action=Action.NO_TRADE,
                reason=signal.reason,
                signal_funding_rate=signal.funding_rate,
                signal_zscore=signal.funding_zscore,
            )

        # --- Step 5: apply allocator ---
        alloc_decision = self._allocator.decide(
            equity=self._equity,
            candidate_signals=[(symbol, "funding_carry")],
            currently_open=self.open_symbols,
        )
        pair_alloc = alloc_decision.pairs[0] if alloc_decision.pairs else None
        if pair_alloc is None or not pair_alloc.approved:
            rejection = pair_alloc.rejection_reason if pair_alloc else "allocator_error"
            logger.debug(f"[{ts.date()}] {symbol} allocator rejected: {rejection}")
            return InferenceDecision(
                symbol=symbol,
                ts=ts,
                action=Action.NO_TRADE,
                reason=f"allocator:{rejection}",
                signal_funding_rate=signal.funding_rate,
                signal_zscore=signal.funding_zscore,
            )

        notional = pair_alloc.notional_usd

        # --- Step 6: apply risk overlay ---
        proposal = TradeProposal(
            symbol=symbol,
            notional_usd=notional,
            funding_rate_8h=snapshot.funding_rate_8h,
            max_hold_days=self._signal_gen.config.max_hold_days,
            round_trip_cost_bps=ROUND_TRIP_COST_BPS,
            current_basis_bps=abs(snapshot.basis_bps),
        )
        risk_state = PortfolioRiskState(
            equity=self._equity,
            peak_equity=self._peak_equity,
            equity_yesterday=self._equity_yesterday,
            equity_7d_ago=self._equity_7d_ago,
            n_open_pairs=len(self.open_symbols),
            total_deployed_usd=self.total_deployed_usd,
            halted=False,
        )
        overlay = self._overlay.evaluate(proposal, risk_state, ts)

        if not overlay.approved:
            reasons_str = "; ".join(overlay.rejection_reasons)
            is_halt = any("dd" in r or "halt" in r for r in overlay.rejection_reasons)
            action = Action.HALT if is_halt else Action.NO_TRADE
            logger.debug(f"[{ts.date()}] {symbol} overlay rejected: {reasons_str}")
            return InferenceDecision(
                symbol=symbol,
                ts=ts,
                action=action,
                reason=f"overlay:{reasons_str}",
                signal_funding_rate=signal.funding_rate,
                signal_zscore=signal.funding_zscore,
                expected_edge_bps=overlay.expected_edge_bps,
                overlay_notes=overlay.notes,
            )

        # --- Step 7: approved → ENTER ---
        self._days_in_position[symbol] = 1
        self._deployed_notional[symbol] = notional
        logger.info(
            f"[{ts.date()}] {symbol} ENTER notional={notional:.0f} "
            f"rate={signal.funding_rate:.5f} z={signal.funding_zscore:.2f} "
            f"edge={overlay.expected_edge_bps:.1f}bps"
        )
        return InferenceDecision(
            symbol=symbol,
            ts=ts,
            action=Action.ENTER,
            reason=signal.reason,
            notional_usd=notional,
            signal_funding_rate=signal.funding_rate,
            signal_zscore=signal.funding_zscore,
            expected_edge_bps=overlay.expected_edge_bps,
            overlay_notes=overlay.notes,
        )
