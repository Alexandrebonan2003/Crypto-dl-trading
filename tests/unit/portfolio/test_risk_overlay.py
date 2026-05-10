"""Tests for RiskOverlay."""
from __future__ import annotations

import pytest

from src.portfolio.risk_overlay import (
    PortfolioRiskState,
    RiskOverlay,
    RiskOverlayConfig,
    TradeProposal,
)


def _state(**kwargs: float | int | bool) -> PortfolioRiskState:
    defaults: dict = dict(
        equity=10_000.0,
        peak_equity=10_000.0,
        equity_yesterday=10_000.0,
        equity_7d_ago=10_000.0,
        n_open_pairs=0,
        total_deployed_usd=0.0,
        halted=False,
    )
    defaults.update(kwargs)
    return PortfolioRiskState(**defaults)  # type: ignore[arg-type]


def _proposal(**kwargs: float | int | str) -> TradeProposal:
    defaults: dict = dict(
        symbol="BTC/USDT",
        notional_usd=4_000.0,
        funding_rate_8h=0.00020,  # above threshold, generous carry
        max_hold_days=21,
        round_trip_cost_bps=31.0,
        current_basis_bps=0.0,
    )
    defaults.update(kwargs)
    return TradeProposal(**defaults)  # type: ignore[arg-type]


@pytest.fixture()
def overlay() -> RiskOverlay:
    return RiskOverlay(RiskOverlayConfig(
        max_notional_per_pair_usd=5_000.0,
        max_total_exposure_pct=0.80,
        max_open_pairs=2,
        min_funding_edge_net_bps=50.0,
        max_basis_buffer_bps=25.0,
        daily_drawdown_halt_pct=0.04,
        weekly_drawdown_halt_pct=0.10,
        total_drawdown_halt_pct=0.20,
    ))


def test_clean_proposal_approved(overlay: RiskOverlay) -> None:
    dec = overlay.evaluate(_proposal(), _state())
    assert dec.approved is True
    assert dec.rejection_reasons == []


def test_halted_portfolio_blocks_entry(overlay: RiskOverlay) -> None:
    dec = overlay.evaluate(_proposal(), _state(halted=True))
    assert dec.approved is False
    assert any("portfolio_halted" in r for r in dec.rejection_reasons)


def test_daily_drawdown_halt(overlay: RiskOverlay) -> None:
    # equity dropped 5 % today → exceeds 4 % halt
    dec = overlay.evaluate(_proposal(), _state(equity=9_480.0, equity_yesterday=10_000.0))
    assert dec.approved is False
    assert any("daily_dd" in r for r in dec.rejection_reasons)


def test_weekly_drawdown_halt(overlay: RiskOverlay) -> None:
    # equity dropped 12 % from 7d ago → exceeds 10 % halt
    dec = overlay.evaluate(_proposal(), _state(equity=8_800.0, equity_7d_ago=10_000.0))
    assert dec.approved is False
    assert any("weekly_dd" in r for r in dec.rejection_reasons)


def test_total_drawdown_halt(overlay: RiskOverlay) -> None:
    # equity dropped 25 % from peak → exceeds 20 % halt
    dec = overlay.evaluate(_proposal(), _state(equity=7_400.0, peak_equity=10_000.0))
    assert dec.approved is False
    assert any("total_dd" in r for r in dec.rejection_reasons)


def test_notional_exceeds_cap_rejected(overlay: RiskOverlay) -> None:
    dec = overlay.evaluate(_proposal(notional_usd=6_000.0), _state())
    assert dec.approved is False
    assert any("notional_exceeds_cap" in r for r in dec.rejection_reasons)


def test_max_open_pairs_rejected(overlay: RiskOverlay) -> None:
    dec = overlay.evaluate(_proposal(), _state(n_open_pairs=2))
    assert dec.approved is False
    assert any("max_pairs_reached" in r for r in dec.rejection_reasons)


def test_exposure_budget_exceeded(overlay: RiskOverlay) -> None:
    # 8000 already deployed, budget = 80 % × 10k = 8000 → no room
    dec = overlay.evaluate(_proposal(notional_usd=4_000.0), _state(total_deployed_usd=8_000.0))
    assert dec.approved is False
    assert any("exposure_budget_exceeded" in r for r in dec.rejection_reasons)


def test_basis_too_wide_rejected(overlay: RiskOverlay) -> None:
    dec = overlay.evaluate(_proposal(current_basis_bps=30.0), _state())
    assert dec.approved is False
    assert any("basis_too_wide" in r for r in dec.rejection_reasons)


def test_insufficient_edge_rejected(overlay: RiskOverlay) -> None:
    # Very low funding rate → edge below minimum
    dec = overlay.evaluate(_proposal(funding_rate_8h=0.00001), _state())
    assert dec.approved is False
    assert any("insufficient_edge" in r for r in dec.rejection_reasons)


def test_expected_edge_computed(overlay: RiskOverlay) -> None:
    # rate=0.00020, hold=21d → funding_bps = 0.00020 × 3 × 21 × 10000 = 126 bps
    dec = overlay.evaluate(_proposal(funding_rate_8h=0.00020, max_hold_days=21), _state())
    assert dec.expected_edge_bps == pytest.approx(126.0 - 31.0)


def test_circuit_breakers_none_triggered(overlay: RiskOverlay) -> None:
    breakers = overlay.check_circuit_breakers(_state())
    assert breakers == []


def test_circuit_breakers_daily_triggered(overlay: RiskOverlay) -> None:
    breakers = overlay.check_circuit_breakers(_state(equity=9_400.0, equity_yesterday=10_000.0))
    assert "daily_dd" in breakers
