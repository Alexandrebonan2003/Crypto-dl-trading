"""Tests for OpportunisticCarryAllocator."""
from __future__ import annotations

import pytest

from src.portfolio.allocator import AllocatorConfig, OpportunisticCarryAllocator


@pytest.fixture()
def allocator() -> OpportunisticCarryAllocator:
    return OpportunisticCarryAllocator(AllocatorConfig(
        max_notional_per_pair_pct=0.40,
        max_total_exposure_pct=0.80,
        max_open_pairs=2,
        allowed_strategies=("funding_carry",),
        cash_buffer_pct=0.10,
    ))


def test_no_signal_stays_in_cash(allocator: OpportunisticCarryAllocator) -> None:
    decision = allocator.decide(10_000.0, candidate_signals=[], currently_open=[])
    assert decision.n_approved == 0
    assert decision.n_rejected == 0
    assert decision.cash_usd == 10_000.0
    assert decision.total_deployed_usd == 0.0


def test_single_valid_signal_approved(allocator: OpportunisticCarryAllocator) -> None:
    decision = allocator.decide(
        10_000.0,
        candidate_signals=[("BTC/USDT", "funding_carry")],
        currently_open=[],
    )
    assert decision.n_approved == 1
    assert decision.n_rejected == 0
    assert decision.pairs[0].approved is True
    assert decision.pairs[0].notional_usd == pytest.approx(4_000.0)


def test_disallowed_strategy_rejected(allocator: OpportunisticCarryAllocator) -> None:
    decision = allocator.decide(
        10_000.0,
        candidate_signals=[("BTC/USDT", "directional_ml")],
        currently_open=[],
    )
    assert decision.n_approved == 0
    assert decision.n_rejected == 1
    assert "not_allowed" in decision.pairs[0].rejection_reason


def test_already_open_symbol_rejected(allocator: OpportunisticCarryAllocator) -> None:
    decision = allocator.decide(
        10_000.0,
        candidate_signals=[("BTC/USDT", "funding_carry")],
        currently_open=["BTC/USDT"],
    )
    assert decision.n_approved == 0
    assert decision.pairs[0].rejection_reason == "already_open"


def test_max_open_pairs_enforced(allocator: OpportunisticCarryAllocator) -> None:
    # 2 pairs already open → no room for a third
    decision = allocator.decide(
        10_000.0,
        candidate_signals=[("SOL/USDT", "funding_carry")],
        currently_open=["BTC/USDT", "ETH/USDT"],
    )
    assert decision.n_approved == 0
    assert "max_open_pairs_reached" in decision.pairs[0].rejection_reason


def test_two_signals_both_approved(allocator: OpportunisticCarryAllocator) -> None:
    decision = allocator.decide(
        10_000.0,
        candidate_signals=[
            ("BTC/USDT", "funding_carry"),
            ("ETH/USDT", "funding_carry"),
        ],
        currently_open=[],
    )
    assert decision.n_approved == 2
    assert decision.n_rejected == 0
    assert decision.total_deployed_usd == pytest.approx(8_000.0)


def test_cash_buffer_respected(allocator: OpportunisticCarryAllocator) -> None:
    # Equity = 1000, buffer = 10% = 100 → max deployable = 800
    # Per pair = 40% × 1000 = 400
    decision = allocator.decide(
        1_000.0,
        candidate_signals=[
            ("BTC/USDT", "funding_carry"),
            ("ETH/USDT", "funding_carry"),
        ],
        currently_open=[],
    )
    # Both fit: 400 + 400 = 800 = max_total_exposure
    assert decision.n_approved == 2
    assert decision.cash_usd == pytest.approx(200.0)


def test_max_notional_for_equity(allocator: OpportunisticCarryAllocator) -> None:
    assert allocator.max_notional_for_equity(10_000.0) == pytest.approx(4_000.0)
    assert allocator.max_notional_for_equity(20_000.0) == pytest.approx(8_000.0)
