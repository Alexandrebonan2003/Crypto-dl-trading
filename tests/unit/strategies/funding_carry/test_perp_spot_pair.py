"""Tests for PerpSpotPair delta-neutral pair manager."""
from __future__ import annotations

import pytest

from src.strategies.funding_carry.perp_spot_pair import PerpSpotPair, PerpSpotPairConfig


@pytest.fixture()
def pair() -> PerpSpotPair:
    cfg = PerpSpotPairConfig(
        spot_taker_fee_bps=7.5,
        perp_taker_fee_bps=4.0,
        slippage_bps=2.0,
        basis_divergence_threshold=0.01,
    )
    return PerpSpotPair(cfg)


def test_initial_state_is_closed(pair: PerpSpotPair) -> None:
    assert pair.is_open is False
    assert pair.days_held == 0
    assert pair.symbol is None


def test_open_deducts_entry_cost(pair: PerpSpotPair) -> None:
    cost = pair.open("BTC/USDT", notional_usd=10_000.0, entry_spot_price=50_000.0)
    assert pair.is_open is True
    # spot_fee + perp_fee + slippage×2legs
    expected = 10_000 * (7.5 + 4.0 + 2.0 * 2) / 10_000
    assert abs(cost - expected) < 1e-6


def test_cannot_open_twice(pair: PerpSpotPair) -> None:
    pair.open("BTC/USDT", 5_000.0, 50_000.0)
    with pytest.raises(ValueError, match="already open"):
        pair.open("BTC/USDT", 5_000.0, 50_000.0)


def test_collect_funding_short_receives_positive(pair: PerpSpotPair) -> None:
    pair.open("BTC/USDT", 10_000.0, 50_000.0)
    # Daily rate sum = 3 × 0.0001 = 0.0003
    income = pair.collect_funding(0.0003)
    assert income == pytest.approx(10_000.0 * 0.0003, rel=1e-6)
    assert income > 0  # short receives positive funding
    assert pair.days_held == 1


def test_collect_funding_short_pays_negative(pair: PerpSpotPair) -> None:
    pair.open("BTC/USDT", 10_000.0, 50_000.0)
    income = pair.collect_funding(-0.0003)  # negative funding → short pays
    assert income < 0


def test_delta_neutral_price_pnl_approximately_zero(pair: PerpSpotPair) -> None:
    """If perp ≈ spot, price legs cancel out."""
    entry = 50_000.0
    pair.open("BTC/USDT", 10_000.0, entry_spot_price=entry, entry_perp_price=entry)
    pair.collect_funding(0.0003)

    exit_px = 55_000.0
    result = pair.close(exit_spot_price=exit_px, exit_perp_price=exit_px)

    # spot_pnl + perp_pnl should be approximately 0 (delta neutral)
    net_price = result.spot_pnl + result.perp_pnl
    assert abs(net_price) < 1e-6


def test_net_pnl_is_funding_minus_costs_when_price_unchanged(pair: PerpSpotPair) -> None:
    price = 50_000.0
    pair.open("BTC/USDT", 10_000.0, price, price)
    daily = 0.0003
    pair.collect_funding(daily)  # 1 day

    result = pair.close(exit_spot_price=price, exit_perp_price=price)

    expected_net = daily * 10_000 - result.entry_cost - result.exit_cost
    assert abs(result.net_pnl - expected_net) < 1e-6


def test_basis_divergence_detected_above_threshold(pair: PerpSpotPair) -> None:
    assert pair.check_basis_divergence(50_000.0, 50_600.0) is True  # > 1%


def test_basis_divergence_not_detected_below_threshold(pair: PerpSpotPair) -> None:
    assert pair.check_basis_divergence(50_000.0, 50_400.0) is False  # 0.8% < 1%


def test_close_resets_state(pair: PerpSpotPair) -> None:
    pair.open("BTC/USDT", 10_000.0, 50_000.0)
    pair.collect_funding(0.0003)
    pair.close(exit_spot_price=51_000.0)

    assert pair.is_open is False
    assert pair.days_held == 0


def test_close_without_open_raises(pair: PerpSpotPair) -> None:
    with pytest.raises(ValueError, match="No open position"):
        pair.close(50_000.0)


def test_collect_without_open_raises(pair: PerpSpotPair) -> None:
    with pytest.raises(ValueError, match="No open position"):
        pair.collect_funding(0.0003)


def test_positive_funding_days_tracking(pair: PerpSpotPair) -> None:
    pair.open("BTC/USDT", 10_000.0, 50_000.0)
    pair.collect_funding(0.0003)   # positive
    pair.collect_funding(-0.0001)  # negative
    pair.collect_funding(0.0002)   # positive
    result = pair.close(50_000.0)
    assert result.n_positive_funding_days == 2
    assert result.hold_days == 3
