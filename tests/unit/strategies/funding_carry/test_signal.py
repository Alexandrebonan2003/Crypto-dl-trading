"""Tests for FundingCarrySignalGenerator."""
from __future__ import annotations

import pytest

from src.strategies.funding_carry.signal import (
    FundingCarrySignalConfig,
    FundingCarrySignalGenerator,
)


@pytest.fixture()
def gen() -> FundingCarrySignalGenerator:
    cfg = FundingCarrySignalConfig(
        entry_funding_threshold=0.0001,
        entry_zscore_threshold=1.0,
        exit_funding_threshold=0.0,
        exit_zscore_threshold=0.0,
        max_hold_days=21,
    )
    return FundingCarrySignalGenerator(cfg)


def test_enters_when_funding_and_zscore_high(gen: FundingCarrySignalGenerator) -> None:
    sig = gen.generate("BTC/USDT", 0.0005, 2.0, in_position=False, days_in_position=0)
    assert sig.enter is True
    assert sig.exit is False


def test_no_entry_when_funding_below_threshold(gen: FundingCarrySignalGenerator) -> None:
    sig = gen.generate("BTC/USDT", 0.00005, 2.0, in_position=False, days_in_position=0)
    assert sig.enter is False
    assert sig.exit is False


def test_no_entry_when_zscore_below_threshold(gen: FundingCarrySignalGenerator) -> None:
    sig = gen.generate("BTC/USDT", 0.0005, 0.5, in_position=False, days_in_position=0)
    assert sig.enter is False
    assert sig.exit is False


def test_holds_while_conditions_met(gen: FundingCarrySignalGenerator) -> None:
    sig = gen.generate("BTC/USDT", 0.0005, 1.5, in_position=True, days_in_position=5)
    assert sig.enter is False
    assert sig.exit is False
    assert sig.reason == "hold"


def test_exits_on_negative_funding(gen: FundingCarrySignalGenerator) -> None:
    sig = gen.generate("BTC/USDT", -0.0001, 0.5, in_position=True, days_in_position=3)
    assert sig.exit is True
    assert "negative_funding" in sig.reason


def test_exits_when_zscore_normalizes(gen: FundingCarrySignalGenerator) -> None:
    sig = gen.generate("BTC/USDT", 0.0001, -0.5, in_position=True, days_in_position=7)
    assert sig.exit is True
    assert "zscore_normalized" in sig.reason


def test_exits_on_time_stop(gen: FundingCarrySignalGenerator) -> None:
    sig = gen.generate("BTC/USDT", 0.0005, 2.0, in_position=True, days_in_position=21)
    assert sig.exit is True
    assert "time_stop" in sig.reason


def test_annualized_funding_formula(gen: FundingCarrySignalGenerator) -> None:
    rate = 0.001
    sig = gen.generate("BTC/USDT", rate, 2.0, in_position=False, days_in_position=0)
    expected = rate * 3 * 365
    assert abs(sig.annualized_funding - expected) < 1e-9


def test_no_enter_while_in_position(gen: FundingCarrySignalGenerator) -> None:
    # Even with perfect conditions, should not enter while already in position
    sig = gen.generate("BTC/USDT", 0.001, 3.0, in_position=True, days_in_position=1)
    assert sig.enter is False


def test_time_stop_takes_priority_over_hold(gen: FundingCarrySignalGenerator) -> None:
    # High funding, high zscore, but time stop reached → exit
    sig = gen.generate("BTC/USDT", 0.001, 3.0, in_position=True, days_in_position=21)
    assert sig.exit is True
    assert "time_stop" in sig.reason
