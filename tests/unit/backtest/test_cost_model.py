"""Tests for extended perp cost model."""

from __future__ import annotations

import polars as pl
import pytest

from src.backtest.cost_model import (
    D1_DIRECTIONAL_COSTS,
    D1_MAKER_COSTS,
    D1_STRESS_COSTS,
    PerpCostConfig,
    compute_stress_table,
    fee_bps,
    round_trip_cost_bps,
    slippage_bps,
)


class TestFeeBps:
    def test_taker_entry(self) -> None:
        cfg = PerpCostConfig(taker_fee_bps=7.5, entry_order_type="taker")
        assert fee_bps(cfg, "entry") == pytest.approx(7.5)

    def test_maker_entry(self) -> None:
        cfg = PerpCostConfig(maker_fee_bps=2.0, entry_order_type="maker")
        assert fee_bps(cfg, "entry") == pytest.approx(2.0)

    def test_taker_exit(self) -> None:
        cfg = PerpCostConfig(taker_fee_bps=7.5, exit_order_type="taker")
        assert fee_bps(cfg, "exit") == pytest.approx(7.5)

    def test_d1_directional_both_taker(self) -> None:
        assert fee_bps(D1_DIRECTIONAL_COSTS, "entry") == fee_bps(D1_DIRECTIONAL_COSTS, "exit")
        assert fee_bps(D1_DIRECTIONAL_COSTS, "entry") == pytest.approx(7.5)

    def test_d1_maker_both_maker(self) -> None:
        assert fee_bps(D1_MAKER_COSTS, "entry") == pytest.approx(2.0)
        assert fee_bps(D1_MAKER_COSTS, "exit") == pytest.approx(2.0)


class TestSlippageBps:
    def test_minimum_without_vol(self) -> None:
        cfg = PerpCostConfig(slippage_bps_min=2.0, slippage_k_vol=0.5)
        assert slippage_bps(cfg) == pytest.approx(2.0)

    def test_increases_with_vol(self) -> None:
        cfg = PerpCostConfig(slippage_bps_min=2.0, slippage_k_vol=0.5)
        s_low = slippage_bps(cfg, bar_atr_pct=0.01)
        s_high = slippage_bps(cfg, bar_atr_pct=0.05)
        assert s_high > s_low

    def test_always_nonnegative(self) -> None:
        cfg = PerpCostConfig(slippage_bps_min=0.0, slippage_k_vol=0.0)
        assert slippage_bps(cfg, bar_atr_pct=0.0) >= 0.0


class TestRoundTripCostBps:
    def test_includes_fees_and_slippage(self) -> None:
        cfg = PerpCostConfig(
            taker_fee_bps=7.5,
            slippage_bps_min=2.0,
            slippage_k_vol=0.0,
            funding_rate_8h=0.0,
            funding_periods_per_day=3,
            entry_order_type="taker",
            exit_order_type="taker",
        )
        cost = round_trip_cost_bps(cfg, bar_atr_pct=None, holding_days=0)
        # 7.5 + 7.5 entry/exit fees + 2.0 + 2.0 slippage = 19.0
        assert cost == pytest.approx(19.0)

    def test_funding_prorated_by_days(self) -> None:
        cfg = PerpCostConfig(
            taker_fee_bps=0.0,
            slippage_bps_min=0.0,
            slippage_k_vol=0.0,
            funding_rate_8h=0.0001,
            funding_periods_per_day=3,
        )
        cost_1d = round_trip_cost_bps(cfg, holding_days=1.0)
        cost_2d = round_trip_cost_bps(cfg, holding_days=2.0)
        assert cost_2d == pytest.approx(2 * cost_1d)

    def test_d1_directional_total_reasonable(self) -> None:
        cost = round_trip_cost_bps(D1_DIRECTIONAL_COSTS, bar_atr_pct=0.02, holding_days=1.5)
        # fees (15) + slippage (variable with atr) + funding (small) = positive finite value
        assert cost > 15.0
        assert cost < 500.0

    def test_stress_higher_than_baseline(self) -> None:
        base = round_trip_cost_bps(D1_DIRECTIONAL_COSTS, bar_atr_pct=0.02, holding_days=1.5)
        stress = round_trip_cost_bps(D1_STRESS_COSTS, bar_atr_pct=0.02, holding_days=1.5)
        assert stress > base


class TestStressTable:
    def test_returns_dataframe(self) -> None:
        df = compute_stress_table()
        assert isinstance(df, pl.DataFrame)

    def test_has_expected_scenarios(self) -> None:
        df = compute_stress_table()
        assert "baseline" in df["scenario"].to_list()
        assert "combo_stress" in df["scenario"].to_list()

    def test_stress_higher_total(self) -> None:
        df = compute_stress_table()
        baseline_bps = df.filter(pl.col("scenario") == "baseline")["total_bps"][0]
        stress_bps = df.filter(pl.col("scenario") == "combo_stress")["total_bps"][0]
        assert float(stress_bps) > float(baseline_bps)
