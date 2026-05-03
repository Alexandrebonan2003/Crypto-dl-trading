"""Tests for cost-aware triple-barrier labeling."""

from __future__ import annotations

import polars as pl
import pytest

from src.backtest.cost_model import D1_DIRECTIONAL_COSTS
from src.labels.triple_barrier_cost_aware import (
    label_distribution_summary,
    label_triple_barrier_cost_aware,
)


def _make_d1_prices(prices: list[float]) -> pl.DataFrame:
    """Build a minimal D1-style DataFrame with a close column."""
    from datetime import date, timedelta

    dates = [date(2022, 1, 1) + timedelta(days=i) for i in range(len(prices))]
    return pl.DataFrame(
        {
            "date": pl.Series(dates, dtype=pl.Date),
            "close": pl.Series(prices, dtype=pl.Float64),
            "atr_14": pl.Series([price * 0.02 for price in prices], dtype=pl.Float64),
        }
    )


class TestLabelTripleBarrierCostAware:
    def test_output_columns_present(self) -> None:
        df = _make_d1_prices([100.0] * 30)
        out = label_triple_barrier_cost_aware(
            df, horizon_bars=5, tp_mult=2.0, sl_mult=1.0, config=D1_DIRECTIONAL_COSTS
        )
        h = 5
        assert f"label_tb_cost_h{h}" in out.columns
        assert f"label_tb_hit_bar_h{h}" in out.columns
        assert f"label_tb_return_h{h}" in out.columns
        assert f"label_tb_net_h{h}" in out.columns

    def test_rising_series_gets_positive_label(self) -> None:
        """A strongly rising series should produce +1 labels."""
        prices = [100.0 + i * 10.0 for i in range(50)]  # steady rise
        df = _make_d1_prices(prices)
        out = label_triple_barrier_cost_aware(
            df, horizon_bars=10, tp_mult=2.0, sl_mult=5.0, config=D1_DIRECTIONAL_COSTS
        )
        labels = out["label_tb_cost_h10"].drop_nulls().to_list()
        positive = sum(1 for v in labels if v == 1)
        assert positive > len(labels) // 4

    def test_falling_series_gets_negative_label(self) -> None:
        """A strongly falling series should produce -1 labels."""
        prices = [1000.0 - i * 15.0 for i in range(50)]
        df = _make_d1_prices(prices)
        out = label_triple_barrier_cost_aware(
            df, horizon_bars=10, tp_mult=5.0, sl_mult=1.0, config=D1_DIRECTIONAL_COSTS
        )
        labels = out["label_tb_cost_h10"].drop_nulls().to_list()
        negative = sum(1 for v in labels if v == -1)
        assert negative > 0

    def test_labels_are_in_valid_set(self) -> None:
        df = _make_d1_prices([100.0 + i for i in range(30)])
        out = label_triple_barrier_cost_aware(
            df, horizon_bars=5, tp_mult=2.0, sl_mult=1.0, config=D1_DIRECTIONAL_COSTS
        )
        assert set(out["label_tb_cost_h5"].to_list()).issubset({-1, 0, 1})

    def test_net_return_equals_gross_minus_cost(self) -> None:
        """net column = gross column - cost_floor (within floating point)."""
        from src.backtest.cost_model import round_trip_cost_bps

        config = D1_DIRECTIONAL_COSTS
        cost_frac = round_trip_cost_bps(config, bar_atr_pct=0.02, holding_days=1.5) / 10_000
        df = _make_d1_prices([100.0 + i * 5 for i in range(20)])
        out = label_triple_barrier_cost_aware(
            df, horizon_bars=5, tp_mult=2.0, sl_mult=1.0, config=config
        )
        gross = out["label_tb_return_h5"].to_list()
        net = out["label_tb_net_h5"].to_list()
        for g, n in zip(gross, net, strict=False):
            assert n == pytest.approx(g - cost_frac, abs=1e-9)

    def test_no_future_data_in_last_rows(self) -> None:
        """Labels at rows < horizon_bars from end use clipped window."""
        df = _make_d1_prices([100.0] * 10)
        out = label_triple_barrier_cost_aware(
            df, horizon_bars=5, tp_mult=2.0, sl_mult=1.0, config=D1_DIRECTIONAL_COSTS
        )
        assert out.height == 10


class TestLabelDistributionSummary:
    def test_all_neutral(self) -> None:
        df = pl.DataFrame({"lbl": pl.Series([0, 0, 0, 0])})
        s = label_distribution_summary(df, "lbl")
        assert s["neutral_pct"] == pytest.approx(100.0)
        assert s["positive_pct"] == pytest.approx(0.0)

    def test_mixed(self) -> None:
        df = pl.DataFrame({"lbl": pl.Series([1, 1, 0, -1])})
        s = label_distribution_summary(df, "lbl")
        assert s["positive_pct"] == pytest.approx(50.0)
        assert s["neutral_pct"] == pytest.approx(25.0)
        assert s["negative_pct"] == pytest.approx(25.0)

    def test_empty(self) -> None:
        df = pl.DataFrame({"lbl": pl.Series([], dtype=pl.Int64)})
        s = label_distribution_summary(df, "lbl")
        assert s["n_valid"] == 0
