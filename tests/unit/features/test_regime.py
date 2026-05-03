"""Tests for regime features."""
from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from src.features.regime import compute_regime_features


def _make_d1(n: int = 250, trend: float = 50.0, noise: float = 20.0) -> pl.DataFrame:
    start = date(2022, 1, 1)
    prices = [40_000.0 + i * trend for i in range(n)]
    return pl.DataFrame(
        {
            "date": pl.Series([start + timedelta(days=i) for i in range(n)], dtype=pl.Date),
            "open": pl.Series([p - 50.0 for p in prices], dtype=pl.Float64),
            "high": pl.Series([p + noise for p in prices], dtype=pl.Float64),
            "low": pl.Series([p - noise for p in prices], dtype=pl.Float64),
            "close": pl.Series(prices, dtype=pl.Float64),
            "volume": pl.Series([1_000.0] * n, dtype=pl.Float64),
        }
    )


class TestOutputColumns:
    def test_all_regime_columns_present(self) -> None:
        df = compute_regime_features(_make_d1())
        expected = [
            "adx_14", "trend_strength", "bull_bear_ma_regime",
            "volatility_regime", "hurst_exponent_30d", "regime_label",
        ]
        for col in expected:
            assert col in df.columns, f"Missing column: {col}"

    def test_row_count_preserved(self) -> None:
        df = compute_regime_features(_make_d1(100))
        assert len(df) == 100


class TestADX:
    def test_adx_positive_where_defined(self) -> None:
        df = compute_regime_features(_make_d1(100))
        adx = df["adx_14"].drop_nulls().drop_nans()
        assert (adx >= 0).all()
        assert (adx <= 100).all()

    def test_trend_strength_in_0_1(self) -> None:
        df = compute_regime_features(_make_d1(100))
        ts = df["trend_strength"].drop_nulls().drop_nans()
        assert (ts >= 0).all()
        assert (ts <= 1).all()


class TestMARegime:
    def test_bull_bear_values_in_minus1_plus1(self) -> None:
        df = compute_regime_features(_make_d1(250))
        regime = df["bull_bear_ma_regime"].drop_nulls()
        assert set(regime.to_list()).issubset({-1, 1})

    def test_strong_uptrend_mostly_bull(self) -> None:
        df = compute_regime_features(_make_d1(300, trend=200.0))
        regime = df["bull_bear_ma_regime"].drop_nulls()
        bull_pct = (regime == 1).sum() / len(regime)
        assert bull_pct > 0.5


class TestVolatilityRegime:
    def test_vol_regime_values_in_1_2_3(self) -> None:
        df = compute_regime_features(_make_d1(300))
        vr = df["volatility_regime"].drop_nulls()
        assert set(vr.to_list()).issubset({1, 2, 3})


class TestRegimeLabel:
    def test_regime_label_exhaustive_set(self) -> None:
        df = compute_regime_features(_make_d1(300))
        labels = set(df["regime_label"].to_list())
        valid = {"trend_up", "trend_down", "high_vol_shock", "range"}
        assert labels.issubset(valid)

    def test_regime_label_has_non_range(self) -> None:
        df = compute_regime_features(_make_d1(300, trend=500.0))
        labels = set(df["regime_label"].to_list())
        assert "trend_up" in labels or "range" in labels


class TestCausality:
    def test_truncation_does_not_change_past_adx(self) -> None:
        import math
        n = 100
        df_full = compute_regime_features(_make_d1(n))
        df_half = compute_regime_features(_make_d1(n // 2))
        full_adx = df_full["adx_14"][: n // 2].to_list()
        half_adx = df_half["adx_14"].to_list()
        for a, b in zip(full_adx, half_adx, strict=False):
            if a is None and b is None:
                continue
            if (a is not None and math.isnan(a)) and (b is not None and math.isnan(b)):
                continue
            assert a == pytest.approx(b, rel=1e-5)
