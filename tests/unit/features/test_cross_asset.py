"""Tests for cross-asset features."""
from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from src.features.cross_asset import compute_cross_asset_features


def _make_d1(n: int = 60, base_price: float = 40_000.0, growth: float = 100.0) -> pl.DataFrame:
    start = date(2022, 1, 1)
    prices = [base_price + i * growth for i in range(n)]
    return pl.DataFrame(
        {
            "date": pl.Series([start + timedelta(days=i) for i in range(n)], dtype=pl.Date),
            "open": pl.Series([p - 50.0 for p in prices], dtype=pl.Float64),
            "high": pl.Series([p + 200.0 for p in prices], dtype=pl.Float64),
            "low": pl.Series([p - 200.0 for p in prices], dtype=pl.Float64),
            "close": pl.Series(prices, dtype=pl.Float64),
            "volume": pl.Series([1_000.0] * n, dtype=pl.Float64),
        }
    )


def _make_assets(n: int = 60) -> dict[str, pl.DataFrame]:
    return {
        "BTC/USDT": _make_d1(n, base_price=40_000.0, growth=100.0),
        "ETH/USDT": _make_d1(n, base_price=2_000.0, growth=5.0),
        "SOL/USDT": _make_d1(n, base_price=100.0, growth=0.5),
    }


class TestCrossAssetFeatures:
    def test_returns_dict_with_all_symbols(self) -> None:
        assets = _make_assets()
        results = compute_cross_asset_features(assets)
        assert set(results.keys()) == set(assets.keys())

    def test_ratio_column_for_non_pivot(self) -> None:
        assets = _make_assets()
        results = compute_cross_asset_features(assets)
        # ETH and SOL should have ratio columns
        assert "eth_btc_ratio" in results["ETH/USDT"].columns
        assert "sol_btc_ratio" in results["SOL/USDT"].columns

    def test_ratio_zscore_column_present(self) -> None:
        assets = _make_assets()
        results = compute_cross_asset_features(assets)
        assert "eth_btc_ratio_zscore_30d" in results["ETH/USDT"].columns

    def test_correlation_columns_for_non_pivot(self) -> None:
        assets = _make_assets()
        results = compute_cross_asset_features(assets)
        assert "eth_btc_corr_30d" in results["ETH/USDT"].columns
        assert "eth_btc_corr_90d" in results["ETH/USDT"].columns

    def test_beta_column_for_non_pivot(self) -> None:
        assets = _make_assets()
        results = compute_cross_asset_features(assets)
        assert "eth_btc_beta_30d" in results["ETH/USDT"].columns

    def test_cross_dispersion_present_for_all(self) -> None:
        assets = _make_assets(60)
        results = compute_cross_asset_features(assets)
        for sym in assets:
            assert "cross_dispersion_7d" in results[sym].columns

    def test_missing_pivot_returns_original(self) -> None:
        assets = {"ETH/USDT": _make_d1(30), "SOL/USDT": _make_d1(30)}
        results = compute_cross_asset_features(assets, pivot="BTC/USDT")
        # No pivot → returns unchanged
        assert "eth_btc_ratio" not in results["ETH/USDT"].columns

    def test_causality_ratio_uses_shifted_close(self) -> None:
        """The ratio at row 0 should be null (no prior close)."""
        assets = _make_assets(30)
        results = compute_cross_asset_features(assets)
        ratio_row0 = results["ETH/USDT"]["eth_btc_ratio"][0]
        # First row: shift(1) → null, so ratio is null or NaN
        assert ratio_row0 is None or str(ratio_row0) in {"nan", "null", "None"}
