"""Tests for the feature store pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from src.config.constants import Symbol, Timeframe
from src.features.pipeline import FeaturePipelineConfig, FeatureStoreBuilder
from tests.fixtures.ohlcv_toy import make_ohlcv


def test_feature_pipeline_config_defaults() -> None:
    """Default config has all 3 families and a schema version."""
    config = FeaturePipelineConfig()
    assert config.schema_version == "v1"
    assert "momentum" in config.families
    assert "volatility" in config.families
    assert "volume" in config.families


def test_feature_pipeline_config_from_yaml() -> None:
    """Config can be loaded from a YAML file."""
    yaml_path = Path(__file__).parents[3] / "configs" / "datasets" / "feature_store_v1.yaml"
    if not yaml_path.exists():
        pytest.skip("feature_store_v1.yaml not found")
    config = FeaturePipelineConfig.from_yaml(yaml_path)
    assert config.schema_version == "v1"
    assert set(config.families) == {"momentum", "volatility", "volume"}


def test_builder_all_feature_families_present() -> None:
    """Output df contains all expected columns from all 3 families."""
    df = make_ohlcv(n_bars=200)

    with patch("src.features.pipeline.load_ohlcv", return_value=df):
        builder = FeatureStoreBuilder()
        result = builder.build(Symbol.BTC_USDT, Timeframe.H1)

    # Momentum columns
    assert "log_return_1h" in result.columns
    assert "macd_line" in result.columns
    assert "time_since_new_high_30d" in result.columns
    # Volatility columns
    assert "atr_14" in result.columns
    assert "realized_vol_std_24h" in result.columns
    assert "vol_regime_flag" in result.columns
    # Volume columns
    assert "obv" in result.columns
    assert "volume_zscore_24h" in result.columns
    assert "up_volume_ratio_24h" in result.columns


def test_builder_schema_version_present() -> None:
    """Output df contains schema_version column with correct value."""
    df = make_ohlcv(n_bars=100)

    with patch("src.features.pipeline.load_ohlcv", return_value=df):
        builder = FeatureStoreBuilder()
        result = builder.build(Symbol.BTC_USDT, Timeframe.H1)

    assert "schema_version" in result.columns
    assert result["schema_version"][0] == "v1"


def test_builder_causal_no_violations() -> None:
    """Audit must pass (0 violations) on the built feature store."""
    df = make_ohlcv(n_bars=100)

    with patch("src.features.pipeline.load_ohlcv", return_value=df):
        builder = FeatureStoreBuilder()
        # build() already calls audit_time_monotonicity and raises on violations
        result = builder.build(Symbol.BTC_USDT, Timeframe.H1)

    assert len(result) == 100


def test_feature_pipeline_config_from_v2_yaml() -> None:
    """V2 config YAML can be loaded and contains 7 families."""
    yaml_path = Path(__file__).parents[3] / "configs" / "datasets" / "feature_store_v2.yaml"
    if not yaml_path.exists():
        pytest.skip("feature_store_v2.yaml not found")
    config = FeaturePipelineConfig.from_yaml(yaml_path)
    assert config.schema_version == "v2"
    v2_families = {"momentum", "volatility", "volume", "regime", "calendar",
                   "derivatives", "cross_asset"}
    assert set(config.families) == v2_families


def test_builder_v2_regime_family() -> None:
    """V2 config with regime family produces regime columns."""
    from datetime import date, timedelta
    start = date(2022, 1, 1)
    n = 300
    prices = [40_000.0 + i * 50 for i in range(n)]
    df = pl.DataFrame({
        "date": pl.Series([start + timedelta(days=i) for i in range(n)], dtype=pl.Date),
        "open": pl.Series([p - 50.0 for p in prices], dtype=pl.Float64),
        "high": pl.Series([p + 200.0 for p in prices], dtype=pl.Float64),
        "low": pl.Series([p - 200.0 for p in prices], dtype=pl.Float64),
        "close": pl.Series(prices, dtype=pl.Float64),
        "volume": pl.Series([1_000.0] * n, dtype=pl.Float64),
    })
    config = FeaturePipelineConfig(schema_version="v2", families=["regime"])
    builder = FeatureStoreBuilder(config=config)
    result = builder.build_from_df(df)
    assert "adx_14" in result.columns
    assert "regime_label" in result.columns
    assert result["schema_version"][0] == "v2"


def test_builder_v2_calendar_family() -> None:
    """V2 config with calendar family produces calendar columns."""
    from datetime import date, timedelta
    start = date(2024, 1, 1)
    n = 60
    prices = [40_000.0 + i * 10 for i in range(n)]
    df = pl.DataFrame({
        "date": pl.Series([start + timedelta(days=i) for i in range(n)], dtype=pl.Date),
        "open": pl.Series([p - 50.0 for p in prices], dtype=pl.Float64),
        "high": pl.Series([p + 200.0 for p in prices], dtype=pl.Float64),
        "low": pl.Series([p - 200.0 for p in prices], dtype=pl.Float64),
        "close": pl.Series(prices, dtype=pl.Float64),
        "volume": pl.Series([1_000.0] * n, dtype=pl.Float64),
    })
    config = FeaturePipelineConfig(schema_version="v2", families=["calendar"])
    builder = FeatureStoreBuilder(config=config)
    result = builder.build_from_df(df)
    assert "day_of_week_sin" in result.columns
    assert "days_to_next_fomc" in result.columns


def test_builder_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """save() writes a parquet file at the expected path."""
    from src.config import paths as paths_module

    monkeypatch.setattr(paths_module.PATHS, "DATA_PROCESSED", tmp_path)

    df = make_ohlcv(n_bars=50)
    with patch("src.features.pipeline.load_ohlcv", return_value=df):
        builder = FeatureStoreBuilder()
        result = builder.build(Symbol.BTC_USDT, Timeframe.H1)

    # Patch PATHS inside pipeline module too
    import src.features.pipeline as pipeline_module
    monkeypatch.setattr(pipeline_module, "PATHS", paths_module.PATHS)

    out_path = builder.save(result, Symbol.BTC_USDT)
    assert out_path.exists()
    reloaded = pl.read_parquet(out_path)
    assert len(reloaded) == len(result)
