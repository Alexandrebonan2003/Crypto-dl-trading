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
