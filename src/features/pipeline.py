"""Feature store orchestrateur — builds and saves the full feature store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import polars as pl
import yaml
from loguru import logger

from src.config.constants import Symbol, Timeframe
from src.config.paths import PATHS
from src.data.loaders import load_ohlcv
from src.features.audit import LeakageReport, audit_time_monotonicity
from src.features.momentum import compute_momentum_features
from src.features.volatility import compute_volatility_features
from src.features.volume import compute_volume_features


@dataclass
class FeaturePipelineConfig:
    """Configuration for the feature pipeline.

    Args:
        schema_version: Version tag written to parquet metadata.
        families: Ordered list of feature families to compute.
    """

    schema_version: str = "v1"
    families: list[str] = field(default_factory=lambda: ["momentum", "volatility", "volume"])

    @classmethod
    def from_yaml(cls, path: Path) -> FeaturePipelineConfig:
        """Load config from a YAML file.

        Args:
            path: Path to the YAML config file.

        Returns:
            FeaturePipelineConfig populated from the YAML.
        """
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(
            schema_version=str(data.get("schema_version", "v1")),
            families=list(data.get("families", ["momentum", "volatility", "volume"])),
        )


_FAMILY_BUILDERS = {
    "momentum": compute_momentum_features,
    "volatility": compute_volatility_features,
    "volume": compute_volume_features,
}


class FeatureStoreBuilder:
    """Builds and saves the feature store for a given symbol.

    Args:
        config: Feature pipeline configuration.
    """

    def __init__(self, config: FeaturePipelineConfig | None = None) -> None:
        self._config = config or FeaturePipelineConfig()

    def build_from_df(self, df: pl.DataFrame, label: str = "") -> pl.DataFrame:
        """Build feature store from a pre-loaded OHLCV DataFrame.

        Args:
            df: OHLCV DataFrame (ts, open, high, low, close, volume).
            label: Optional label for log messages.

        Returns:
            DataFrame with all feature columns and schema_version appended.
        """
        logger.info(f"Building feature store{' for ' + label if label else ''} ({len(df)} bars)")
        for family in self._config.families:
            builder_fn = _FAMILY_BUILDERS.get(family)
            if builder_fn is None:
                logger.warning(f"Unknown feature family: {family!r}, skipping")
                continue
            logger.debug(f"Computing {family} features")
            df = builder_fn(df)

        df = df.with_columns(
            pl.lit(self._config.schema_version).alias("schema_version"),
        )

        report: LeakageReport = audit_time_monotonicity(df)
        if report.has_violations:
            violations = [c.details for c in report.checks if not c.passed]
            raise ValueError(f"Leakage audit failed after build: {violations}")

        logger.info(f"Feature store built: {len(df)} rows, {len(df.columns)} columns")
        return df

    def build(
        self,
        symbol: Symbol,
        timeframe: Timeframe,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pl.DataFrame:
        """Build feature store by loading OHLCV from the processed data store.

        Args:
            symbol: Trading pair symbol.
            timeframe: OHLCV timeframe.
            start: Optional start datetime filter.
            end: Optional end datetime filter.

        Returns:
            DataFrame with OHLCV plus all feature columns and schema_version.
        """
        logger.info(f"Building feature store for {symbol} {timeframe}")
        df = load_ohlcv(symbol, timeframe, start=start, end=end)
        return self.build_from_df(df, label=f"{symbol} {timeframe}")

    def save(self, df: pl.DataFrame, symbol: Symbol | str) -> Path:
        """Save feature store parquet partitioned by symbol.

        Args:
            df: Feature store DataFrame to save.
            symbol: Symbol key for partitioning.

        Returns:
            Path to the saved parquet file.
        """
        sym_key = str(symbol).replace("/", "_")
        out_dir = PATHS.DATA_PROCESSED / "feature_store" / f"symbol={sym_key}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "features.parquet"
        df.write_parquet(out_path)
        logger.info(f"Feature store saved to {out_path}")
        return out_path

    def manifest(self) -> list[str]:
        """Return list of feature families enabled in this config.

        Returns:
            List of family names.
        """
        return list(self._config.families)
