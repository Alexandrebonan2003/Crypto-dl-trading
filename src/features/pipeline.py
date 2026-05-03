"""Feature store orchestrateur — builds and saves the full feature store.

Supports both V1 families (momentum, volatility, volume) and V2 families
(regime, calendar, derivatives, cross_asset).  Extra-data families are optional:
if the required data source is not provided the family is silently skipped.
"""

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

# V2 families imported lazily to avoid hard dependency when running V1-only
_V2_IMPORTS_OK = False


def _try_import_v2() -> bool:
    global _V2_IMPORTS_OK  # noqa: PLW0603
    if _V2_IMPORTS_OK:
        return True
    try:
        from src.features.calendar import compute_calendar_features  # noqa: F401
        from src.features.cross_asset import compute_cross_asset_features  # noqa: F401
        from src.features.derivatives import compute_derivatives_features  # noqa: F401
        from src.features.regime import compute_regime_features  # noqa: F401
        _V2_IMPORTS_OK = True
    except ImportError:
        pass
    return _V2_IMPORTS_OK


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


_FAMILY_BUILDERS_V1 = {
    "momentum": compute_momentum_features,
    "volatility": compute_volatility_features,
    "volume": compute_volume_features,
}


class FeatureStoreBuilder:
    """Builds and saves the feature store for a given symbol.

    For V2 families (regime, calendar, derivatives, cross_asset) provide the
    optional data sources at construction time.

    Args:
        config: Feature pipeline configuration.
        df_derivatives: Mapping ``{metric: DataFrame}`` with funding/OI/LSR data.
        df_macro: Mapping ``{name: DataFrame}`` with DXY / VIX / TNX macro data.
        df_all_assets: Mapping ``{symbol: DataFrame}`` for cross-asset features.
        calendar: Pre-loaded CalendarEvents (loaded from default YAML if None).
    """

    def __init__(
        self,
        config: FeaturePipelineConfig | None = None,
        df_derivatives: dict[str, pl.DataFrame] | None = None,
        df_macro: dict[str, pl.DataFrame] | None = None,
        df_all_assets: dict[str, pl.DataFrame] | None = None,
        calendar: object | None = None,
    ) -> None:
        self._config = config or FeaturePipelineConfig()
        self._df_derivatives = df_derivatives or {}
        self._df_macro = df_macro or {}
        self._df_all_assets = df_all_assets or {}
        self._calendar = calendar  # CalendarEvents | None

    def build_from_df(self, df: pl.DataFrame, label: str = "") -> pl.DataFrame:
        """Build feature store from a pre-loaded OHLCV DataFrame.

        Args:
            df: OHLCV DataFrame (date, open, high, low, close, volume).
            label: Optional label for log messages.

        Returns:
            DataFrame with all feature columns and schema_version appended.
        """
        logger.info(f"Building feature store{' for ' + label if label else ''} ({len(df)} bars)")
        families = self._config.families

        # V1 feature builders require a 'ts' column; inject one from 'date' for D1 data
        _injected_ts = False
        if "ts" not in df.columns and "date" in df.columns:
            df = df.with_columns(
                pl.col("date").cast(pl.Datetime("us", "UTC")).alias("ts")
            )
            _injected_ts = True

        # Simple single-df families
        for family in families:
            if family in _FAMILY_BUILDERS_V1:
                logger.debug(f"Computing {family} features")
                df = _FAMILY_BUILDERS_V1[family](df)
            elif family == "regime":
                df = self._apply_regime(df)
            elif family == "calendar":
                df = self._apply_calendar(df)
            elif family == "derivatives":
                df = self._apply_derivatives(df)
            elif family == "cross_asset":
                df = self._apply_cross_asset(df, label)
            else:
                logger.warning(f"Unknown feature family: {family!r}, skipping")

        df = df.with_columns(
            pl.lit(self._config.schema_version).alias("schema_version"),
        )

        ts_col = "ts" if "ts" in df.columns else "date"
        report: LeakageReport = audit_time_monotonicity(df, ts_col=ts_col)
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

    # ------------------------------------------------------------------
    # Private helpers for V2 families
    # ------------------------------------------------------------------

    def _apply_regime(self, df: pl.DataFrame) -> pl.DataFrame:
        if not _try_import_v2():
            logger.warning("V2 features not available; skipping regime")
            return df
        from src.features.regime import compute_regime_features
        logger.debug("Computing regime features")
        return compute_regime_features(df)

    def _apply_calendar(self, df: pl.DataFrame) -> pl.DataFrame:
        if not _try_import_v2():
            logger.warning("V2 features not available; skipping calendar")
            return df
        from src.data.ingestion.calendar import CalendarEvents, load_calendar_events
        from src.features.calendar import compute_calendar_features
        logger.debug("Computing calendar features")
        cal: CalendarEvents = (
            self._calendar if isinstance(self._calendar, CalendarEvents)  # type: ignore[arg-type]
            else load_calendar_events()
        )
        return compute_calendar_features(df, cal)

    def _apply_derivatives(self, df: pl.DataFrame) -> pl.DataFrame:
        if not _try_import_v2():
            logger.warning("V2 features not available; skipping derivatives")
            return df
        if not self._df_derivatives:
            logger.info("No derivatives data provided; skipping derivatives family")
            return df
        from src.features.derivatives import compute_derivatives_features
        logger.debug("Computing derivatives features")
        return compute_derivatives_features(
            df,
            df_funding=self._df_derivatives.get("funding"),
            df_oi=self._df_derivatives.get("oi"),
            df_lsr=self._df_derivatives.get("lsr"),
        )

    def _apply_cross_asset(self, df: pl.DataFrame, label: str) -> pl.DataFrame:
        if not _try_import_v2():
            logger.warning("V2 features not available; skipping cross_asset")
            return df
        if not self._df_all_assets:
            logger.info("No multi-asset data provided; skipping cross_asset family")
            return df
        from src.features.cross_asset import compute_cross_asset_features
        logger.debug("Computing cross-asset features")
        results = compute_cross_asset_features(
            self._df_all_assets,
            df_macro=self._df_macro if self._df_macro else None,
        )
        # Find which symbol this df corresponds to
        sym = _infer_symbol(label, self._df_all_assets)
        if sym and sym in results:
            # Merge cross-asset columns onto df (keep original columns, add new ones)
            cross_cols = [
                c for c in results[sym].columns
                if c not in df.columns
            ]
            if cross_cols:
                df = pl.concat([df, results[sym].select(cross_cols)], how="horizontal")
        return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _infer_symbol(label: str, assets: dict[str, pl.DataFrame]) -> str | None:
    """Try to infer which asset key from the label string."""
    for sym in assets:
        if sym.lower().replace("/", "_") in label.lower().replace("/", "_"):
            return sym
        base = sym.split("/")[0].lower()
        if base in label.lower():
            return sym
    return None
