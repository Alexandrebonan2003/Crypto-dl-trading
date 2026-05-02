"""Build feature store V1 for BTC/USDT and ETH/USDT.

Reads raw OHLCV parquets, applies momentum + volatility + volume feature
families, and writes partitioned parquets to data/processed/feature_store/.

Usage:
    uv run python scripts/build_features.py
    uv run python scripts/build_features.py --symbols BTC/USDT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
from loguru import logger

from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.features.pipeline import FeaturePipelineConfig, FeatureStoreBuilder

setup_logging()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build V1 feature store")
    p.add_argument(
        "--symbols",
        default="BTC/USDT,ETH/USDT",
        help="Comma-separated symbols to process (default: BTC/USDT,ETH/USDT)",
    )
    p.add_argument(
        "--exchange",
        default="binance",
        help="Exchange name (used to locate raw parquets, default: binance)",
    )
    p.add_argument(
        "--timeframe",
        default="1h",
        help="Timeframe (default: 1h)",
    )
    p.add_argument(
        "--config",
        default=str(Path(__file__).parents[1] / "configs" / "datasets" / "feature_store_v1.yaml"),
        help="Path to feature pipeline YAML config",
    )
    return p.parse_args()


def _raw_path(exchange: str, symbol: str, timeframe: str) -> Path:
    sym_key = symbol.replace("/", "_")
    return PATHS.DATA_RAW / exchange / sym_key / f"{timeframe}.parquet"


def main() -> None:
    args = parse_args()
    symbols = [s.strip() for s in args.symbols.split(",")]

    config_path = Path(args.config)
    if config_path.exists():
        config = FeaturePipelineConfig.from_yaml(config_path)
        logger.info(f"Loaded config from {config_path} — families: {config.families}")
    else:
        config = FeaturePipelineConfig()
        logger.warning(f"Config not found at {config_path}, using defaults: {config.families}")

    builder = FeatureStoreBuilder(config)
    results: list[dict] = []

    for symbol in symbols:
        raw = _raw_path(args.exchange, symbol, args.timeframe)
        if not raw.exists():
            logger.error(
                "Raw OHLCV not found for {} at {}. Run 'make dataset' first.", symbol, raw
            )
            sys.exit(1)

        df_ohlcv = pl.read_parquet(raw)
        logger.info(
            "{}: {} bars ({} → {})",
            symbol,
            len(df_ohlcv),
            df_ohlcv["ts"].min(),
            df_ohlcv["ts"].max(),
        )

        df_features = builder.build_from_df(df_ohlcv, label=symbol)
        out_path = builder.save(df_features, symbol)

        n_feature_cols = len(df_features.columns) - 6  # subtract original OHLCV cols
        results.append({
            "symbol": symbol,
            "rows": len(df_features),
            "feature_cols": n_feature_cols,
            "path": str(out_path),
        })

    # Summary
    print("\n" + "=" * 60)
    print("Feature store build complete")
    print("=" * 60)
    for r in results:
        print(
            f"  {r['symbol']:12s}  {r['rows']:6d} rows  "
            f"{r['feature_cols']:3d} features  →  {r['path']}"
        )
    print("=" * 60)

    if not results:
        logger.error("No symbols processed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
