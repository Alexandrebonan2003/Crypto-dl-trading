"""CLI script: resample H1 OHLCV parquets to D1 and save to data/processed/ohlcv_d1/."""
from __future__ import annotations

from pathlib import Path

import polars as pl
from loguru import logger

from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.data.resample import resample_h1_to_d1


def main() -> None:
    """Resample all H1 parquets in data/raw/binance/ to D1."""
    setup_logging()

    raw_root = PATHS.DATA_RAW / "binance"
    out_root = PATHS.DATA_PROCESSED / "ohlcv_d1"

    parquets = list(raw_root.rglob("1h.parquet"))
    if not parquets:
        logger.warning("No H1 parquets found in {}", raw_root)
        return

    for p in parquets:
        # data/raw/binance/BTC_USDT/1h.parquet → symbol_key = BTC_USDT
        symbol_key = p.parent.name
        out_dir = out_root / symbol_key
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "1d.parquet"

        logger.info("Resampling {} → {}", p, out_path)
        df_h1 = pl.read_parquet(p)
        df_d1 = resample_h1_to_d1(df_h1)
        df_d1.write_parquet(out_path)
        logger.info("{}: {} D1 bars written", symbol_key, len(df_d1))


if __name__ == "__main__":
    main()
