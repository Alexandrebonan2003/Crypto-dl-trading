"""CLI script to fetch DXY, TNX, VIX macro data via yfinance."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from loguru import logger

from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.data.ingestion.macro import MACRO_TICKERS, MacroFetcher

_DEFAULT_SINCE = "2021-01-01"


def _save(df: pl.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.parquet"
    df.write_parquet(out_path)
    logger.info("Saved {} rows to {}", len(df), out_path)


def main() -> None:
    """Fetch macro series and save to data/raw/macro/."""
    setup_logging()

    parser = argparse.ArgumentParser(description="Fetch macro data (DXY, TNX, VIX) via yfinance")
    parser.add_argument("--since", default=_DEFAULT_SINCE, help="Start date YYYY-MM-DD")
    args = parser.parse_args()

    since = datetime.fromisoformat(args.since).replace(tzinfo=UTC)
    until = datetime.now(UTC)

    out_root = PATHS.DATA_RAW / "macro"

    fetcher = MacroFetcher()
    results = fetcher.fetch_all(since, until)

    for name, df in results.items():
        if not df.is_empty():
            _save(df, out_root, name.lower())
            logger.info(
                "{}: {} rows, {:.1f}% non-null",
                name,
                len(df),
                100 * df["close"].drop_nulls().len() / len(df),
            )
        else:
            logger.warning("{}: no data fetched", name)

    logger.info("fetch_macro complete. Tickers: {}", list(MACRO_TICKERS.keys()))


if __name__ == "__main__":
    main()
