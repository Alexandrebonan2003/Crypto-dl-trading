"""Fetch and save BTC/USDT and ETH/USDT funding rate history from Binance USDT-margined futures.

Usage:
    uv run python scripts/fetch_funding.py
    make fetch-funding
"""

from __future__ import annotations

from datetime import UTC, datetime

from loguru import logger

from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.data.ingestion.funding import BinanceFundingFetcher

setup_logging()

SYMBOLS = ["BTC/USDT", "ETH/USDT"]
SINCE = datetime(2021, 1, 1, tzinfo=UTC)
UNTIL = datetime.now(UTC)


def main() -> None:
    fetcher = BinanceFundingFetcher()
    out_dir = PATHS.DATA_PROCESSED / "funding"
    out_dir.mkdir(parents=True, exist_ok=True)

    for symbol in SYMBOLS:
        sym_key = symbol.replace("/", "_")
        out_path = out_dir / f"{sym_key}_funding.parquet"
        logger.info("Fetching funding rates for {} …", symbol)
        df = fetcher.fetch(symbol, since=SINCE, until=UNTIL)
        df.write_parquet(out_path)
        logger.info("Saved {} rows → {}", len(df), out_path)


if __name__ == "__main__":
    main()
