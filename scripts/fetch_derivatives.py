"""CLI script to fetch OI and LSR from Binance fapi for V2 assets."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from loguru import logger

from src.config.constants import Symbol
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.data.ingestion.derivatives import BinanceDerivativesFetcher

_DEFAULT_SINCE = "2021-01-01"
_SYMBOLS = [
    Symbol.BTC_USDT,
    Symbol.ETH_USDT,
    Symbol.SOL_USDT,
    Symbol.BNB_USDT,
    Symbol.AVAX_USDT,
]


def _save(df: pl.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.parquet"
    df.write_parquet(out_path)
    logger.info("Saved {} rows to {}", len(df), out_path)


def main() -> None:
    """Fetch OI + LSR for V2 symbols and save to data/raw/derivatives/."""
    setup_logging()

    parser = argparse.ArgumentParser(description="Fetch Binance derivatives data (OI + LSR)")
    parser.add_argument("--since", default=_DEFAULT_SINCE, help="Start date YYYY-MM-DD")
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols (default: all 5)")
    args = parser.parse_args()

    since = datetime.fromisoformat(args.since).replace(tzinfo=UTC)
    until = datetime.now(UTC)

    symbols: list[str]
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]
    else:
        symbols = [str(s.value) for s in _SYMBOLS]

    out_root = PATHS.DATA_RAW / "derivatives"

    with BinanceDerivativesFetcher() as fetcher:
        for symbol in symbols:
            key = symbol.replace("/", "_").replace(":", "_")
            logger.info("Fetching OI for {}", symbol)
            try:
                df_oi = fetcher.fetch_open_interest(symbol, since, until, period="1d")
                if not df_oi.is_empty():
                    _save(df_oi, out_root / key, "oi_1d")
            except Exception as exc:
                logger.warning("OI fetch failed for {}: {}", symbol, exc)

            logger.info("Fetching LSR for {}", symbol)
            try:
                df_lsr = fetcher.fetch_long_short_ratio(symbol, since, until, period="1d")
                if not df_lsr.is_empty():
                    _save(df_lsr, out_root / key, "lsr_1d")
            except Exception as exc:
                logger.warning("LSR fetch failed for {}: {}", symbol, exc)

    logger.info("fetch_derivatives complete. Output: {}", out_root)


if __name__ == "__main__":
    main()
