"""CLI script: fetch OHLCV data from an exchange and save as parquet.

Usage:
    uv run python scripts/fetch_ohlcv.py --symbol BTC/USDT --timeframe 1h --since 30d
    uv run python scripts/fetch_ohlcv.py --symbol ETH/USDT --since 2021-01-01
"""

import argparse
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import ccxt
import polars as pl
import tenacity
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.logging import setup_logging
from src.config.paths import PATHS


def _parse_since(since: str) -> datetime:
    """Parse --since argument: ISO date or Nd shorthand (e.g. 30d)."""
    if since.endswith("d"):
        days = int(since[:-1])
        return datetime.now(tz=UTC) - timedelta(days=days)
    return datetime.fromisoformat(since).replace(tzinfo=UTC)


@tenacity.retry(
    wait=tenacity.wait_exponential(multiplier=1, min=2, max=30),
    stop=tenacity.stop_after_attempt(5),
    retry=tenacity.retry_if_exception_type(Exception),
    before_sleep=lambda rs: logger.warning(
        "Rate-limited, retrying…", rs.next_action.sleep if rs.next_action else 0
    ),
)
def _fetch_page(
    exchange: ccxt.Exchange, symbol: str, timeframe: str, since_ms: int, limit: int = 1000
) -> list:
    return exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)


def fetch_ohlcv(
    symbol: str, timeframe: str, since: datetime, exchange_id: str = "binance"
) -> pl.DataFrame:
    """Fetch OHLCV bars with pagination.

    Args:
        symbol: Trading pair (e.g. "BTC/USDT").
        timeframe: OHLCV timeframe (e.g. "1h").
        since: Start datetime (UTC).
        exchange_id: ccxt exchange identifier.

    Returns:
        Polars DataFrame with schema (ts, open, high, low, close, volume).
    """
    exchange: ccxt.Exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    since_ms = int(since.timestamp() * 1000)
    rows: list = []

    logger.info("Fetching {} {} from {} on {}", symbol, timeframe, since.date(), exchange_id)
    while True:
        page = _fetch_page(exchange, symbol, timeframe, since_ms)
        if not page:
            break
        rows.extend(page)
        if len(page) < 1000:
            break
        since_ms = page[-1][0] + 1

    if not rows:
        logger.warning("No data returned for {}", symbol)
        return pl.DataFrame(schema=[
            ("ts", pl.Datetime("us", "UTC")),
            ("open", pl.Float64), ("high", pl.Float64),
            ("low", pl.Float64), ("close", pl.Float64), ("volume", pl.Float64),
        ])

    _cols = ["ts_ms", "open", "high", "low", "close", "volume"]
    df = pl.DataFrame(rows, schema=_cols, orient="row")
    df = df.with_columns(
        pl.from_epoch(pl.col("ts_ms"), time_unit="ms").dt.replace_time_zone("UTC").alias("ts")
    ).drop("ts_ms").select(["ts", "open", "high", "low", "close", "volume"]).cast({
        "open": pl.Float64, "high": pl.Float64, "low": pl.Float64,
        "close": pl.Float64, "volume": pl.Float64,
    })
    logger.info("Fetched {} bars for {}", len(df), symbol)
    return df


def save_parquet(df: pl.DataFrame, symbol: str, timeframe: str, exchange_id: str) -> Path:
    """Save DataFrame as parquet under DATA_RAW.

    Args:
        df: OHLCV DataFrame.
        symbol: Trading pair string (slashes replaced with underscores in filename).
        timeframe: Timeframe string.
        exchange_id: Exchange name.

    Returns:
        Path to the written parquet file.
    """
    safe_symbol = symbol.replace("/", "_")
    out_dir = PATHS.DATA_RAW / exchange_id / safe_symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{timeframe}.parquet"
    df.write_parquet(out_path)
    logger.info("Saved {} rows → {}", len(df), out_path)
    return out_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Fetch OHLCV data from a ccxt exchange.")
    parser.add_argument(
        "--symbol", "--symbols", default="BTC/USDT",
        help="Comma-separated list of symbols, e.g. 'BTC/USDT,ETH/USDT'",
    )
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--since", default="30d", help="ISO date or Nd (e.g. 30d)")
    parser.add_argument("--exchange", default="binance")
    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbol.split(",")]
    since_dt = _parse_since(args.since)

    for sym in symbols:
        df = fetch_ohlcv(sym, args.timeframe, since_dt, args.exchange)
        if len(df) > 0:
            save_parquet(df, sym, args.timeframe, args.exchange)


if __name__ == "__main__":
    main()
