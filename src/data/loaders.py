"""Unified OHLCV loaders with disk-level caching via joblib."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import polars as pl
from loguru import logger

from src.config.constants import Symbol, Timeframe
from src.config.paths import PATHS
from src.data.exceptions import DataNotFoundError

_memory = joblib.Memory(location=str(PATHS.DATA_CACHE), verbose=0)


def _ohlcv_path(symbol: Symbol, timeframe: Timeframe) -> Path:
    safe_symbol = symbol.value.replace("/", "_")
    return PATHS.DATA_PROCESSED / "ohlcv" / safe_symbol / f"{timeframe.value}.parquet"


@_memory.cache
def _load_ohlcv_cached(path: str, start_ts: str | None, end_ts: str | None) -> pl.DataFrame:
    df = pl.read_parquet(path)
    if start_ts is not None:
        start_dt = datetime.fromisoformat(start_ts)
        df = df.filter(pl.col("ts") >= start_dt)
    if end_ts is not None:
        end_dt = datetime.fromisoformat(end_ts)
        df = df.filter(pl.col("ts") <= end_dt)
    return df


def load_ohlcv(
    symbol: Symbol,
    timeframe: Timeframe,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pl.DataFrame:
    """Load processed OHLCV data for one symbol.

    Args:
        symbol: Trading pair to load.
        timeframe: Bar timeframe.
        start: Optional lower bound (inclusive) on the ``ts`` column.
        end: Optional upper bound (inclusive) on the ``ts`` column.

    Returns:
        Polars DataFrame with schema (ts, open, high, low, close, volume).

    Raises:
        DataNotFoundError: If the parquet file does not exist.
    """
    path = _ohlcv_path(symbol, timeframe)
    if not path.exists():
        raise DataNotFoundError(
            f"No processed OHLCV at {path}. Run the ingestion + cleaning pipeline first."
        )
    logger.debug("Loading OHLCV {} {} from {}", symbol, timeframe, path)
    return _load_ohlcv_cached(
        str(path),
        start.isoformat() if start is not None else None,
        end.isoformat() if end is not None else None,
    )


def load_panel(
    symbols: list[Symbol],
    timeframe: Timeframe,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pl.DataFrame:
    """Load OHLCV data for multiple symbols in long (panel) format.

    Args:
        symbols: List of trading pairs to load.
        timeframe: Bar timeframe.
        start: Optional lower bound on ``ts`` (applied per symbol).
        end: Optional upper bound on ``ts`` (applied per symbol).

    Returns:
        Polars DataFrame with columns (ts, symbol, open, high, low, close, volume),
        sorted by (symbol, ts).

    Raises:
        DataNotFoundError: If any symbol's file is missing.
    """
    frames: list[pl.DataFrame] = []
    for sym in symbols:
        df = load_ohlcv(sym, timeframe, start, end)
        df = df.with_columns(pl.lit(sym.value).alias("symbol"))
        frames.append(df)

    panel = pl.concat(frames, how="vertical")
    return panel.select(["ts", "symbol", "open", "high", "low", "close", "volume"]).sort(
        ["symbol", "ts"]
    )
