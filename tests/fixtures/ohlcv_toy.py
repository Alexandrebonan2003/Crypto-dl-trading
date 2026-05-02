"""Synthetic OHLCV fixtures for unit tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl


def make_ohlcv(
    n_bars: int = 10,
    start: datetime | None = None,
    freq_hours: int = 1,
    base_price: float = 30_000.0,
    symbol: str = "BTC/USDT",
) -> pl.DataFrame:
    """Build a minimal valid OHLCV DataFrame.

    Args:
        n_bars: Number of bars to generate.
        start: Start timestamp (UTC). Defaults to 2021-01-01 00:00:00 UTC.
        freq_hours: Bar frequency in hours.
        base_price: Starting close price.
        symbol: Unused (for documentation only).

    Returns:
        Polars DataFrame with schema (ts, open, high, low, close, volume).
    """
    if start is None:
        start = datetime(2021, 1, 1, 0, 0, 0, tzinfo=UTC)

    timestamps = [start + timedelta(hours=i * freq_hours) for i in range(n_bars)]
    prices = [base_price + i * 10.0 for i in range(n_bars)]

    return pl.DataFrame(
        {
            "ts": pl.Series(timestamps).dt.replace_time_zone("UTC"),
            "open": pl.Series([p - 5.0 for p in prices], dtype=pl.Float64),
            "high": pl.Series([p + 10.0 for p in prices], dtype=pl.Float64),
            "low": pl.Series([p - 10.0 for p in prices], dtype=pl.Float64),
            "close": pl.Series(prices, dtype=pl.Float64),
            "volume": pl.Series([100.0 + i for i in range(n_bars)], dtype=pl.Float64),
        }
    )


def make_ccxt_rows(
    n_bars: int = 10,
    start: datetime | None = None,
    freq_hours: int = 1,
    base_price: float = 30_000.0,
) -> list[list]:
    """Build raw ccxt-format rows: [ts_ms, open, high, low, close, volume].

    Args:
        n_bars: Number of bars.
        start: Start timestamp (UTC). Defaults to 2021-01-01 00:00:00 UTC.
        freq_hours: Bar frequency in hours.
        base_price: Starting price.

    Returns:
        List of [ts_ms, open, high, low, close, volume] rows.
    """
    if start is None:
        start = datetime(2021, 1, 1, 0, 0, 0, tzinfo=UTC)

    rows = []
    for i in range(n_bars):
        ts = start + timedelta(hours=i * freq_hours)
        ts_ms = int(ts.timestamp() * 1000)
        p = base_price + i * 10.0
        rows.append([ts_ms, p - 5.0, p + 10.0, p - 10.0, p, 100.0 + i])
    return rows
