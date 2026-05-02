"""Unit tests for src/data/ingestion/ccxt_ohlcv.py."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.config.constants import Exchange, Timeframe
from src.data.exceptions import DataIntegrityError
from src.data.ingestion.ccxt_ohlcv import (
    CCXTOHLCVFetcher,
    OHLCVFetchRequest,
    _assert_invariants,
    save_parquet,
)
from tests.fixtures.ohlcv_toy import make_ccxt_rows, make_ohlcv

_SINCE = datetime(2021, 1, 1, tzinfo=UTC)
_UNTIL = datetime(2021, 2, 1, tzinfo=UTC)


def _make_request(n_bars: int = 10) -> OHLCVFetchRequest:
    return OHLCVFetchRequest(
        exchange=Exchange.BINANCE,
        symbol="BTC/USDT",
        timeframe=Timeframe.H1,
        since=_SINCE,
        until=_UNTIL,
    )


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------


def test_pagination_calls_multiple_pages() -> None:
    """Fetcher should concatenate bars from multiple pages until page < 1000."""
    from datetime import timedelta

    page1 = make_ccxt_rows(n_bars=1000)
    # page2 must start strictly after page1's last bar (2021-01-01 + 999h)
    page2_start = datetime(2021, 1, 1, tzinfo=UTC) + timedelta(hours=1000)
    page2 = make_ccxt_rows(n_bars=500, start=page2_start)

    fetcher = CCXTOHLCVFetcher(exchange=Exchange.BINANCE)
    with patch.object(fetcher, "_fetch_page", side_effect=[page1, page2]) as mock_fp:
        req = OHLCVFetchRequest(
            exchange=Exchange.BINANCE,
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            since=_SINCE,
        )
        df = fetcher.fetch(req)

    assert mock_fp.call_count == 2
    assert len(df) == 1500


def test_pagination_stops_on_empty_page() -> None:
    """Fetcher should stop pagination when exchange returns empty list."""
    page1 = make_ccxt_rows(n_bars=10)

    fetcher = CCXTOHLCVFetcher(exchange=Exchange.BINANCE)
    with patch.object(fetcher, "_fetch_page", side_effect=[page1, []]):
        req = OHLCVFetchRequest(
            exchange=Exchange.BINANCE,
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            since=_SINCE,
        )
        df = fetcher.fetch(req)

    assert len(df) == 10


# ---------------------------------------------------------------------------
# Retry on rate limit
# ---------------------------------------------------------------------------


def test_retry_on_rate_limit_exception() -> None:
    """Fetcher should retry when ccxt.RateLimitExceeded is raised, then succeed."""
    import ccxt

    rows = make_ccxt_rows(n_bars=5)
    fetcher = CCXTOHLCVFetcher(exchange=Exchange.BINANCE)

    call_count = 0

    def side_effect(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ccxt.RateLimitExceeded("rate limited")
        return rows

    with patch.object(fetcher, "_exchange_obj") as mock_ex:
        mock_ex.fetch_ohlcv.side_effect = side_effect
        req = OHLCVFetchRequest(
            exchange=Exchange.BINANCE,
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            since=_SINCE,
        )
        # Patch tenacity to retry immediately (no sleep)
        with patch("tenacity.nap.time.sleep"):
            df = fetcher.fetch(req)

    assert len(df) == 5
    assert call_count == 2


# ---------------------------------------------------------------------------
# Invariants — passing
# ---------------------------------------------------------------------------


def test_invariants_pass_clean_data() -> None:
    """Clean data should pass all invariant checks without raising."""
    df = make_ohlcv(n_bars=20)
    _assert_invariants(df, "BTC/USDT")  # must not raise


# ---------------------------------------------------------------------------
# Invariants — failures
# ---------------------------------------------------------------------------


def test_invariants_fail_duplicate_ts() -> None:
    """Duplicate timestamps should raise DataIntegrityError."""
    df = make_ohlcv(n_bars=5)
    # Duplicate the first row's timestamp
    duped = df.with_columns(
        pl.when(pl.col("ts") == df["ts"][1])
        .then(df["ts"][0])
        .otherwise(pl.col("ts"))
        .alias("ts")
    )
    with pytest.raises(DataIntegrityError, match="Duplicate"):
        _assert_invariants(duped, "BTC/USDT")


def test_invariants_fail_high_lt_low() -> None:
    """high < low should raise DataIntegrityError."""
    df = make_ohlcv(n_bars=5)
    bad = df.with_columns([
        pl.when(pl.arange(0, pl.len()) == 2)
        .then(pl.col("low") - 100.0)
        .otherwise(pl.col("high"))
        .alias("high")
    ])
    with pytest.raises(DataIntegrityError, match="high < low"):
        _assert_invariants(bad, "BTC/USDT")


# ---------------------------------------------------------------------------
# Parquet metadata
# ---------------------------------------------------------------------------


def test_parquet_metadata_contains_fields(tmp_path: Path) -> None:
    """Saved parquet should include fetched_at and source_version columns."""
    df = make_ohlcv(n_bars=5)
    req = _make_request()

    with patch("src.data.ingestion.ccxt_ohlcv.PATHS") as mock_paths:
        mock_paths.DATA_RAW = tmp_path
        path = save_parquet(df, req)

    loaded = pl.read_parquet(path)
    assert "fetched_at" in loaded.columns
    assert "source_version" in loaded.columns
    assert loaded["source_version"][0] == "ccxt"


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_fetch_is_idempotent() -> None:
    """Calling fetch twice with the same rows should produce identical DataFrames."""
    rows = make_ccxt_rows(n_bars=20)

    fetcher = CCXTOHLCVFetcher(exchange=Exchange.BINANCE)
    req = OHLCVFetchRequest(
        exchange=Exchange.BINANCE,
        symbol="BTC/USDT",
        timeframe=Timeframe.H1,
        since=_SINCE,
    )

    with patch.object(fetcher, "_fetch_page", return_value=rows):
        df1 = fetcher.fetch(req)

    with patch.object(fetcher, "_fetch_page", return_value=rows):
        df2 = fetcher.fetch(req)

    assert df1.equals(df2)
