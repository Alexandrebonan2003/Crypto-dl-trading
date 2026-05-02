"""Unit tests for src/data/loaders.py."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.config.constants import Symbol, Timeframe
from src.data.exceptions import DataNotFoundError
from src.data.loaders import load_ohlcv, load_panel
from tests.fixtures.ohlcv_toy import make_ohlcv

_START = datetime(2021, 1, 1, tzinfo=UTC)
_END = datetime(2021, 1, 10, tzinfo=UTC)


def _write_ohlcv(tmp_path: Path, symbol: Symbol, timeframe: Timeframe, n_bars: int = 20) -> Path:
    """Write a toy OHLCV parquet into the expected processed path."""
    safe = symbol.value.replace("/", "_")
    out_dir = tmp_path / "ohlcv" / safe
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{timeframe.value}.parquet"
    df = make_ohlcv(n_bars=n_bars, start=_START)
    df.write_parquet(path)
    return path


# ---------------------------------------------------------------------------
# load_ohlcv
# ---------------------------------------------------------------------------


def test_load_ohlcv_returns_correct_schema(tmp_path: Path) -> None:
    """Loaded DataFrame must have the expected OHLCV schema."""
    _write_ohlcv(tmp_path, Symbol.BTC_USDT, Timeframe.H1)

    with patch("src.data.loaders.PATHS") as mock_paths, patch(
        "src.data.loaders._memory"
    ) as mock_mem:
        mock_paths.DATA_PROCESSED = tmp_path
        mock_paths.DATA_CACHE = tmp_path / "_cache"
        # Bypass joblib cache in unit tests
        mock_mem.cache.side_effect = lambda fn: fn

        df = load_ohlcv(Symbol.BTC_USDT, Timeframe.H1)

    expected_cols = {"ts", "open", "high", "low", "close", "volume"}
    assert expected_cols.issubset(set(df.columns))
    assert df.dtypes[df.columns.index("ts")] == pl.Datetime("us", "UTC")


def test_load_ohlcv_not_found_raises(tmp_path: Path) -> None:
    """load_ohlcv should raise DataNotFoundError when the parquet is absent."""
    with patch("src.data.loaders.PATHS") as mock_paths:
        mock_paths.DATA_PROCESSED = tmp_path
        with pytest.raises(DataNotFoundError):
            load_ohlcv(Symbol.ETH_USDT, Timeframe.H1)


def test_load_ohlcv_filters_by_start_end(tmp_path: Path) -> None:
    """Time-range filters must narrow the result."""
    _write_ohlcv(tmp_path, Symbol.BTC_USDT, Timeframe.H1, n_bars=48)

    cutoff_start = _START + timedelta(hours=10)
    cutoff_end = _START + timedelta(hours=20)
    path = str(tmp_path / "ohlcv" / "BTC_USDT" / "1h.parquet")

    from src.data.loaders import _load_ohlcv_cached

    df = _load_ohlcv_cached(path, cutoff_start.isoformat(), cutoff_end.isoformat())
    assert df["ts"].min() >= cutoff_start
    assert df["ts"].max() <= cutoff_end


# ---------------------------------------------------------------------------
# load_panel
# ---------------------------------------------------------------------------


def test_load_panel_multi_symbol(tmp_path: Path) -> None:
    """Panel should contain a 'symbol' column with both tickers."""
    _write_ohlcv(tmp_path, Symbol.BTC_USDT, Timeframe.H1)
    _write_ohlcv(tmp_path, Symbol.ETH_USDT, Timeframe.H1)

    with patch("src.data.loaders.PATHS") as mock_paths, patch(
        "src.data.loaders._memory"
    ) as mock_mem:
        mock_paths.DATA_PROCESSED = tmp_path
        mock_paths.DATA_CACHE = tmp_path / "_cache"
        mock_mem.cache.side_effect = lambda fn: fn

        panel = load_panel([Symbol.BTC_USDT, Symbol.ETH_USDT], Timeframe.H1)

    assert "symbol" in panel.columns
    symbols_found = set(panel["symbol"].unique().to_list())
    assert Symbol.BTC_USDT.value in symbols_found
    assert Symbol.ETH_USDT.value in symbols_found


def test_load_panel_sorted_by_symbol_ts(tmp_path: Path) -> None:
    """Panel rows must be sorted by (symbol, ts)."""
    _write_ohlcv(tmp_path, Symbol.BTC_USDT, Timeframe.H1, n_bars=10)
    _write_ohlcv(tmp_path, Symbol.ETH_USDT, Timeframe.H1, n_bars=10)

    with patch("src.data.loaders.PATHS") as mock_paths, patch(
        "src.data.loaders._memory"
    ) as mock_mem:
        mock_paths.DATA_PROCESSED = tmp_path
        mock_paths.DATA_CACHE = tmp_path / "_cache"
        mock_mem.cache.side_effect = lambda fn: fn

        panel = load_panel([Symbol.BTC_USDT, Symbol.ETH_USDT], Timeframe.H1)

    sorted_panel = panel.sort(["symbol", "ts"])
    assert panel.equals(sorted_panel)
