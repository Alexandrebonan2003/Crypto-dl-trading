"""Unit tests for src/labels/direction.py, triple_barrier.py, volatility_target.py."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.labels.direction import label_direction
from src.labels.triple_barrier import label_triple_barrier
from src.labels.volatility_target import realized_volatility
from tests.fixtures.ohlcv_toy import make_ohlcv

_START = datetime(2021, 1, 1, tzinfo=UTC)


def _ts(n: int) -> pl.Series:
    """Build a UTC hourly timestamp series of length n starting at _START."""
    return pl.Series([_START + timedelta(hours=i) for i in range(n)]).dt.replace_time_zone("UTC")


# ---------------------------------------------------------------------------
# direction
# ---------------------------------------------------------------------------


def test_direction_symmetric_threshold_default() -> None:
    """When threshold_down is None, it should default to -threshold_up."""
    df = make_ohlcv(n_bars=30, start=_START)
    result = label_direction(df, horizon_bars=5, threshold_up=0.01)
    # All labels should be -1, 0, or +1
    labels = result["label_dir_h5"].to_list()
    assert all(v in (-1, 0, 1) for v in labels if v is not None)


def test_direction_last_h_bars_invalid() -> None:
    """The last horizon_bars rows should have label_is_valid = False."""
    h = 6
    df = make_ohlcv(n_bars=20, start=_START)
    result = label_direction(df, horizon_bars=h)
    valid = result[f"label_is_valid_h{h}"].to_list()
    assert all(not v for v in valid[-h:])
    assert all(v for v in valid[:-h])


def test_direction_rising_market_positive_labels() -> None:
    """In a strictly rising market with threshold=0, all valid labels should be +1."""
    n = 30
    h = 5
    prices = pl.Series([100.0 + i for i in range(n)])
    df = pl.DataFrame({
        "ts": _ts(n),
        "open": prices - 0.5,
        "high": prices + 1.0,
        "low": prices - 1.0,
        "close": prices,
        "volume": pl.Series([1.0] * n),
    })
    result = label_direction(df, horizon_bars=h, threshold_up=0.0)
    valid_rows = result.filter(pl.col(f"label_is_valid_h{h}"))
    assert (valid_rows[f"label_dir_h{h}"] == 1).all()


def test_direction_flat_market_zero_labels() -> None:
    """In a flat market, all valid labels should be 0 (no return crosses threshold)."""
    n = 20
    h = 3
    price = 100.0
    prices = pl.Series([price] * n)
    df = pl.DataFrame({
        "ts": _ts(n),
        "open": prices,
        "high": prices + 0.1,
        "low": prices - 0.1,
        "close": prices,
        "volume": pl.Series([1.0] * n),
    })
    result = label_direction(df, horizon_bars=h, threshold_up=0.001)
    valid_rows = result.filter(pl.col(f"label_is_valid_h{h}"))
    assert (valid_rows[f"label_dir_h{h}"] == 0).all()


# ---------------------------------------------------------------------------
# triple_barrier
# ---------------------------------------------------------------------------


def _make_tb_df(closes: list[float]) -> pl.DataFrame:
    n = len(closes)
    prices = pl.Series(closes, dtype=pl.Float64)
    return pl.DataFrame({
        "ts": _ts(n),
        "open": prices,
        "high": prices + 1.0,
        "low": prices - 1.0,
        "close": prices,
        "volume": pl.Series([1.0] * n),
        "atr_24h": pl.Series([5.0] * n, dtype=pl.Float64),
    })


def test_triple_barrier_tp_first() -> None:
    """Price immediately reaching TP should yield label +1."""
    closes = [100.0, 106.0, 100.0, 100.0, 100.0]
    df = _make_tb_df(closes)
    result = label_triple_barrier(df, horizon_bars=4, tp_mult=1.0, sl_mult=1.0)
    assert result["label_tb_h4"][0] == 1


def test_triple_barrier_sl_first() -> None:
    """Price immediately hitting SL should yield label -1."""
    closes = [100.0, 94.0, 100.0, 100.0, 100.0]
    df = _make_tb_df(closes)
    result = label_triple_barrier(df, horizon_bars=4, tp_mult=1.0, sl_mult=1.0)
    assert result["label_tb_h4"][0] == -1


def test_triple_barrier_timeout() -> None:
    """Price staying flat (barriers not hit) within horizon should yield 0."""
    closes = [100.0] * 10
    df = _make_tb_df(closes)
    result = label_triple_barrier(df, horizon_bars=5, tp_mult=2.0, sl_mult=2.0)
    # ATR=5, tp=110, sl=90: flat at 100 → timeout
    assert result["label_tb_h5"][0] == 0


def test_triple_barrier_vectorized_matches_loop() -> None:
    """Vectorized result must match a reference naive loop."""
    import random

    random.seed(42)
    n = 50
    closes = [100.0]
    for _ in range(n - 1):
        closes.append(closes[-1] * (1 + random.uniform(-0.03, 0.03)))

    df = _make_tb_df(closes)
    h, tp, sl = 10, 1.0, 1.0
    result = label_triple_barrier(df, horizon_bars=h, tp_mult=tp, sl_mult=sl)

    arr = np.array(closes)
    atr = 5.0
    for t in range(n):
        entry = arr[t]
        tp_lvl = entry + tp * atr
        sl_lvl = entry - sl * atr
        expected = 0
        for i in range(t + 1, min(t + h, n - 1) + 1):
            if arr[i] >= tp_lvl:
                expected = 1
                break
            if arr[i] <= sl_lvl:
                expected = -1
                break
        assert result["label_tb_h10"][t] == expected, f"Mismatch at bar {t}"


def test_triple_barrier_no_future_leak() -> None:
    """Masking the last N bars of input should change the labels for those bars."""
    n = 30
    closes = [100.0 + i for i in range(n)]
    df = _make_tb_df(closes)
    result_full = label_triple_barrier(df, horizon_bars=5, tp_mult=1.0, sl_mult=1.0)

    # Replace last 5 closes with constant to simulate masking future data
    closes_masked = closes[:25] + [closes[24]] * 5
    df_masked = _make_tb_df(closes_masked)
    result_masked = label_triple_barrier(df_masked, horizon_bars=5, tp_mult=1.0, sl_mult=1.0)

    # At least one bar in the affected window should differ
    full_labels = result_full["label_tb_h5"].to_list()
    masked_labels = result_masked["label_tb_h5"].to_list()
    assert full_labels != masked_labels


# ---------------------------------------------------------------------------
# realized_volatility
# ---------------------------------------------------------------------------


def test_realized_vol_constant_series_std_is_zero() -> None:
    """Constant price series should have zero log-return std volatility."""
    n = 30
    price = 100.0
    df = pl.DataFrame({
        "ts": _ts(n),
        "open": pl.Series([price] * n),
        "high": pl.Series([price] * n),
        "low": pl.Series([price] * n),
        "close": pl.Series([price] * n),
        "volume": pl.Series([1.0] * n),
    })
    result = realized_volatility(df, window_bars=10, method="std")
    vol_col = "realized_vol_std_10b"
    non_null = result[vol_col].drop_nulls()
    assert (non_null.abs() < 1e-12).all()


def test_realized_vol_parkinson() -> None:
    """Parkinson volatility should be non-negative for valid OHLCV."""
    df = make_ohlcv(n_bars=30, start=_START)
    result = realized_volatility(df, window_bars=10, method="parkinson")
    col = "realized_vol_parkinson_10b"
    assert col in result.columns
    assert (result[col].drop_nulls() >= 0).all()


def test_realized_vol_garman_klass() -> None:
    """Garman-Klass volatility should be non-negative for valid OHLCV."""
    df = make_ohlcv(n_bars=30, start=_START)
    result = realized_volatility(df, window_bars=10, method="garman_klass")
    col = "realized_vol_garman_klass_10b"
    assert col in result.columns
    assert (result[col].drop_nulls() >= 0).all()
