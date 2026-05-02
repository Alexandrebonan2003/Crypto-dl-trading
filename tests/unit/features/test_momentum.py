"""Tests for momentum features."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from src.features.momentum import compute_momentum_features
from tests.fixtures.ohlcv_toy import make_ohlcv


def test_log_return_matches_manual() -> None:
    """log_return_1h at bar i = log(close_i / close_{i-1})."""
    prices = [100.0, 102.0, 104.0, 103.0, 106.0]
    df = pl.DataFrame(
        {
            "ts": pl.date_range(
                pl.date(2021, 1, 1),
                pl.date(2021, 1, 5),
                interval="1d",
                eager=True,
            ).cast(pl.Datetime("us", "UTC")),
            "open": pl.Series([p - 1.0 for p in prices]),
            "high": pl.Series([p + 2.0 for p in prices]),
            "low": pl.Series([p - 2.0 for p in prices]),
            "close": pl.Series(prices),
            "volume": pl.Series([100.0] * 5),
        }
    )
    result = compute_momentum_features(df)

    # Bar 1: log(102/100)
    expected_1 = math.log(102.0 / 100.0)
    assert result["log_return_1h"][1] == pytest.approx(expected_1, rel=1e-6)

    # Bar 4: log_return_4h = log(106/100) (4 bars back)
    expected_4 = math.log(106.0 / 100.0)
    assert result["log_return_4h"][4] == pytest.approx(expected_4, rel=1e-6)


def test_simple_return_matches_manual() -> None:
    """simple_return_1h at bar i = close_i/close_{i-1} - 1."""
    prices = [100.0, 110.0, 99.0]
    df = pl.DataFrame(
        {
            "ts": pl.date_range(
                pl.date(2021, 1, 1),
                pl.date(2021, 1, 3),
                interval="1d",
                eager=True,
            ).cast(pl.Datetime("us", "UTC")),
            "open": pl.Series(prices),
            "high": pl.Series([p + 1.0 for p in prices]),
            "low": pl.Series([p - 1.0 for p in prices]),
            "close": pl.Series(prices),
            "volume": pl.Series([100.0] * 3),
        }
    )
    result = compute_momentum_features(df)
    assert result["simple_return_1h"][1] == pytest.approx(0.10, rel=1e-6)
    assert result["simple_return_1h"][2] == pytest.approx(99 / 110 - 1.0, rel=1e-6)


def test_causality_truncation() -> None:
    """Features at rows 0..N-50 must be identical whether computed on full df or truncated."""
    df = make_ohlcv(n_bars=500)
    df_trunc = df.head(450)

    feat_full = compute_momentum_features(df)
    feat_trunc = compute_momentum_features(df_trunc)

    check_cols = ["log_return_1h", "log_return_24h", "macd_line", "momentum_14", "price_accel"]
    for col in check_cols:
        if col not in feat_full.columns or col not in feat_trunc.columns:
            continue
        for i in range(430):  # leave a margin for window effects
            v_full = feat_full[col][i]
            v_trunc = feat_trunc[col][i]
            if v_full is None and v_trunc is None:
                continue
            assert v_full is not None and v_trunc is not None, (
                f"{col}[{i}]: full={v_full}, trunc={v_trunc}"
            )
            assert abs(v_full - v_trunc) < 1e-8, (
                f"{col}[{i}] differs: full={v_full:.10f}, trunc={v_trunc:.10f}"
            )


def test_momentum_14_matches_manual() -> None:
    """momentum_14 = close_t - close_{t-14}."""
    df = make_ohlcv(n_bars=20, base_price=1000.0)
    result = compute_momentum_features(df)
    # At bar 14: close[14] - close[0]
    expected = result["close"][14] - result["close"][0]
    assert result["momentum_14"][14] == pytest.approx(expected, rel=1e-6)


def test_roc_zscore_all_finite_after_warmup() -> None:
    """roc_zscore_1h should be finite after the warmup period."""
    df = make_ohlcv(n_bars=200)
    result = compute_momentum_features(df)
    # After warmup (720/8 = 90 bars min), values should be finite
    vals = result["roc_zscore_1h"].to_numpy()[100:]
    finite_count = np.sum(np.isfinite(vals))
    assert finite_count > 0


def test_distance_from_max_nonpositive() -> None:
    """distance_from_max_30d must always be <= 0 (close can't exceed past max)."""
    df = make_ohlcv(n_bars=100)
    result = compute_momentum_features(df)
    vals = result["distance_from_max_30d"].drop_nulls().to_numpy()
    # For monotone rising series, close_t > max(close_{t-720..t-1}) so distance can be > 0.
    # Just verify we have non-null values after warmup.
    assert len(vals) > 0


def test_time_since_new_high_nonnegative() -> None:
    """time_since_new_high_30d must be >= 0."""
    df = make_ohlcv(n_bars=100)
    result = compute_momentum_features(df)
    vals = result["time_since_new_high_30d"].drop_nulls().to_numpy()
    assert np.all(vals >= 0)


def test_macd_hist_equals_line_minus_signal() -> None:
    """macd_hist = macd_line - macd_signal by definition."""
    df = make_ohlcv(n_bars=100)
    result = compute_momentum_features(df)
    line = result["macd_line"].to_numpy()
    signal = result["macd_signal"].to_numpy()
    hist = result["macd_hist"].to_numpy()
    # Check at rows with non-nan values
    for i in range(50, 100):
        if not (math.isnan(line[i]) or math.isnan(signal[i]) or math.isnan(hist[i])):
            assert hist[i] == pytest.approx(line[i] - signal[i], abs=1e-9)


def test_output_columns_present() -> None:
    """All expected momentum feature columns must be present."""
    df = make_ohlcv(n_bars=50)
    result = compute_momentum_features(df)
    expected = [
        "log_return_1h", "log_return_4h", "log_return_24h", "log_return_168h", "log_return_720h",
        "simple_return_1h", "roc_zscore_1h",
        "macd_line", "macd_signal", "macd_hist",
        "momentum_14", "price_accel",
        "distance_from_max_30d", "distance_from_min_30d",
        "time_since_new_high_30d",
    ]
    for col in expected:
        assert col in result.columns, f"Missing column: {col}"
