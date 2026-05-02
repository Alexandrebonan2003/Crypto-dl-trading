"""Tests for volatility features."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from src.features.volatility import compute_volatility_features
from tests.fixtures.ohlcv_toy import make_ohlcv


def test_output_columns_present() -> None:
    """All expected volatility feature columns must be present."""
    df = make_ohlcv(n_bars=50)
    result = compute_volatility_features(df)
    expected = [
        "atr_14", "atr_24", "atr_168",
        "realized_vol_std_24h", "realized_vol_std_168h",
        "parkinson_vol_24h", "parkinson_vol_168h",
        "garman_klass_vol_24h", "garman_klass_vol_168h",
        "vol_of_vol_30d",
        "vol_regime_flag",
        "vol_term_structure",
    ]
    for col in expected:
        assert col in result.columns, f"Missing column: {col}"


def test_atr_positive() -> None:
    """ATR must always be > 0 on valid OHLCV with high != low."""
    df = make_ohlcv(n_bars=50)
    result = compute_volatility_features(df)
    for col in ("atr_14", "atr_24"):
        vals = result[col].drop_nulls().to_numpy()
        assert np.all(vals > 0), f"{col} has non-positive values"


def test_atr_constant_range() -> None:
    """ATR on constant high-low spread equals that spread."""
    n = 30
    prices = [100.0] * n
    df = pl.DataFrame({
        "ts": pl.date_range(
            pl.date(2021, 1, 1), pl.date(2021, 1, 30), interval="1d", eager=True
        ).cast(pl.Datetime("us", "UTC")),
        "open": pl.Series(prices),
        "high": pl.Series([p + 5.0 for p in prices]),
        "low": pl.Series([p - 5.0 for p in prices]),
        "close": pl.Series(prices),
        "volume": pl.Series([100.0] * n),
    })
    result = compute_volatility_features(df)
    # From bar 14 onward, ATR_14 should converge to 10.0 (high-low range)
    atr_vals = result["atr_14"].to_numpy()
    for v in atr_vals[14:]:
        assert abs(v - 10.0) < 1e-6, f"ATR_14 expected 10.0, got {v}"


def test_parkinson_constant_series() -> None:
    """When high == low (no intra-bar range), Parkinson vol = 0."""
    n = 50
    prices = [100.0 + i * 0.5 for i in range(n)]
    df = pl.DataFrame({
        "ts": pl.date_range(
            pl.date(2021, 1, 1), pl.date(2021, 2, 19), interval="1d", eager=True
        ).cast(pl.Datetime("us", "UTC")),
        "open": pl.Series(prices),
        "high": pl.Series(prices),  # high == close == low
        "low": pl.Series(prices),
        "close": pl.Series(prices),
        "volume": pl.Series([100.0] * n),
    })
    result = compute_volatility_features(df)
    vals = result["parkinson_vol_24h"].drop_nulls().to_numpy()
    assert np.all(vals == pytest.approx(0.0, abs=1e-10))


def test_realized_vol_zero_constant_prices() -> None:
    """Constant close prices → log_return = 0 → realized_vol_std = 0."""
    n = 50
    prices = [100.0] * n
    df = pl.DataFrame({
        "ts": pl.date_range(
            pl.date(2021, 1, 1), pl.date(2021, 2, 19), interval="1d", eager=True
        ).cast(pl.Datetime("us", "UTC")),
        "open": pl.Series(prices),
        "high": pl.Series([p + 1.0 for p in prices]),
        "low": pl.Series([p - 1.0 for p in prices]),
        "close": pl.Series(prices),
        "volume": pl.Series([100.0] * n),
    })
    result = compute_volatility_features(df)
    vals = result["realized_vol_std_24h"].drop_nulls().to_numpy()
    assert np.all(vals == pytest.approx(0.0, abs=1e-10))


def test_vol_regime_flag_values() -> None:
    """vol_regime_flag must only take values in {-1, 0, 1}."""
    df = make_ohlcv(n_bars=200)
    result = compute_volatility_features(df)
    vals = result["vol_regime_flag"].drop_nulls().to_numpy()
    assert set(vals).issubset({-1, 0, 1})


def test_vol_term_structure_ratio() -> None:
    """vol_term_structure = realized_vol_std_24h / realized_vol_std_168h."""
    df = make_ohlcv(n_bars=300)
    result = compute_volatility_features(df)
    # Check at rows where both are non-null and > 0
    short_v = result["realized_vol_std_24h"].to_numpy()
    long_v = result["realized_vol_std_168h"].to_numpy()
    ts_v = result["vol_term_structure"].to_numpy()
    for i in range(len(short_v)):
        if math.isnan(ts_v[i]) or math.isnan(short_v[i]) or math.isnan(long_v[i]):
            continue
        if long_v[i] > 0:
            assert ts_v[i] == pytest.approx(short_v[i] / long_v[i], rel=1e-6)


def test_causality_truncation() -> None:
    """Features at rows 0..N-50 must be identical on full and truncated df."""
    df = make_ohlcv(n_bars=400)
    df_trunc = df.head(350)

    feat_full = compute_volatility_features(df)
    feat_trunc = compute_volatility_features(df_trunc)

    check_cols = ["atr_14", "realized_vol_std_24h", "parkinson_vol_24h", "vol_term_structure"]
    for col in check_cols:
        if col not in feat_full.columns or col not in feat_trunc.columns:
            continue
        for i in range(330):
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
