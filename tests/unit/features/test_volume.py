"""Tests for volume features."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.features.volume import compute_volume_features
from tests.fixtures.ohlcv_toy import make_ohlcv


def test_output_columns_present() -> None:
    """All expected volume feature columns must be present."""
    df = make_ohlcv(n_bars=50)
    result = compute_volume_features(df)
    expected = [
        "volume_zscore_24h", "volume_zscore_168h",
        "obv", "obv_slope_24h",
        "vwap_deviation_24h",
        "volume_clustering_ratio",
        "up_volume_ratio_24h",
    ]
    for col in expected:
        assert col in result.columns, f"Missing column: {col}"


def test_volume_zscore_manual() -> None:
    """volume_zscore_24h is (vol - mean) / std over rolling 24 bars."""
    n = 30
    # Constant volume → std = 0 → zscore = 0.0 (else branch)
    volumes = [1000.0] * n
    df = pl.DataFrame({
        "ts": pl.date_range(
            pl.date(2021, 1, 1), pl.date(2021, 1, 30), interval="1d", eager=True
        ).cast(pl.Datetime("us", "UTC")),
        "open": pl.Series([100.0] * n),
        "high": pl.Series([101.0] * n),
        "low": pl.Series([99.0] * n),
        "close": pl.Series([100.0] * n),
        "volume": pl.Series(volumes),
    })
    result = compute_volume_features(df)
    zscores = result["volume_zscore_24h"].to_numpy()
    # With constant volume, std = 0, so zscore = 0.0
    assert np.all(zscores == pytest.approx(0.0, abs=1e-10))


def test_obv_cumulative_rising() -> None:
    """Rising prices → OBV strictly increases."""
    n = 20
    prices = [100.0 + i for i in range(n)]
    df = pl.DataFrame({
        "ts": pl.date_range(
            pl.date(2021, 1, 1), pl.date(2021, 1, 20), interval="1d", eager=True
        ).cast(pl.Datetime("us", "UTC")),
        "open": pl.Series(prices),
        "high": pl.Series([p + 1.0 for p in prices]),
        "low": pl.Series([p - 1.0 for p in prices]),
        "close": pl.Series(prices),
        "volume": pl.Series([100.0] * n),
    })
    result = compute_volume_features(df)
    obv = result["obv"].to_numpy()
    # From bar 1 onward, each rising close adds +100 to OBV
    assert np.all(np.diff(obv[1:]) > 0)


def test_up_volume_ratio_bounds() -> None:
    """up_volume_ratio_24h must always be in [0, 1]."""
    df = make_ohlcv(n_bars=100)
    result = compute_volume_features(df)
    vals = result["up_volume_ratio_24h"].to_numpy()
    assert np.all(vals >= 0.0)
    assert np.all(vals <= 1.0)


def test_up_volume_ratio_all_down() -> None:
    """Falling prices only → up_volume_ratio_24h should be near 0."""
    n = 30
    prices = [100.0 - i * 0.5 for i in range(n)]
    df = pl.DataFrame({
        "ts": pl.date_range(
            pl.date(2021, 1, 1), pl.date(2021, 1, 30), interval="1d", eager=True
        ).cast(pl.Datetime("us", "UTC")),
        "open": pl.Series(prices),
        "high": pl.Series([p + 0.1 for p in prices]),
        "low": pl.Series([p - 0.1 for p in prices]),
        "close": pl.Series(prices),
        "volume": pl.Series([100.0] * n),
    })
    result = compute_volume_features(df)
    # After the first bar (where lr=0 from fill_null), all bars are down
    vals = result["up_volume_ratio_24h"].to_numpy()[5:]
    assert np.all(vals == pytest.approx(0.0, abs=1e-10))


def test_causality_truncation() -> None:
    """Features at rows 0..N-50 must be identical on full and truncated df."""
    df = make_ohlcv(n_bars=400)
    df_trunc = df.head(350)

    feat_full = compute_volume_features(df)
    feat_trunc = compute_volume_features(df_trunc)

    check_cols = ["volume_zscore_24h", "obv", "vwap_deviation_24h", "up_volume_ratio_24h"]
    for col in check_cols:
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
