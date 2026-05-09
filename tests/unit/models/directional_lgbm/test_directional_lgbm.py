"""Tests for DirectionalLGBM classifier."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.models.directional_lgbm.classifier import (
    _NON_FEATURE_COLS,
    _OI_LSR_COLS,
    DirectionalLGBM,
    get_feature_cols,
)


def _make_df(n: int = 200, seed: int = 42) -> pl.DataFrame:
    """Synthetic feature DataFrame with known columns."""
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "date": pl.date_range(
                pl.date(2021, 1, 1), pl.date(2021, 1, 1) + pl.duration(days=n - 1), "1d", eager=True
            ),
            "close": rng.uniform(30000, 50000, n).tolist(),
            "open": rng.uniform(30000, 50000, n).tolist(),
            "high": rng.uniform(50000, 60000, n).tolist(),
            "low": rng.uniform(20000, 30000, n).tolist(),
            "volume": rng.uniform(1e6, 1e9, n).tolist(),
            "log_return_24h": rng.normal(0, 0.02, n).tolist(),
            "realized_vol_std_24h": np.abs(rng.normal(0.02, 0.005, n)).tolist(),
            "atr_14": rng.uniform(500, 2000, n).tolist(),
            "rsi_14": rng.uniform(20, 80, n).tolist(),
            "volume_zscore_24h": rng.normal(0, 1, n).tolist(),
            "open_interest": [None] * n,  # OI/LSR: all null
            "lsr_zscore_14d": [None] * n,
            "schema_version": ["v2"] * n,
            "regime_label": ["range"] * n,
        }
    )


def _make_labels(n: int, seed: int = 42) -> pl.Series:
    rng = np.random.default_rng(seed)
    vals = rng.choice([-1, 0, 1], size=n, p=[0.3, 0.4, 0.3])
    return pl.Series(vals.astype(np.int8))


def test_get_feature_cols_excludes_oi_lsr():
    df = _make_df()
    cols = get_feature_cols(df, exclude_oi_lsr=True)
    for bad in _OI_LSR_COLS:
        assert bad not in cols, f"{bad} should be excluded"


def test_get_feature_cols_excludes_non_feature():
    df = _make_df()
    cols = get_feature_cols(df)
    for bad in _NON_FEATURE_COLS:
        assert bad not in cols, f"{bad} should be excluded"


def test_get_feature_cols_excludes_high_null():
    df = _make_df()
    # open_interest is all-null → excluded regardless of oi_lsr flag
    cols = get_feature_cols(df, exclude_oi_lsr=False)
    assert "open_interest" not in cols


def test_predict_proba_shape():
    n = 200
    df = _make_df(n)
    y = _make_labels(n)
    feat_cols = get_feature_cols(df)
    model = DirectionalLGBM(n_estimators=20, abstention_threshold=0.40)
    model.fit(df[:150], y[:150], df[150:175], y[150:175], feature_cols=feat_cols)
    proba = model.predict_proba(df[175:])
    assert proba.shape == (25, 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_predict_proba_range():
    n = 200
    df = _make_df(n)
    y = _make_labels(n)
    feat_cols = get_feature_cols(df)
    model = DirectionalLGBM(n_estimators=20)
    model.fit(df[:150], y[:150], df[150:175], y[150:175], feature_cols=feat_cols)
    proba = model.predict_proba(df[175:])
    assert proba.min() >= 0.0
    assert proba.max() <= 1.0


def test_abstention_enforced():
    n = 200
    df = _make_df(n)
    y = _make_labels(n)
    feat_cols = get_feature_cols(df)
    # Very high threshold → most signals abstain
    model = DirectionalLGBM(n_estimators=20, abstention_threshold=0.99)
    model.fit(df[:150], y[:150], df[150:175], y[150:175], feature_cols=feat_cols)
    out = model.predict_with_abstention(df[175:])
    assert "signal" in out.columns
    assert "confidence" in out.columns
    # Most should be 0 (abstain) with 0.99 threshold
    n_nonzero = int((out["signal"] != 0).sum())
    assert n_nonzero < 15  # very few signals at 0.99 threshold


def test_output_columns():
    n = 200
    df = _make_df(n)
    y = _make_labels(n)
    feat_cols = get_feature_cols(df)
    model = DirectionalLGBM(n_estimators=20, abstention_threshold=0.40)
    model.fit(df[:150], y[:150], df[150:175], y[150:175], feature_cols=feat_cols)
    out = model.predict_with_abstention(df[175:])
    for col in ("signal", "confidence", "prob_short", "prob_neutral", "prob_long"):
        assert col in out.columns, f"Missing column: {col}"


def test_save_load(tmp_path):
    n = 200
    df = _make_df(n)
    y = _make_labels(n)
    feat_cols = get_feature_cols(df)
    model = DirectionalLGBM(n_estimators=20, abstention_threshold=0.40)
    model.fit(df[:150], y[:150], df[150:175], y[150:175], feature_cols=feat_cols)

    save_dir = tmp_path / "lgbm_model"
    model.save(save_dir)

    loaded = DirectionalLGBM.load(save_dir)
    proba_orig = model.predict_proba(df[175:])
    proba_load = loaded.predict_proba(df[175:])
    assert np.allclose(proba_orig, proba_load, atol=1e-6)
