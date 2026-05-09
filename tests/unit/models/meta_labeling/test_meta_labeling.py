"""Tests for MetaLabeler and meta-label generation."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.models.meta_labeling.meta import (
    MetaLabeler,
    build_meta_features,
    generate_meta_labels,
)


def _primary_output(n: int, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    signals = rng.choice([-1, 0, 1], size=n, p=[0.25, 0.5, 0.25]).astype(np.int8)
    confidence = rng.uniform(0.4, 0.9, n)
    prob_short = rng.dirichlet(np.ones(3), size=n)
    return pl.DataFrame(
        {
            "signal": pl.Series(signals),
            "confidence": pl.Series(confidence.astype(np.float64)),
            "prob_short": pl.Series(prob_short[:, 0].astype(np.float64)),
            "prob_neutral": pl.Series(prob_short[:, 1].astype(np.float64)),
            "prob_long": pl.Series(prob_short[:, 2].astype(np.float64)),
        }
    )


def _realized_returns(n: int, seed: int = 0) -> pl.Series:
    rng = np.random.default_rng(seed)
    return pl.Series(rng.normal(0.005, 0.02, n).astype(np.float64))


def _feature_df(n: int, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "log_return_24h": rng.normal(0, 0.02, n).tolist(),
            "adx_14": rng.uniform(10, 50, n).tolist(),
            "vol_regime_flag": rng.choice([-1, 0, 1], n).tolist(),
            "funding_zscore_30d": rng.normal(0, 1, n).tolist(),
        }
    )


def test_generate_meta_labels_shape():
    n = 100
    primary = _primary_output(n)
    rets = _realized_returns(n)
    meta = generate_meta_labels(primary, rets, transaction_cost_bps=20.0)
    assert len(meta) == n


def test_generate_meta_labels_zero_for_flat_signal():
    primary = pl.DataFrame(
        {
            "signal": pl.Series([0] * 50, dtype=pl.Int8),
            "confidence": pl.Series([0.5] * 50),
        }
    )
    rets = _realized_returns(50)
    meta = generate_meta_labels(primary, rets)
    assert int(meta.sum()) == 0  # all signals=0 → meta=0


def test_generate_meta_labels_binary():
    n = 100
    primary = _primary_output(n)
    rets = _realized_returns(n)
    meta = generate_meta_labels(primary, rets)
    unique_vals = set(meta.to_numpy().tolist())
    assert unique_vals.issubset({0, 1})


def test_meta_filter_reduces_trades():
    """Meta-labeler should reduce the number of non-zero signals."""
    n = 200
    primary = _primary_output(n)
    df_feat = _feature_df(n)
    feat_cols = list(df_feat.columns)

    # Build meta features (full, for inference)
    df_meta_full = build_meta_features(df_feat, primary, feat_cols)
    rets = _realized_returns(n)
    y_meta = generate_meta_labels(primary, rets)

    nonzero_mask = primary["signal"] != 0
    if int(nonzero_mask.sum()) < 20:
        pytest.skip("Too few non-zero signals for this test")

    # Train only on non-zero signal rows
    df_meta_nz = df_meta_full.filter(nonzero_mask)
    y_meta_nz = y_meta.filter(nonzero_mask)

    n_train = int(len(df_meta_nz) * 0.8)
    meta_model = MetaLabeler(meta_threshold=0.50, n_estimators=50)
    if n_train >= 10 and len(df_meta_nz) - n_train >= 5:
        meta_model.fit(
            df_meta_nz[:n_train], y_meta_nz[:n_train],
            df_meta_nz[n_train:], y_meta_nz[n_train:],
        )

    # Predict on full df_meta (same length as primary)
    result = meta_model.predict_filter(primary, df_meta_full)
    n_primary_nonzero = int((primary["signal"] != 0).sum())
    n_final_nonzero = int((result["final_signal"] != 0).sum())
    # Meta-labeler should only reduce or maintain the number of signals
    assert n_final_nonzero <= n_primary_nonzero


def test_meta_no_signal_from_zero_primary():
    """final_signal must be 0 wherever primary signal is 0."""
    n = 200
    primary = _primary_output(n)
    df_feat = _feature_df(n)
    feat_cols = list(df_feat.columns)
    df_meta = build_meta_features(df_feat, primary, feat_cols)

    # Unfitted meta-labeler: passthrough
    meta_model = MetaLabeler()
    result = meta_model.predict_filter(primary, df_meta)

    zero_primary_mask = (primary["signal"] == 0).to_numpy()
    final_at_zero_primary = result["final_signal"].to_numpy()[zero_primary_mask]
    assert np.all(final_at_zero_primary == 0), \
        "final_signal must be 0 wherever primary signal is 0"


def test_build_meta_features_columns():
    n = 50
    primary = _primary_output(n)
    df_feat = _feature_df(n)
    feat_cols = list(df_feat.columns)
    df_meta = build_meta_features(df_feat, primary, feat_cols)
    assert len(df_meta.columns) > 0
    assert len(df_meta) == n


def test_meta_save_load(tmp_path):
    n = 200
    primary = _primary_output(n)
    df_feat = _feature_df(n)
    feat_cols = list(df_feat.columns)
    df_meta_full = build_meta_features(df_feat, primary, feat_cols)
    rets = _realized_returns(n)
    y_meta = generate_meta_labels(primary, rets)

    nonzero = primary["signal"] != 0
    df_meta_nz = df_meta_full.filter(nonzero)
    y_nz = y_meta.filter(nonzero)

    if len(df_meta_nz) < 20:
        pytest.skip("Too few non-zero signals")

    n_tr = int(len(df_meta_nz) * 0.8)
    model = MetaLabeler(n_estimators=30, meta_threshold=0.50)
    if len(np.unique(y_nz[:n_tr].to_numpy())) >= 2:
        model.fit(df_meta_nz[:n_tr], y_nz[:n_tr], df_meta_nz[n_tr:], y_nz[n_tr:])

    save_dir = tmp_path / "meta"
    model.save(save_dir)
    loaded = MetaLabeler.load(save_dir)

    r1 = model.predict_filter(primary, df_meta_full)
    r2 = loaded.predict_filter(primary, df_meta_full)
    assert r1["final_signal"].to_list() == r2["final_signal"].to_list()
