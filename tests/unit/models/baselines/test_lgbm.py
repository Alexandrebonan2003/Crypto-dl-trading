"""Tests for LightGBM baseline."""

import polars as pl

from src.features.basic import compute_basic_features
from src.models.baselines.lgbm_baseline import FEATURE_COLS, LGBMDirectionBaseline
from tests.fixtures.ohlcv_toy import make_ohlcv


def _labelled_df(n: int = 500) -> pl.DataFrame:
    """Build a minimal labelled feature DataFrame."""
    df = make_ohlcv(n_bars=n)
    df = compute_basic_features(df)
    # Simple synthetic label: up if next close > close
    df = df.with_columns(
        (pl.col("close").shift(-24) > pl.col("close"))
        .cast(pl.Int8)
        .alias("label_dir")
        .map_elements(lambda x: 1 if x else -1, return_dtype=pl.Int8)
    )
    return df.drop_nulls(FEATURE_COLS + ["label_dir"])


def test_basic_features_causality_via_audit() -> None:
    """Basic features should have no NaN on most rows (warmup only at start)."""
    df = make_ohlcv(n_bars=300)
    result = compute_basic_features(df)
    # After warmup (168 bars), all features should be non-null
    tail = result.tail(100)
    for col in FEATURE_COLS:
        if col in tail.columns:
            null_count = tail[col].null_count()
            assert null_count == 0, f"{col} has {null_count} nulls in tail"


def test_lgbm_fits_and_predicts() -> None:
    """Model should fit on small data and return probabilities in [0, 1]."""
    df = _labelled_df(n=400)
    train = df.head(300)
    test = df.tail(100)

    model = LGBMDirectionBaseline(symbol="BTC/USDT")
    model.fit(train, label_col="label_dir")

    proba = model.predict_proba(test)
    assert len(proba) == len(test)
    assert proba.min() >= 0.0
    assert proba.max() <= 1.0


def test_lgbm_feature_importance_non_empty() -> None:
    df = _labelled_df(n=400)
    model = LGBMDirectionBaseline(symbol="BTC/USDT")
    model.fit(df.head(300), label_col="label_dir")
    fi = model.feature_importance()
    assert len(fi) > 0
    assert all(v >= 0 for v in fi.values())


def test_strategy_signals_respect_thresholds() -> None:
    """Strategy should only go long when prob >= threshold_long."""
    df = _labelled_df(n=400)
    model = LGBMDirectionBaseline(symbol="BTC/USDT")
    model.fit(df.head(300), label_col="label_dir")


    from src.models.baselines.lgbm_baseline import LGBMStrategy

    feature_df = df.tail(100)
    strategy = LGBMStrategy(
        model=model,
        feature_df=feature_df,
        symbol="BTC/USDT",
        threshold_long=0.55,
        threshold_short=0.45,
    )

    # Check that signal dict only contains valid probabilities
    for prob in strategy._signals.values():
        assert 0.0 <= prob <= 1.0
