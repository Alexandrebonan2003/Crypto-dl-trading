"""Unit tests for src/features/audit.py."""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.features.audit import (
    audit_label_leakage,
    audit_no_future_peek,
    audit_time_monotonicity,
)
from tests.fixtures.ohlcv_toy import make_ohlcv

_START = datetime(2021, 1, 1, tzinfo=UTC)


def _ts_series(n: int) -> pl.Series:
    return pl.Series([_START + timedelta(hours=i) for i in range(n)]).dt.replace_time_zone("UTC")


def _clean_df(n: int = 50) -> pl.DataFrame:
    df = make_ohlcv(n_bars=n, start=_START)
    return df.with_columns([
        (pl.col("close").pct_change()).alias("feat_ret"),
        (pl.col("volume") / pl.col("volume").mean()).alias("feat_vol"),
    ])


# ---------------------------------------------------------------------------
# time_monotonicity
# ---------------------------------------------------------------------------


def test_audit_detects_duplicate_ts() -> None:
    """Duplicate timestamps must trigger a violation."""
    df = _clean_df()
    duped = pl.concat([df, df.head(1)])
    report = audit_time_monotonicity(duped)
    assert report.has_violations
    assert any("duplicate" in c.details.lower() for c in report.checks)


def test_audit_detects_non_monotone_ts() -> None:
    """Out-of-order timestamps must trigger a violation."""
    df = _clean_df()
    # Reverse order
    report = audit_time_monotonicity(df.reverse())
    assert report.has_violations


def test_audit_passes_clean_monotone_ts() -> None:
    """Clean ascending unique timestamps must pass."""
    df = _clean_df()
    report = audit_time_monotonicity(df)
    assert not report.has_violations


# ---------------------------------------------------------------------------
# future_peek (shift-minus-1 detection)
# ---------------------------------------------------------------------------


def test_audit_detects_shift_minus_1() -> None:
    """A feature that is close.shift(-1) must be flagged as future peek."""
    df = _clean_df()
    # Inject a leaking feature: the NEXT bar's close
    leaked = df.with_columns(pl.col("close").shift(-1).alias("feat_leak"))
    report = audit_no_future_peek(leaked, feature_cols=["feat_leak"])
    assert report.has_violations


def test_audit_passes_clean_features_no_peek() -> None:
    """Genuine causal features must not be flagged."""
    df = _clean_df()
    report = audit_no_future_peek(df, feature_cols=["feat_ret", "feat_vol"])
    assert not report.has_violations


# ---------------------------------------------------------------------------
# label_leakage
# ---------------------------------------------------------------------------


def test_audit_detects_label_as_feature() -> None:
    """A feature that is identical to a label should trigger label leakage violation."""
    df = _clean_df()
    # Inject a label column and a copy of it as a feature
    df_with_label = df.with_columns([
        pl.col("close").alias("label_dir_h24"),
        pl.col("close").alias("feat_same_as_label"),  # |corr| == 1.0
    ])
    report = audit_label_leakage(
        df_with_label,
        label_cols=["label_dir_h24"],
        feature_cols=["feat_same_as_label"],
    )
    assert report.has_violations


def test_audit_passes_uncorrelated_feature() -> None:
    """A feature with low correlation to label must not be flagged."""
    n = 50
    import numpy as np

    rng = np.random.default_rng(0)
    df = pl.DataFrame({
        "ts": _ts_series(n),
        "label_dir_h24": pl.Series(rng.integers(-1, 2, n).tolist()).cast(pl.Int8),
        "feat_noise": pl.Series(rng.standard_normal(n).tolist()),
    })
    report = audit_label_leakage(df, label_cols=["label_dir_h24"], feature_cols=["feat_noise"])
    assert not report.has_violations
