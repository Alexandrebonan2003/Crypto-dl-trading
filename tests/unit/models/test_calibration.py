"""Tests for probability calibration utilities."""
from __future__ import annotations

import numpy as np
import pytest

from src.models.calibration import (
    CalibrationMetrics,
    IsotonicCalibrator,
    brier_score,
    expected_calibration_error,
    reliability_table,
)


def test_brier_score_perfect() -> None:
    """Perfect predictions → Brier score = 0."""
    labels = np.array([0, 1, 0, 1])
    probs = labels.astype(float)
    assert brier_score(probs, labels) == pytest.approx(0.0)


def test_brier_score_worst() -> None:
    """Perfectly wrong predictions → Brier score = 1."""
    labels = np.array([0, 1, 0, 1])
    probs = 1.0 - labels.astype(float)
    assert brier_score(probs, labels) == pytest.approx(1.0)


def test_brier_score_random() -> None:
    """Constant 0.5 predictions → Brier = 0.25."""
    labels = np.array([0, 1, 0, 1])
    probs = np.full(4, 0.5)
    assert brier_score(probs, labels) == pytest.approx(0.25)


def test_ece_perfectly_calibrated() -> None:
    """ECE ≈ 0 for well-calibrated predictions."""
    rng = np.random.default_rng(42)
    probs = rng.uniform(0, 1, 10000)
    labels = (rng.uniform(0, 1, 10000) < probs).astype(int)
    ece = expected_calibration_error(probs, labels, n_bins=10)
    assert ece < 0.05


def test_ece_overconfident() -> None:
    """Always predicting 1.0 when half the labels are 0 → high ECE."""
    labels = np.array([0, 1] * 100)
    probs = np.ones(200)
    ece = expected_calibration_error(probs, labels)
    assert ece > 0.3


def test_isotonic_calibrator_fit_transform() -> None:
    """Fit on val, transform test — output shape and bounds preserved."""
    rng = np.random.default_rng(0)
    val_probs = rng.uniform(0.4, 0.9, 200)
    val_labels = (val_probs + rng.normal(0, 0.1, 200) > 0.65).astype(int)
    test_probs = rng.uniform(0.4, 0.9, 100)

    cal = IsotonicCalibrator()
    cal.fit(val_probs, val_labels)
    out = cal.transform(test_probs)
    assert out.shape == (100,)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_isotonic_calibrator_not_fitted_raises() -> None:
    """transform before fit raises RuntimeError."""
    cal = IsotonicCalibrator()
    with pytest.raises(RuntimeError):
        cal.transform(np.array([0.5, 0.6]))


def test_calibrate_and_evaluate_returns_metrics() -> None:
    """calibrate_and_evaluate returns a CalibrationMetrics dataclass."""
    rng = np.random.default_rng(1)
    val_probs = rng.uniform(0.3, 0.7, 300)
    val_labels = (rng.uniform(0, 1, 300) < val_probs).astype(int)
    test_probs = rng.uniform(0.3, 0.7, 100)
    test_labels = (rng.uniform(0, 1, 100) < test_probs).astype(int)

    cal = IsotonicCalibrator()
    cal.fit(val_probs, val_labels)
    metrics = cal.calibrate_and_evaluate(test_probs, test_labels)

    assert isinstance(metrics, CalibrationMetrics)
    assert metrics.n_samples == 100
    assert metrics.method == "isotonic"
    assert 0.0 <= metrics.brier_before <= 1.0
    assert 0.0 <= metrics.brier_after <= 1.0


def test_reliability_table_bins() -> None:
    """reliability_table returns one row per non-empty bin."""
    rng = np.random.default_rng(5)
    probs = rng.uniform(0, 1, 500)
    labels = (rng.uniform(0, 1, 500) < probs).astype(int)
    table = reliability_table(probs, labels, n_bins=10)
    assert len(table) > 0
    for row in table:
        assert 0.0 <= row["bin_center"] <= 1.0
        assert 0.0 <= row["fraction_positive"] <= 1.0
        assert row["count"] > 0
