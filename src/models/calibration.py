"""Post-hoc probability calibration for direction classifiers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from loguru import logger
from sklearn.isotonic import IsotonicRegression


@dataclass
class CalibrationMetrics:
    """Before/after calibration comparison metrics."""

    brier_before: float
    brier_after: float
    ece_before: float
    ece_after: float
    n_samples: int
    method: str


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Binary Brier score: mean squared error between predicted probability and label.

    Args:
        probs: Class-1 probability predictions, shape (N,).
        labels: Binary integer labels {0, 1}, shape (N,).

    Returns:
        Brier score in [0, 1]. Lower is better.
    """
    return float(np.mean((probs - labels.astype(float)) ** 2))


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    """Expected Calibration Error using equal-width probability bins.

    Args:
        probs: Class-1 probability predictions, shape (N,).
        labels: Binary integer labels {0, 1}, shape (N,).
        n_bins: Number of probability bins.

    Returns:
        ECE in [0, 1]. Lower is better.
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(probs)
    for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:], strict=False)):
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        confidence = float(probs[mask].mean())
        accuracy = float(labels[mask].astype(float).mean())
        ece += (count / total) * abs(confidence - accuracy)
    return float(ece)


class IsotonicCalibrator:
    """Post-hoc isotonic regression calibration for binary classifiers.

    Fits a monotone mapping from predicted probabilities to empirical
    frequencies using the validation set, then applies it to test predictions.

    Example:
        cal = IsotonicCalibrator()
        cal.fit(val_probs, val_labels)
        metrics = cal.calibrate_and_evaluate(test_probs, test_labels)
    """

    def __init__(self) -> None:
        self._iso = IsotonicRegression(out_of_bounds="clip")
        self._fitted = False

    def fit(self, probs_val: np.ndarray, labels_val: np.ndarray) -> IsotonicCalibrator:
        """Fit calibrator on validation set.

        Args:
            probs_val: Class-1 probabilities on validation set, shape (N,).
            labels_val: Binary integer labels on validation set, shape (N,).

        Returns:
            Self for chaining.
        """
        self._iso.fit(probs_val, labels_val.astype(float))
        self._fitted = True
        logger.debug("IsotonicCalibrator fitted on {} validation samples.", len(probs_val))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Apply isotonic calibration mapping to probabilities.

        Args:
            probs: Class-1 probabilities to calibrate, shape (N,).

        Returns:
            Calibrated probabilities in [0, 1], shape (N,).
        """
        if not self._fitted:
            raise RuntimeError("IsotonicCalibrator must be fit before transform.")
        return np.clip(self._iso.transform(probs).astype(float), 0.0, 1.0)

    def calibrate_and_evaluate(
        self, probs_test: np.ndarray, labels_test: np.ndarray
    ) -> CalibrationMetrics:
        """Evaluate calibration improvement on test set.

        Args:
            probs_test: Uncalibrated class-1 probabilities on test set, shape (N,).
            labels_test: Binary integer labels on test set, shape (N,).

        Returns:
            CalibrationMetrics comparing before and after calibration.
        """
        probs_cal = self.transform(probs_test)
        return CalibrationMetrics(
            brier_before=brier_score(probs_test, labels_test),
            brier_after=brier_score(probs_cal, labels_test),
            ece_before=expected_calibration_error(probs_test, labels_test),
            ece_after=expected_calibration_error(probs_cal, labels_test),
            n_samples=len(probs_test),
            method="isotonic",
        )


def reliability_table(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> list[dict]:
    """Compute per-bin calibration statistics for a reliability diagram.

    Args:
        probs: Class-1 probability predictions, shape (N,).
        labels: Binary integer labels {0, 1}, shape (N,).
        n_bins: Number of equal-width bins.

    Returns:
        List of dicts with keys: bin_center, mean_confidence, fraction_positive, count.
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:], strict=False)):
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin_center": float((lo + hi) / 2),
                "mean_confidence": float(probs[mask].mean()),
                "fraction_positive": float(labels[mask].astype(float).mean()),
                "count": count,
            }
        )
    return rows
