"""Tests for PyTorch datasets and temporal scaler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.training.datasets import TemporalScaler, WindowedTimeSeriesDataset


def _make_df(n: int = 50, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({
        "f1": pl.Series(rng.standard_normal(n).tolist(), dtype=pl.Float64),
        "f2": pl.Series(rng.standard_normal(n).tolist(), dtype=pl.Float64),
        "target": pl.Series([i % 3 for i in range(n)], dtype=pl.Int64),
    })


def test_window_shape() -> None:
    """__getitem__ returns (window_size, n_features) tensor and scalar target."""
    df = _make_df(50)
    dataset = WindowedTimeSeriesDataset(df, ["f1", "f2"], "target", window_size=10)
    x, y = dataset[0]
    assert x.shape == (10, 2)
    assert y.shape == ()  # scalar


def test_len_correct() -> None:
    """Dataset length = n_rows - window_size + 1 (when no null targets)."""
    df = _make_df(50)
    window = 10
    dataset = WindowedTimeSeriesDataset(df, ["f1", "f2"], "target", window_size=window)
    assert len(dataset) == 50 - window + 1


def test_target_null_excluded() -> None:
    """Rows with null target are excluded from the dataset."""
    n = 30
    targets = [0] * 20 + [None] * 10  # type: ignore[list-item]
    df = pl.DataFrame({
        "f1": pl.Series(list(range(n)), dtype=pl.Float64),
        "target": pl.Series(targets, dtype=pl.Int64),
    })
    window = 5
    dataset = WindowedTimeSeriesDataset(df, ["f1"], "target", window_size=window)
    # Only 20 valid rows → 20 - 5 + 1 = 16
    assert len(dataset) == 16


def test_scaler_fit_train_only() -> None:
    """Scaler fitted on train does not use val statistics."""
    train = _make_df(100, seed=0)
    val = _make_df(50, seed=1)

    scaler = TemporalScaler()
    scaler.fit(train, ["f1", "f2"])

    mean_f1_train = float(train["f1"].mean())  # type: ignore[arg-type]
    assert abs(scaler._mean["f1"] - mean_f1_train) < 1e-6

    # Val means are different → scaler was NOT fit on val
    mean_f1_val = float(val["f1"].mean())  # type: ignore[arg-type]
    assert abs(scaler._mean["f1"] - mean_f1_val) > 0.01


def test_scaler_transform_zero_mean() -> None:
    """After fitting on a set and transforming same set, mean ≈ 0."""
    df = _make_df(200, seed=42)
    scaler = TemporalScaler()
    scaler.fit(df, ["f1", "f2"])
    transformed = scaler.transform(df)
    assert abs(float(transformed["f1"].mean())) < 1e-6  # type: ignore[arg-type]
    assert abs(float(transformed["f2"].mean())) < 1e-6  # type: ignore[arg-type]


def test_scaler_save_load(tmp_path: Path) -> None:
    """Save and reload scaler produces identical statistics."""
    df = _make_df(100, seed=0)
    scaler = TemporalScaler()
    scaler.fit(df, ["f1", "f2"])

    path = tmp_path / "scaler.json"
    scaler.save(path)

    scaler2 = TemporalScaler()
    scaler2.load(path)

    assert scaler2._mean == pytest.approx(scaler._mean)
    assert scaler2._std == pytest.approx(scaler._std)
