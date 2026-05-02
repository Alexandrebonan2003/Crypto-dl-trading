"""PyTorch datasets and scalers for time-series training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor
from torch.utils.data import Dataset


class TemporalScaler:
    """Feature scaler fitted on training data only.

    Computes per-column mean and std on the training set, then applies
    z-score normalization. NaN/Inf features are replaced with 0 after scaling.

    Args:
        None
    """

    def __init__(self) -> None:
        self._mean: dict[str, float] = {}
        self._std: dict[str, float] = {}
        self._feature_cols: list[str] = []

    def fit(self, df_train: pl.DataFrame, feature_cols: list[str]) -> None:
        """Fit scaler from training data.

        Args:
            df_train: Training DataFrame (must not contain val/test data).
            feature_cols: Columns to compute statistics for.
        """
        self._feature_cols = list(feature_cols)
        for col in feature_cols:
            series = df_train[col].drop_nulls().cast(pl.Float64)
            arr = series.to_numpy()
            self._mean[col] = float(np.nanmean(arr)) if len(arr) > 0 else 0.0
            self._std[col] = float(np.nanstd(arr)) if len(arr) > 0 else 1.0
            if self._std[col] == 0.0:
                self._std[col] = 1.0

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Apply z-score normalization using fitted statistics.

        Args:
            df: DataFrame to transform (may be train, val, or test).

        Returns:
            DataFrame with feature columns z-score normalized.
        """
        exprs = []
        for col in self._feature_cols:
            if col not in df.columns:
                continue
            mean = self._mean.get(col, 0.0)
            std = self._std.get(col, 1.0)
            exprs.append(
                ((pl.col(col).cast(pl.Float64) - mean) / std)
                .fill_nan(0.0)
                .fill_null(0.0)
                .alias(col)
            )
        if exprs:
            df = df.with_columns(exprs)
        return df

    def save(self, path: Path) -> None:
        """Serialize scaler statistics to a JSON file.

        Args:
            path: Destination path for the JSON file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_cols": self._feature_cols,
            "mean": self._mean,
            "std": self._std,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    def load(self, path: Path) -> None:
        """Deserialize scaler statistics from a JSON file.

        Args:
            path: Path to the JSON file produced by save().
        """
        with open(path) as f:
            payload = json.load(f)
        self._feature_cols = payload["feature_cols"]
        self._mean = payload["mean"]
        self._std = payload["std"]


class WindowedTimeSeriesDataset(Dataset):  # type: ignore[type-arg]
    """Sliding-window dataset for time-series classification.

    Each sample is a window of `window_size` consecutive bars.
    Rows with a null target are excluded from indexing.

    Args:
        df: Source DataFrame (sorted by ts, already scaled).
        feature_cols: Columns to use as features.
        target_col: Column to use as the integer class label.
        window_size: Number of bars per sample.
        scaler: Optional TemporalScaler to apply before returning tensors.
    """

    def __init__(
        self,
        df: pl.DataFrame,
        feature_cols: list[str],
        target_col: str,
        window_size: int,
        scaler: TemporalScaler | None = None,
    ) -> None:
        if scaler is not None:
            df = scaler.transform(df)

        # Keep only rows with a non-null target
        df = df.filter(pl.col(target_col).is_not_null())

        self._features: np.ndarray = (
            df.select(feature_cols).cast(pl.Float32).to_numpy()
        )
        self._targets: np.ndarray = df[target_col].cast(pl.Int64).to_numpy()
        self._window_size = window_size
        self._n_valid = max(0, len(self._features) - window_size + 1)

    def __len__(self) -> int:
        return self._n_valid

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """Return (features_window, target) tensors.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (float32 tensor shape (window_size, n_features),
                      int64 tensor shape (1,)).
        """
        x = torch.from_numpy(
            self._features[idx : idx + self._window_size].copy()
        )  # (T, F)
        y = torch.tensor(self._targets[idx + self._window_size - 1], dtype=torch.long)
        return x, y
