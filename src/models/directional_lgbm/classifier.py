"""Directional LGBM 3-class classifier for D1 perpetual-futures signals.

Classes:
    -1  → short_edge
     0  → no_trade (abstain)
    +1  → long_edge

Trained on triple_barrier_cost_aware labels.  Class weights are inversely
proportional to class frequency to handle imbalance.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger

# OI/LSR columns are excluded due to 97-98% null in historical data (Binance
# API limitation: endpoint only returns ~30 days of history).
_OI_LSR_COLS = frozenset(
    [
        "open_interest",
        "open_interest_value",
        "long_short_ratio",
        "long_account",
        "short_account",
        "oi_pctchange_1d",
        "oi_pctchange_7d",
        "oi_zscore_30d",
        "long_short_ratio_prev",
        "lsr_zscore_14d",
        "crowding_flag",
    ]
)

# Non-feature columns that must be excluded from training
_NON_FEATURE_COLS = frozenset(
    [
        "date",
        "ts",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "bar_count",
        "schema_version",
        "regime_label",  # string, not numeric
    ]
)


def get_feature_cols(df: pl.DataFrame, exclude_oi_lsr: bool = True) -> list[str]:
    """Return usable feature column names from a feature store DataFrame.

    Excludes OHLCV, metadata, string columns, and (optionally) OI/LSR columns
    that are nearly all-null in historical data.

    Args:
        df: Feature store DataFrame.
        exclude_oi_lsr: If True, exclude OI/LSR columns (recommended — 97-98% null).

    Returns:
        Sorted list of feature column names.
    """
    excluded = _NON_FEATURE_COLS.copy()
    if exclude_oi_lsr:
        excluded |= _OI_LSR_COLS

    label_prefixes = ("label_",)
    numeric_dtypes = (
        pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8,
    )

    cols = []
    for col in df.columns:
        if col in excluded:
            continue
        if any(col.startswith(p) for p in label_prefixes):
            continue
        if df[col].dtype not in numeric_dtypes:
            continue
        # Skip columns with > 50% nulls
        null_pct = df[col].is_null().mean()
        null_pct_f = float(null_pct) if null_pct is not None else 0.0  # type: ignore[arg-type]
        if null_pct_f > 0.5:
            logger.debug("Excluding '{}' ({}% null)", col, round(null_pct_f * 100, 1))
            continue
        cols.append(col)

    return sorted(cols)


class DirectionalLGBM:
    """3-class LightGBM directional classifier for D1 crypto strategies.

    Labels: -1 = short_edge, 0 = no_trade, +1 = long_edge.
    Internally remapped to 0/1/2 for LightGBM multiclass.

    Args:
        params: LightGBM training parameters (merged with safe defaults).
        abstention_threshold: Minimum max-class probability to emit a signal.
            Predictions below this are forced to class 0 (no_trade).
        n_estimators: Number of boosting rounds.
        early_stopping_rounds: Rounds without improvement before stopping.
    """

    # Map from original label {-1, 0, +1} to LightGBM class index {0, 1, 2}
    _LABEL_TO_IDX = {-1: 0, 0: 1, 1: 2}
    _IDX_TO_LABEL = {0: -1, 1: 0, 2: 1}

    def __init__(
        self,
        params: dict | None = None,
        abstention_threshold: float = 0.45,
        n_estimators: int = 300,
        early_stopping_rounds: int = 30,
    ) -> None:
        self._abstention_threshold = abstention_threshold
        self._n_estimators = n_estimators
        self._early_stopping_rounds = early_stopping_rounds
        self._feature_cols: list[str] = []
        self._model: lgb.Booster | None = None

        default_params: dict = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "min_child_samples": 20,
            "verbose": -1,
            "n_jobs": -1,
        }
        if params:
            default_params.update(params)
        self._params = default_params

    def fit(
        self,
        df_train: pl.DataFrame,
        y_train: pl.Series,
        df_val: pl.DataFrame,
        y_val: pl.Series,
        feature_cols: list[str] | None = None,
    ) -> None:
        """Fit the classifier on training data with validation for early stopping.

        Args:
            df_train: Training feature DataFrame.
            y_train: Training labels Series (values: -1, 0, +1).
            df_val: Validation feature DataFrame.
            y_val: Validation labels Series.
            feature_cols: Columns to use (auto-detected if None).
        """
        if feature_cols is None:
            feature_cols = get_feature_cols(df_train)
        self._feature_cols = feature_cols

        arr_tr = df_train.select(feature_cols).fill_null(0.0).to_numpy()
        y_tr = np.array([self._LABEL_TO_IDX[int(v)] for v in y_train.to_list()])
        arr_vl = df_val.select(feature_cols).fill_null(0.0).to_numpy()
        y_vl = np.array([self._LABEL_TO_IDX[int(v)] for v in y_val.to_list()])

        # Class weights inversely proportional to frequency
        class_counts = np.bincount(y_tr, minlength=3)
        total = len(y_tr)
        weights_map = {
            c: total / (3.0 * count) if count > 0 else 1.0
            for c, count in enumerate(class_counts)
        }
        sample_weights = np.array([weights_map[int(c)] for c in y_tr])

        dtrain = lgb.Dataset(arr_tr, label=y_tr, weight=sample_weights)
        dval = lgb.Dataset(arr_vl, label=y_vl, reference=dtrain)

        callbacks = [
            lgb.early_stopping(self._early_stopping_rounds, verbose=False),
            lgb.log_evaluation(-1),
        ]
        self._model = lgb.train(
            self._params,
            dtrain,
            num_boost_round=self._n_estimators,
            valid_sets=[dval],
            callbacks=callbacks,  # type: ignore[arg-type]
        )
        logger.info(
            "DirectionalLGBM trained: {} trees, {} features",
            self._model.num_trees(),
            len(feature_cols),
        )

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        """Return class probabilities.

        Args:
            X: Feature DataFrame.

        Returns:
            Array of shape (N, 3) with probabilities for [short, no_trade, long].
        """
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        arr_np = df.select(self._feature_cols).fill_null(0.0).to_numpy()
        return self._model.predict(arr_np)  # type: ignore[return-value]

    def predict_with_abstention(self, df: pl.DataFrame) -> pl.DataFrame:
        """Return discrete signals with abstention enforcement.

        Signal = 0 (abstain) when max class probability < abstention_threshold.

        Args:
            df: Feature DataFrame.

        Returns:
            DataFrame with columns:
            - ``signal``:     i8  — -1, 0, or +1
            - ``confidence``: f64 — max class probability
            - ``prob_short``, ``prob_neutral``, ``prob_long``: f64
        """
        proba = self.predict_proba(df)
        max_proba = proba.max(axis=1)
        class_idx = proba.argmax(axis=1)

        signals = np.where(
            max_proba >= self._abstention_threshold,
            np.array([self._IDX_TO_LABEL[int(i)] for i in class_idx]),
            0,
        ).astype(np.int8)

        return pl.DataFrame(
            {
                "signal": pl.Series(signals),
                "confidence": pl.Series(max_proba.astype(np.float64)),
                "prob_short": pl.Series(proba[:, 0].astype(np.float64)),
                "prob_neutral": pl.Series(proba[:, 1].astype(np.float64)),
                "prob_long": pl.Series(proba[:, 2].astype(np.float64)),
            }
        )

    def feature_importance(self, importance_type: str = "gain") -> pl.DataFrame:
        """Return feature importances sorted descending.

        Args:
            importance_type: 'gain' or 'split'.

        Returns:
            DataFrame with columns ``feature`` and ``importance``.
        """
        if self._model is None:
            raise RuntimeError("Model not fitted.")
        imp = self._model.feature_importance(importance_type=importance_type)
        return pl.DataFrame(
            {"feature": self._feature_cols, "importance": imp.tolist()}
        ).sort("importance", descending=True)

    def save(self, path: Path) -> None:
        """Save model and metadata to directory.

        Args:
            path: Directory path. Created if absent.
        """
        path.mkdir(parents=True, exist_ok=True)
        if self._model is None:
            raise RuntimeError("Model not fitted.")
        self._model.save_model(str(path / "model.lgb"))
        meta = {
            "feature_cols": self._feature_cols,
            "abstention_threshold": self._abstention_threshold,
            "n_estimators": self._n_estimators,
            "params": self._params,
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2))
        logger.info("DirectionalLGBM saved to {}", path)

    @classmethod
    def load(cls, path: Path) -> DirectionalLGBM:
        """Load a saved DirectionalLGBM from directory.

        Args:
            path: Directory containing ``model.lgb`` and ``meta.json``.

        Returns:
            Loaded DirectionalLGBM instance.
        """
        meta = json.loads((path / "meta.json").read_text())
        obj = cls(
            params=meta["params"],
            abstention_threshold=meta["abstention_threshold"],
            n_estimators=meta["n_estimators"],
        )
        obj._feature_cols = meta["feature_cols"]
        obj._model = lgb.Booster(model_file=str(path / "model.lgb"))
        logger.info("DirectionalLGBM loaded from {}", path)
        return obj
