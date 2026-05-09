"""Meta-labeling: second-stage binary filter for the directional LGBM signals.

The meta-labeler asks "given that the primary model emitted a signal, was this
signal actually profitable net of costs?"  It is trained on out-of-sample
primary signals from the validation fold to avoid leakage.

Architecture:
    Primary classifier (3-class LGBM)
        ↓ → signal ≠ 0
    Meta-labeler (binary LGBM)
        Features = primary features + prob_max + prob_short/long + regime
        Label    = 1 if trade was profitable net of costs, else 0
        ↓ → meta_prob ≥ meta_threshold → FINAL signal
        ↓ → meta_prob < meta_threshold → ABSTAIN (signal = 0)
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger


def generate_meta_labels(
    primary_signals: pl.DataFrame,
    realized_returns: pl.Series,
    transaction_cost_bps: float = 20.0,
) -> pl.Series:
    """Compute binary meta-labels: was this primary signal profitable net of costs?

    Only rows where ``primary_signals['signal'] != 0`` are labelled 1 or 0.
    Rows where the primary signal is 0 are labelled 0 by convention (never traded).

    Args:
        primary_signals: DataFrame with column ``signal`` (i8: -1, 0, +1)
            and ``confidence`` (f64).
        realized_returns: Series of realized log-returns over the holding period.
            Positive = price went up, negative = price went down.
        transaction_cost_bps: Round-trip cost in basis points.  Default 20 bps
            (≈ 7.5 taker + 2 slippage per leg × 2, D1 directional).

    Returns:
        Binary Series (i8) — 1 if the trade was profitable net of costs, else 0.
    """
    cost_frac = transaction_cost_bps / 10_000
    signals = primary_signals["signal"].to_numpy().astype(np.int8)
    rets = realized_returns.to_numpy().astype(np.float64)

    meta = np.zeros(len(signals), dtype=np.int8)
    for i in range(len(signals)):
        sig = signals[i]
        if sig == 0:
            continue
        # Directional return: positive when signal direction matches price move
        directional_ret = float(sig) * rets[i]
        net_ret = directional_ret - cost_frac
        meta[i] = 1 if net_ret > 0 else 0

    return pl.Series(meta)


# Extra meta-features derived from primary model outputs
_META_EXTRA_COLS = ["confidence", "prob_short", "prob_neutral", "prob_long"]

# Regime/context columns to include in meta features (if present)
_REGIME_COLS = [
    "adx_14",
    "trend_strength",
    "bull_bear_ma_regime",
    "volatility_regime",
    "hurst_exponent_30d",
    "funding_zscore_30d",
    "funding_regime",
    "vol_regime_flag",
    "vol_term_structure",
]


def build_meta_features(
    df: pl.DataFrame,
    primary_output: pl.DataFrame,
    feature_cols: list[str],
) -> pl.DataFrame:
    """Assemble meta-labeler feature matrix.

    Combines a subset of primary features with the primary model's probability
    outputs and regime/context columns.

    Args:
        X: Original feature store DataFrame.
        primary_output: Output of ``DirectionalLGBM.predict_with_abstention()``
            with columns ``signal``, ``confidence``, ``prob_short``, etc.
        feature_cols: Feature columns from the primary model.

    Returns:
        DataFrame ready for meta-labeler training/inference.
    """
    extra = [c for c in _META_EXTRA_COLS if c in primary_output.columns]
    regime = [c for c in _REGIME_COLS if c in df.columns]

    seen: set[str] = set()
    parts = []
    if extra:
        parts.append(primary_output.select(extra))
        seen.update(extra)
    if regime:
        new_regime = [c for c in regime if c not in seen]
        if new_regime:
            parts.append(df.select(new_regime))
            seen.update(new_regime)
    # Include a subset of primary features (avoid dimensionality explosion)
    primary_subset = [c for c in feature_cols if c in df.columns and c not in seen][:30]
    if primary_subset:
        parts.append(df.select(primary_subset))

    if not parts:
        raise ValueError("No meta-features could be assembled")

    return pl.concat(parts, how="horizontal")


class MetaLabeler:
    """Binary LightGBM filter trained on out-of-sample primary signals.

    Reduces trades by ~30% while improving precision on retained signals.

    Args:
        params: LightGBM params (merged with safe defaults).
        meta_threshold: Minimum meta-probability to pass a signal through.
        n_estimators: Number of boosting rounds.
        early_stopping_rounds: Early stopping patience.
    """

    def __init__(
        self,
        params: dict | None = None,
        meta_threshold: float = 0.52,
        n_estimators: int = 200,
        early_stopping_rounds: int = 20,
    ) -> None:
        self._meta_threshold = meta_threshold
        self._n_estimators = n_estimators
        self._early_stopping_rounds = early_stopping_rounds
        self._meta_feature_cols: list[str] = []
        self._model: lgb.Booster | None = None

        default_params: dict = {
            "objective": "binary",
            "metric": "binary_logloss",
            "num_leaves": 15,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "min_child_samples": 10,
            "verbose": -1,
            "n_jobs": -1,
        }
        if params:
            default_params.update(params)
        self._params = default_params

    def fit(
        self,
        df_meta_train: pl.DataFrame,
        y_meta_train: pl.Series,
        df_meta_val: pl.DataFrame,
        y_meta_val: pl.Series,
    ) -> None:
        """Train the binary meta-labeler.

        Args:
            df_meta_train: Meta-feature DataFrame (train, non-zero-signal rows only).
            y_meta_train: Binary labels from ``generate_meta_labels()``.
            df_meta_val: Meta-feature DataFrame (val, non-zero-signal rows only).
            y_meta_val: Binary validation labels.
        """
        self._meta_feature_cols = list(df_meta_train.columns)

        arr_tr = df_meta_train.fill_null(0.0).to_numpy()
        y_tr = y_meta_train.to_numpy().astype(np.float32)
        arr_vl = df_meta_val.fill_null(0.0).to_numpy()
        y_vl = y_meta_val.to_numpy().astype(np.float32)

        if len(np.unique(y_tr)) < 2:
            logger.warning("Meta-labeler: only one class in training data — skipping fit")
            return

        dtrain = lgb.Dataset(arr_tr, label=y_tr)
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
            "MetaLabeler trained: {} trees, {} meta-features",
            self._model.num_trees(),
            len(self._meta_feature_cols),
        )

    def predict_filter(
        self,
        primary_output: pl.DataFrame,
        df_meta: pl.DataFrame,
    ) -> pl.DataFrame:
        """Apply the meta-filter to primary signals.

        If the model is not fitted (e.g. single-class training fallback),
        all non-zero primary signals are passed through unchanged.

        Args:
            primary_output: Primary model output DataFrame
                (``signal``, ``confidence``, ``prob_*`` columns).
            df_meta: Meta-feature DataFrame (same row order as primary_output).

        Returns:
            DataFrame with columns ``final_signal`` (i8) and ``meta_prob`` (f64).
        """
        primary_signals = primary_output["signal"].to_numpy().astype(np.int8)
        n = len(primary_signals)

        if self._model is None:
            logger.warning("MetaLabeler not fitted — passing all primary signals through")
            return pl.DataFrame(
                {
                    "final_signal": pl.Series(primary_signals),
                    "meta_prob": pl.Series(np.full(n, float("nan"))),
                }
            )

        arr_np = df_meta.select(self._meta_feature_cols).fill_null(0.0).to_numpy()
        meta_prob = self._model.predict(arr_np)

        final_signals = np.zeros(n, dtype=np.int8)
        for i in range(n):
            if primary_signals[i] != 0 and float(meta_prob[i]) >= self._meta_threshold:
                final_signals[i] = primary_signals[i]

        return pl.DataFrame(
            {
                "final_signal": pl.Series(final_signals),
                "meta_prob": pl.Series(np.asarray(meta_prob, dtype=np.float64)),
            }
        )

    def save(self, path: Path) -> None:
        """Save meta-labeler to directory.

        Args:
            path: Directory path. Created if absent.
        """
        path.mkdir(parents=True, exist_ok=True)
        if self._model is None:
            logger.warning("MetaLabeler not fitted — saving empty placeholder")
            (path / "meta.json").write_text(
                json.dumps({"fitted": False, "meta_feature_cols": self._meta_feature_cols})
            )
            return
        self._model.save_model(str(path / "model.lgb"))
        meta = {
            "fitted": True,
            "meta_feature_cols": self._meta_feature_cols,
            "meta_threshold": self._meta_threshold,
            "params": self._params,
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2))
        logger.info("MetaLabeler saved to {}", path)

    @classmethod
    def load(cls, path: Path) -> MetaLabeler:
        """Load a saved MetaLabeler from directory.

        Args:
            path: Directory containing ``model.lgb`` and ``meta.json``.

        Returns:
            Loaded MetaLabeler instance.
        """
        meta = json.loads((path / "meta.json").read_text())
        obj = cls(
            params=meta.get("params"),
            meta_threshold=meta.get("meta_threshold", 0.52),
        )
        obj._meta_feature_cols = meta.get("meta_feature_cols", [])
        if meta.get("fitted") and (path / "model.lgb").exists():
            obj._model = lgb.Booster(model_file=str(path / "model.lgb"))
        logger.info("MetaLabeler loaded from {}", path)
        return obj
