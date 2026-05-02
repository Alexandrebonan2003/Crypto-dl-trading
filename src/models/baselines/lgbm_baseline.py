"""LightGBM directional classifier baseline."""

from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from loguru import logger

from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.portfolio import Portfolio
from src.config.constants import DEFAULT_SEED, HORIZON_24H

FEATURE_COLS = [
    "log_return_1h",
    "log_return_4h",
    "log_return_24h",
    "volatility_24h",
    "volatility_168h",
    "atr_14",
    "rsi_14",
    "volume_zscore_24h",
    "volume_zscore_168h",
    "hour_of_day",
    "day_of_week",
]


class LGBMDirectionBaseline:
    """LightGBM classifier for directional prediction.

    Args:
        symbol: Trading pair.
        horizon_bars: Prediction horizon in bars (default 24h).
    """

    def __init__(self, symbol: str, horizon_bars: int = HORIZON_24H) -> None:
        self._symbol = symbol
        self._horizon = horizon_bars
        self._model: lgb.LGBMClassifier | None = None
        self._feature_cols = FEATURE_COLS

    def fit(self, df_train: pl.DataFrame, label_col: str) -> None:
        """Train the model on labelled features.

        Args:
            df_train: DataFrame with feature columns and label column.
            label_col: Column name for the label (0, 1, or 2 for {down, neutral, up}).
        """
        valid = df_train.filter(pl.col(label_col).is_not_null())
        feat_cols = [c for c in self._feature_cols if c in valid.columns]

        x_arr = valid.select(feat_cols).to_numpy().astype(np.float32)
        y = valid[label_col].to_numpy().astype(np.int32)

        # Map labels: assume -1/0/1 → 0/1/2 for LightGBM multiclass
        y_mapped = y + 1  # -1→0, 0→1, 1→2

        n_classes = len(np.unique(y_mapped))

        params: dict[str, Any] = {
            "objective": "multiclass" if n_classes > 2 else "binary",
            "num_class": n_classes if n_classes > 2 else None,
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": DEFAULT_SEED,
            "verbose": -1,
        }
        if n_classes <= 2:
            params.pop("num_class")

        self._n_classes = n_classes
        self._model = lgb.LGBMClassifier(**params)
        self._model.fit(x_arr, y_mapped)
        self._feat_cols_used = feat_cols
        logger.info(
            "LightGBM trained on {} samples, {} features", len(x_arr), len(feat_cols)
        )

    def predict_proba(self, df: pl.DataFrame) -> pl.Series:
        """Predict probability of upward move (class 2 / label +1).

        Args:
            df: DataFrame with feature columns.

        Returns:
            Series of probabilities in [0, 1].
        """
        if self._model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        feat_cols = [c for c in self._feat_cols_used if c in df.columns]
        x_arr = df.select(feat_cols).to_numpy().astype(np.float32)

        if self._n_classes > 2:
            proba = self._model.predict_proba(x_arr)
            return pl.Series("proba_up", proba[:, 2].tolist())
        else:
            proba = self._model.predict_proba(x_arr)
            return pl.Series("proba_up", proba[:, 1].tolist())

    def feature_importance(self) -> dict[str, float]:
        """Return feature importance dict (feature → importance score).

        Returns:
            Dict mapping feature name to LightGBM importance.
        """
        if self._model is None:
            return {}
        importances = self._model.feature_importances_
        return dict(zip(self._feat_cols_used, importances.tolist(), strict=True))

    def save(self, path: Path) -> None:
        """Save model to disk.

        Args:
            path: File path for saving (pickle via joblib).
        """
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "LGBMDirectionBaseline":
        """Load model from disk.

        Args:
            path: File path of saved model.

        Returns:
            Loaded LGBMDirectionBaseline instance.
        """
        import joblib

        return joblib.load(path)


class LGBMStrategy:
    """Wraps LGBMDirectionBaseline for use with BacktestEngine.

    Emits MARKET orders based on probability thresholds.

    Args:
        model: Trained LGBMDirectionBaseline.
        feature_df: Full feature DataFrame with ts column.
        symbol: Trading pair.
        threshold_long: Probability threshold above which we go long.
        threshold_short: Probability threshold below which we go short (or flat).
    """

    def __init__(
        self,
        model: LGBMDirectionBaseline,
        feature_df: pl.DataFrame,
        symbol: str,
        threshold_long: float = 0.55,
        threshold_short: float = 0.45,
    ) -> None:
        self._model = model
        self._symbol = symbol
        self._th_long = threshold_long
        self._th_short = threshold_short
        # Index feature_df by ts for fast lookup
        self._signals: dict[datetime, float] = {}
        if len(feature_df) > 0:
            probas = model.predict_proba(feature_df)
            for ts_val, prob in zip(
                feature_df["ts"].to_list(), probas.to_list(), strict=True
            ):
                self._signals[ts_val] = prob

    def on_bar(
        self, ts: datetime, bar: dict, portfolio: Portfolio, pending_orders: list[Order]
    ) -> list[Order]:
        """Generate orders based on pre-computed signals.

        Args:
            ts: Bar close timestamp.
            bar: OHLCV dict.
            portfolio: Current portfolio.
            pending_orders: Pending unfilled orders.

        Returns:
            List of orders to submit.
        """
        if pending_orders:
            return []

        prob = self._signals.get(ts)
        if prob is None:
            return []

        pos = portfolio.positions.get(self._symbol)
        orders: list[Order] = []

        if prob >= self._th_long:
            if pos is None:
                qty = portfolio.cash * 0.95 / bar["close"]
                if qty > 1e-8:
                    orders.append(
                        make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)
                    )
        elif prob < self._th_short:
            if pos is not None and pos.qty_net > 0:
                orders.append(
                    make_order(self._symbol, OrderSide.SELL, OrderType.MARKET, pos.qty_net, ts)
                )

        return orders
