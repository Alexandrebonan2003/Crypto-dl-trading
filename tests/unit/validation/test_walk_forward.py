"""Tests for walk-forward validation orchestrator."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from src.backtest.orders import Order
from src.backtest.portfolio import Portfolio
from src.models.baselines.buyhold import BuyHoldStrategy
from src.validation.splits import walk_forward_expanding
from src.validation.walk_forward import WalkForwardResult, run_walk_forward


def _make_feature_df(n_bars: int = 500, base_price: float = 30_000.0) -> pl.DataFrame:
    """Build a minimal feature DataFrame with OHLCV + two numeric features."""
    start = datetime(2021, 1, 1, tzinfo=UTC)
    ts = [start + timedelta(hours=i) for i in range(n_bars)]
    prices = [base_price + i * 5.0 for i in range(n_bars)]
    return pl.DataFrame(
        {
            "ts": pl.Series(ts).dt.replace_time_zone("UTC"),
            "open": pl.Series([p - 5.0 for p in prices], dtype=pl.Float64),
            "high": pl.Series([p + 10.0 for p in prices], dtype=pl.Float64),
            "low": pl.Series([p - 10.0 for p in prices], dtype=pl.Float64),
            "close": pl.Series(prices, dtype=pl.Float64),
            "volume": pl.Series([100.0 + i for i in range(n_bars)], dtype=pl.Float64),
            "feat_a": pl.Series(
                [float(i % 10) for i in range(n_bars)], dtype=pl.Float64
            ),
            "feat_b": pl.Series(
                [float(i) * 0.01 for i in range(n_bars)], dtype=pl.Float64
            ),
        }
    )


class _PassiveStrategy:
    """Strategy that does nothing (never submits orders). Used for structural tests."""

    def __init__(self, symbol: str = "BTC/USDT") -> None:
        self._symbol = symbol

    def on_bar(
        self, ts: datetime, bar: dict, portfolio: Portfolio, pending_orders: list[Order]
    ) -> list[Order]:
        return []


def _passive_factory(
    df_train: pl.DataFrame, df_val: pl.DataFrame, df_test: pl.DataFrame
) -> _PassiveStrategy:
    return _PassiveStrategy()


def test_wf_returns_correct_number_of_folds() -> None:
    """run_walk_forward returns one fold result per split."""
    df = _make_feature_df(500)
    splits = walk_forward_expanding(
        df, n_folds=3, min_train_bars=200, val_bars=80, test_bars=80, embargo_bars=5
    )
    result = run_walk_forward(_passive_factory, df, splits)
    assert isinstance(result, WalkForwardResult)
    assert len(result.fold_results) == len(splits)
    assert len(result.metrics_per_fold) == len(splits)


def test_wf_respects_chronology() -> None:
    """Fold i+1 test period starts strictly after fold i test period ends."""
    df = _make_feature_df(600)
    splits = walk_forward_expanding(
        df, n_folds=3, min_train_bars=200, val_bars=80, test_bars=80, embargo_bars=5
    )
    result = run_walk_forward(_passive_factory, df, splits)
    fold_results = result.fold_results

    for i in range(len(fold_results) - 1):
        end_i = fold_results[i].split.test_end
        start_next = fold_results[i + 1].split.test_start
        assert start_next > end_i, (
            f"Fold {i+1} test_start ({start_next}) not after fold {i} test_end ({end_i})"
        )


def test_wf_scaler_fit_train_only() -> None:
    """When scale_features=True, scaler statistics come from train data only."""
    df = _make_feature_df(500)
    feature_cols = ["feat_a", "feat_b"]
    splits = walk_forward_expanding(
        df, n_folds=2, min_train_bars=200, val_bars=80, test_bars=80, embargo_bars=5
    )
    result = run_walk_forward(
        _passive_factory,
        df,
        splits,
        feature_cols=feature_cols,
        scale_features=True,
    )

    for fr in result.fold_results:
        assert fr.scaler is not None, "Scaler should be stored when scale_features=True"

        # Extract the train window for this fold
        split = fr.split
        ts = pl.col("ts")
        df_train = df.filter((ts >= split.train_start) & (ts <= split.train_end))

        for col in feature_cols:
            import numpy as _np

            arr = df_train[col].drop_nulls().cast(pl.Float64).to_numpy()
            train_mean = float(_np.nanmean(arr))
            train_std = float(_np.nanstd(arr))

            stored_mean = fr.scaler._mean[col]
            stored_std = fr.scaler._std[col]

            assert abs(stored_mean - train_mean) < 1e-8, (
                f"Scaler mean for {col} ({stored_mean:.6f}) does not match "
                f"train mean ({train_mean:.6f}) — val/test data may have leaked into fit"
            )
            assert abs(stored_std - train_std) < 1e-8, (
                f"Scaler std for {col} ({stored_std:.6f}) does not match "
                f"train std ({train_std:.6f})"
            )


def test_wf_new_model_each_fold() -> None:
    """strategy_factory is called once per fold, producing a distinct object each time."""
    call_log: list[Any] = []

    def counting_factory(
        df_train: pl.DataFrame, df_val: pl.DataFrame, df_test: pl.DataFrame
    ) -> _PassiveStrategy:
        strategy = _PassiveStrategy()
        call_log.append(id(strategy))
        return strategy

    df = _make_feature_df(700)
    splits = walk_forward_expanding(
        df, n_folds=3, min_train_bars=200, val_bars=80, test_bars=80, embargo_bars=5
    )
    run_walk_forward(counting_factory, df, splits)

    assert len(call_log) == 3, f"Expected 3 factory calls, got {len(call_log)}"
    # All strategy instances must be distinct objects
    assert len(set(call_log)) == 3, "Same strategy instance reused across folds"


def test_wf_oos_equity_is_concatenation_of_folds() -> None:
    """OOS equity contains rows from each fold's test window."""
    df = _make_feature_df(500)
    splits = walk_forward_expanding(
        df, n_folds=2, min_train_bars=200, val_bars=80, test_bars=80, embargo_bars=5
    )
    result = run_walk_forward(_passive_factory, df, splits)

    total_rows = sum(
        len(fr.backtest_result.equity_curve) for fr in result.fold_results
    )
    assert len(result.oos_equity) == total_rows


def test_wf_empty_splits_returns_empty_result() -> None:
    """Empty splits list returns a WalkForwardResult with no fold results."""
    df = _make_feature_df(200)
    result = run_walk_forward(_passive_factory, df, splits=[])
    assert result.fold_results == []
    assert result.metrics_per_fold == []


def test_wf_scale_features_requires_feature_cols() -> None:
    """Passing scale_features=True without feature_cols raises ValueError."""
    df = _make_feature_df(400)
    splits = walk_forward_expanding(
        df, n_folds=2, min_train_bars=150, val_bars=60, test_bars=60, embargo_bars=5
    )
    with pytest.raises(ValueError, match="feature_cols"):
        run_walk_forward(_passive_factory, df, splits, scale_features=True)


def test_wf_with_buyhold_strategy() -> None:
    """Walk-forward with BuyHoldStrategy produces finite equity values."""
    df = _make_feature_df(400)
    splits = walk_forward_expanding(
        df, n_folds=2, min_train_bars=150, val_bars=60, test_bars=60, embargo_bars=5
    )

    def bh_factory(
        df_train: pl.DataFrame, df_val: pl.DataFrame, df_test: pl.DataFrame
    ) -> BuyHoldStrategy:
        return BuyHoldStrategy(symbol="BTC/USDT")

    result = run_walk_forward(bh_factory, df, splits, symbol="BTC/USDT")
    for fr in result.fold_results:
        equity = fr.backtest_result.equity_curve["equity"]
        assert (equity >= 0).all(), "Equity went negative in buy-hold fold"
