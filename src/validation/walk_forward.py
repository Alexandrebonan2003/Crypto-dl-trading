"""Walk-forward validation orchestrator for time-series models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from loguru import logger

from src.backtest.engine import BacktestEngine, BacktestResult, Strategy
from src.backtest.metrics import PerformanceReport, compute_all
from src.backtest.slippage import VolatilityAwareSlippage
from src.config.constants import DEFAULT_SEED
from src.config.costs import DEFAULT_COSTS, TradingCosts
from src.training.datasets import TemporalScaler
from src.validation.splits import TemporalSplit, split_dataframe

# Factory receives (df_train, df_val, df_test) and returns a ready-to-run Strategy.
# For rule-based strategies: ignore df_train/df_val, build from df_test.
# For ML strategies: train on df_train, precompute predictions on df_test.
StrategyFactory = Callable[[pl.DataFrame, pl.DataFrame, pl.DataFrame], Strategy]

_OHLCV_COLS = ["ts", "open", "high", "low", "close", "volume"]


@dataclass
class WalkForwardFoldResult:
    """Results for a single walk-forward fold.

    Args:
        fold_id: Zero-based fold index.
        split: The temporal split used.
        backtest_result: Raw backtest output.
        metrics: Computed performance report.
        scaler: TemporalScaler fit on train data (None if scaling disabled).
    """

    fold_id: int
    split: TemporalSplit
    backtest_result: BacktestResult
    metrics: PerformanceReport
    scaler: TemporalScaler | None = None


@dataclass
class WalkForwardResult:
    """Aggregated results across all walk-forward folds.

    Args:
        fold_results: Per-fold results in chronological order.
        oos_equity: Concatenated out-of-sample equity curves.
        metrics_per_fold: Performance reports in fold order.
        median_sharpe: Median Sharpe ratio across folds.
        iqr_sharpe: (Q25, Q75) inter-quartile range of Sharpe ratios.
    """

    fold_results: list[WalkForwardFoldResult] = field(default_factory=list)
    oos_equity: pl.DataFrame = field(default_factory=pl.DataFrame)
    metrics_per_fold: list[PerformanceReport] = field(default_factory=list)
    median_sharpe: float = float("nan")
    iqr_sharpe: tuple[float, float] = (float("nan"), float("nan"))


def run_walk_forward(
    strategy_factory: StrategyFactory,
    df: pl.DataFrame,
    splits: list[TemporalSplit],
    feature_cols: list[str] | None = None,
    costs: TradingCosts = DEFAULT_COSTS,
    initial_cash: float = 10_000.0,
    symbol: str = "BTC/USDT",
    ts_col: str = "ts",
    scale_features: bool = False,
    seed: int = DEFAULT_SEED,
) -> WalkForwardResult:
    """Run walk-forward validation over a list of pre-computed splits.

    For each fold:
    1. Split ``df`` into train / val / test using the fold's TemporalSplit.
    2. Optionally fit a TemporalScaler on train, then transform all three splits.
    3. Call ``strategy_factory(df_train, df_val, df_test)`` to obtain a fresh Strategy.
    4. Run BacktestEngine on the test split OHLCV data using the strategy.
    5. Compute PerformanceReport.

    Args:
        strategy_factory: Callable ``(df_train, df_val, df_test) -> Strategy``.
            Receives DataFrames (scaled if ``scale_features=True``). Must return a
            Strategy that implements ``on_bar()``.  Call the factory once per fold
            so each fold gets a fresh model instance.
        df: Feature DataFrame including OHLCV columns and all feature columns.
        splits: Walk-forward splits (from ``walk_forward_expanding`` or similar).
        feature_cols: Feature columns to include in scaler fit/transform.
            Required when ``scale_features=True``.
        costs: Trading cost parameters.
        initial_cash: Starting capital in USD per fold.
        symbol: Asset symbol passed to BacktestEngine for mark-to-market.
        ts_col: Timestamp column name.
        scale_features: If True, fit a TemporalScaler on train data and transform
            train / val / test before passing to the strategy factory.
        seed: Random seed (unused internally, stored in metadata for reproducibility).

    Returns:
        WalkForwardResult with per-fold results, concatenated OOS equity, and summary stats.

    Raises:
        ValueError: If ``scale_features=True`` but ``feature_cols`` is not provided.
    """
    if scale_features and not feature_cols:
        raise ValueError("feature_cols must be provided when scale_features=True")

    np.random.seed(seed)

    fold_results: list[WalkForwardFoldResult] = []

    for split in splits:
        df_train, df_val, df_test = split_dataframe(df, split, ts_col)
        logger.info(
            "Fold {}: train={} val={} test={} bars",
            split.fold_id,
            len(df_train),
            len(df_val),
            len(df_test),
        )

        scaler: TemporalScaler | None = None
        if scale_features and feature_cols:
            scaler = TemporalScaler()
            scaler.fit(df_train, feature_cols)
            df_train = scaler.transform(df_train)
            df_val = scaler.transform(df_val)
            df_test_input = scaler.transform(df_test)
        else:
            df_test_input = df_test

        strategy = strategy_factory(df_train, df_val, df_test_input)

        ohlcv_cols = [c for c in _OHLCV_COLS if c in df_test.columns]
        engine = BacktestEngine(
            data=df_test.select(ohlcv_cols),
            strategy=strategy,
            costs=costs,
            slippage_model=VolatilityAwareSlippage(),
            symbol=symbol,
            initial_cash=initial_cash,
        )
        backtest_result = engine.run()
        metrics = compute_all(backtest_result)

        logger.info(
            "Fold {} done: Sharpe={:.3f} MaxDD={:.1%} Trades={}",
            split.fold_id,
            metrics.sharpe_ratio,
            metrics.max_drawdown,
            metrics.n_trades,
        )

        fold_results.append(
            WalkForwardFoldResult(
                fold_id=split.fold_id,
                split=split,
                backtest_result=backtest_result,
                metrics=metrics,
                scaler=scaler,
            )
        )

    if not fold_results:
        return WalkForwardResult()

    # Concatenate OOS equity curves (each fold's test period)
    # Cast numeric columns to Float64 to prevent Int64/Float64 schema mismatch
    float_cols = ["equity", "cash", "unrealized", "realized"]
    equity_parts = [
        fr.backtest_result.equity_curve.with_columns(
            [pl.col(c).cast(pl.Float64) for c in float_cols
             if c in fr.backtest_result.equity_curve.columns]
        )
        for fr in fold_results
    ]
    oos_equity = pl.concat(equity_parts, how="diagonal")

    metrics_per_fold = [fr.metrics for fr in fold_results]
    sharpe_vals = np.array([m.sharpe_ratio for m in metrics_per_fold], dtype=float)
    finite_sharpes = sharpe_vals[np.isfinite(sharpe_vals)]

    median_sharpe = float(np.median(finite_sharpes)) if len(finite_sharpes) > 0 else float("nan")
    if len(finite_sharpes) >= 4:
        q25 = float(np.percentile(finite_sharpes, 25))
        q75 = float(np.percentile(finite_sharpes, 75))
        iqr_sharpe = (q25, q75)
    else:
        iqr_sharpe = (float("nan"), float("nan"))

    return WalkForwardResult(
        fold_results=fold_results,
        oos_equity=oos_equity,
        metrics_per_fold=metrics_per_fold,
        median_sharpe=median_sharpe,
        iqr_sharpe=iqr_sharpe,
    )
