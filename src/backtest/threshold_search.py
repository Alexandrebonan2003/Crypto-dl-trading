"""Grid search for optimal decision thresholds using validation data only."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl
from loguru import logger

from src.backtest.engine import BacktestEngine, Strategy
from src.backtest.metrics import compute_all
from src.backtest.slippage import VolatilityAwareSlippage
from src.config.costs import DEFAULT_COSTS


@dataclass
class ThresholdResult:
    """Backtest metrics for a single threshold configuration."""

    threshold_long: float
    threshold_short: float
    sharpe: float
    max_dd: float
    n_trades: int
    total_return: float


def search_thresholds(
    make_strategy: Callable[[float, float], Strategy],
    df_price: pl.DataFrame,
    initial_cash: float = 10_000.0,
    threshold_grid: list[float] | None = None,
) -> list[ThresholdResult]:
    """Grid search for the optimal threshold pair on a price DataFrame.

    The caller provides a factory that creates a strategy for a given
    (threshold_long, threshold_short) pair. Always call this with validation
    data — never with test data — to avoid overfitting threshold selection.

    threshold_short is set symmetrically as ``1 - threshold_long``.

    Args:
        make_strategy: Callable[[threshold_long, threshold_short], Strategy].
            Should create a fresh strategy for each threshold pair.
        df_price: OHLCV DataFrame covering the evaluation period.
        initial_cash: Starting cash for each backtest run.
        threshold_grid: List of ``threshold_long`` values. Defaults to
            [0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65].

    Returns:
        List of ThresholdResult sorted by Sharpe descending.
    """
    if threshold_grid is None:
        threshold_grid = [0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65]

    slippage = VolatilityAwareSlippage()
    results: list[ThresholdResult] = []

    for tl in threshold_grid:
        ts = 1.0 - tl
        strat = make_strategy(tl, ts)
        engine = BacktestEngine(
            data=df_price,
            strategy=strat,
            costs=DEFAULT_COSTS,
            slippage_model=slippage,
            initial_cash=initial_cash,
        )
        bt_result = engine.run()
        metrics = compute_all(bt_result)
        results.append(
            ThresholdResult(
                threshold_long=tl,
                threshold_short=ts,
                sharpe=metrics.sharpe_ratio,
                max_dd=metrics.max_drawdown,
                n_trades=metrics.n_trades,
                total_return=metrics.total_return,
            )
        )
        logger.debug(
            "Threshold {:.2f}/{:.2f}: Sharpe={:.3f} MaxDD={:.1%} Trades={}",
            tl,
            ts,
            metrics.sharpe_ratio,
            metrics.max_drawdown,
            metrics.n_trades,
        )

    return sorted(results, key=lambda r: r.sharpe, reverse=True)
