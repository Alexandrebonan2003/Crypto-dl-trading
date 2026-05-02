"""Walk-forward validation CLI for all V1 strategies on BTC/USDT and ETH/USDT.

Runs walk-forward expanding validation using BuyHold and LightGBM strategies,
logs metrics per fold to MLflow, and prints a summary table.

Usage:
    uv run python scripts/walk_forward_final.py
    uv run python scripts/walk_forward_final.py --symbols BTC/USDT --n-folds 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from src.config.constants import DEFAULT_SEED, HORIZON_24H
from src.config.costs import DEFAULT_COSTS
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.features.basic import compute_basic_features
from src.labels.direction import label_direction
from src.models.baselines.buyhold import BuyHoldStrategy
from src.models.baselines.lgbm_baseline import FEATURE_COLS, LGBMDirectionBaseline, LGBMStrategy
from src.tracking.mlflow_utils import log_dict_as_params, mlflow_run
from src.validation.splits import walk_forward_expanding
from src.validation.walk_forward import StrategyFactory, WalkForwardResult, run_walk_forward

setup_logging()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Walk-forward final validation")
    p.add_argument(
        "--symbols",
        default="BTC/USDT,ETH/USDT",
        help="Comma-separated symbols (default: BTC/USDT,ETH/USDT)",
    )
    p.add_argument("--exchange", default="binance")
    p.add_argument("--timeframe", default="1h")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--initial-cash", type=float, default=10_000.0)
    return p.parse_args()


def _raw_path(exchange: str, symbol: str, timeframe: str) -> Path:
    sym_key = symbol.replace("/", "_")
    return PATHS.DATA_RAW / exchange / sym_key / f"{timeframe}.parquet"


def _make_lgbm_factory(
    symbol: str,
    label_col: str,
    horizon: int,
) -> StrategyFactory:
    """Return a factory that trains LGBM on df_train and returns an LGBMStrategy."""

    def factory(
        df_train: pl.DataFrame, df_val: pl.DataFrame, df_test: pl.DataFrame
    ) -> LGBMStrategy:
        valid_col = f"label_is_valid_h{horizon}"
        df_train_valid = df_train
        if valid_col in df_train.columns:
            df_train_valid = df_train.filter(pl.col(valid_col) == True)  # noqa: E712
        df_train_valid = df_train_valid.drop_nulls(FEATURE_COLS)

        model = LGBMDirectionBaseline(symbol=symbol, horizon_bars=horizon)
        model.fit(df_train_valid, label_col)

        return LGBMStrategy(model=model, feature_df=df_test, symbol=symbol)

    return factory


def _bh_factory(symbol: str) -> StrategyFactory:
    """Return a factory that creates a fresh BuyHoldStrategy."""

    def factory(
        df_train: pl.DataFrame, df_val: pl.DataFrame, df_test: pl.DataFrame
    ) -> BuyHoldStrategy:
        return BuyHoldStrategy(symbol=symbol)

    return factory


def _log_fold_metrics(result: WalkForwardResult, strategy_name: str) -> None:
    """Log per-fold metrics to MLflow and print a summary."""
    import mlflow

    sharpes = [m.sharpe_ratio for m in result.metrics_per_fold]
    max_dds = [m.max_drawdown for m in result.metrics_per_fold]
    n_trades = [m.n_trades for m in result.metrics_per_fold]

    for i, (s, d, t) in enumerate(zip(sharpes, max_dds, n_trades, strict=True)):
        mlflow.log_metrics(
            {
                f"{strategy_name}_fold{i}_sharpe": s,
                f"{strategy_name}_fold{i}_maxdd": d,
                f"{strategy_name}_fold{i}_trades": float(t),
            }
        )

    finite = [s for s in sharpes if np.isfinite(s)]
    median_s = float(np.median(finite)) if finite else float("nan")
    mlflow.log_metrics(
        {
            f"{strategy_name}_median_sharpe": median_s,
            f"{strategy_name}_n_folds": float(len(result.fold_results)),
        }
    )
    logger.info(
        "{}: median_sharpe={:.3f}  folds={}",
        strategy_name,
        median_s,
        len(result.fold_results),
    )


def run_symbol(
    symbol: str,
    exchange: str,
    timeframe: str,
    n_folds: int,
    initial_cash: float,
) -> dict[str, WalkForwardResult]:
    """Run all strategies on a single symbol, return name → WalkForwardResult."""
    raw = _raw_path(exchange, symbol, timeframe)
    if not raw.exists():
        logger.error("Raw OHLCV not found for {} at {}. Run 'make dataset' first.", symbol, raw)
        sys.exit(1)

    df_raw = pl.read_parquet(raw)
    df_feat = compute_basic_features(df_raw)
    df_feat = label_direction(df_feat, horizon_bars=HORIZON_24H, threshold_up=0.0)
    label_col = f"label_dir_h{HORIZON_24H}"

    splits = walk_forward_expanding(df_feat, n_folds=n_folds)
    if not splits:
        logger.error("Could not generate any folds for {} — not enough data.", symbol)
        sys.exit(1)

    results: dict[str, WalkForwardResult] = {}

    results["buyhold"] = run_walk_forward(
        _bh_factory(symbol),
        df_feat,
        splits,
        symbol=symbol,
        costs=DEFAULT_COSTS,
        initial_cash=initial_cash,
    )

    results["lgbm"] = run_walk_forward(
        _make_lgbm_factory(symbol, label_col, HORIZON_24H),
        df_feat,
        splits,
        symbol=symbol,
        costs=DEFAULT_COSTS,
        initial_cash=initial_cash,
    )

    return results


def main() -> None:
    import random

    import mlflow

    args = parse_args()
    random.seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)

    symbols = [s.strip() for s in args.symbols.split(",")]

    with mlflow_run(experiment_name="V1_walk_forward", run_name="wf_final"):
        log_dict_as_params(
            {
                "symbols": args.symbols,
                "n_folds": args.n_folds,
                "initial_cash": args.initial_cash,
            }
        )

        all_summaries: list[dict] = []

        for symbol in symbols:
            sym_key = symbol.replace("/", "_")
            logger.info("=== Walk-forward for {} ===", symbol)
            results = run_symbol(
                symbol,
                args.exchange,
                args.timeframe,
                args.n_folds,
                args.initial_cash,
            )

            for strat_name, wf_result in results.items():
                run_name = f"{sym_key}_{strat_name}"
                _log_fold_metrics(wf_result, run_name)

                sharpes = [m.sharpe_ratio for m in wf_result.metrics_per_fold]
                finite = [s for s in sharpes if np.isfinite(s)]
                all_summaries.append(
                    {
                        "symbol": symbol,
                        "strategy": strat_name,
                        "folds": len(wf_result.fold_results),
                        "median_sharpe": float(np.median(finite)) if finite else float("nan"),
                        "iqr_q25": wf_result.iqr_sharpe[0],
                        "iqr_q75": wf_result.iqr_sharpe[1],
                    }
                )

        # Summary
        print("\n" + "=" * 70)
        print("Walk-forward final results")
        print("=" * 70)
        print(f"{'Symbol':12s} {'Strategy':10s} {'Folds':6s} {'Median Sharpe':>14s}  IQR")
        print("-" * 70)
        for row in all_summaries:
            iqr = f"[{row['iqr_q25']:.2f}, {row['iqr_q75']:.2f}]"
            print(
                f"{row['symbol']:12s} {row['strategy']:10s} {row['folds']:6d} "
                f"{row['median_sharpe']:>14.3f}  {iqr}"
            )
        print("=" * 70)

        mlflow.log_metric("n_symbols", float(len(symbols)))


if __name__ == "__main__":
    main()
