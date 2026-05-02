"""CLI script: run Buy & Hold baseline for BTC and ETH."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from src.backtest.engine import BacktestEngine
from src.backtest.metrics import compute_all
from src.backtest.slippage import VolatilityAwareSlippage
from src.config.constants import DEFAULT_SEED, Symbol
from src.config.costs import DEFAULT_COSTS
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.models.baselines.buyhold import BuyHoldStrategy
from src.tracking.mlflow_utils import log_dict_as_params, mlflow_run

import random
import numpy as np

setup_logging()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Buy & Hold baseline")
    p.add_argument("--symbol", default="BTC/USDT,ETH/USDT", help="Comma-separated symbols")
    p.add_argument("--start", default="2021-01-01", help="Start date YYYY-MM-DD")
    p.add_argument("--end", default=None, help="End date YYYY-MM-DD (default: latest)")
    p.add_argument("--initial-cash", type=float, default=10_000.0)
    return p.parse_args()


def run_buyhold(symbol: str, df: pl.DataFrame, initial_cash: float) -> dict:
    random.seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)

    strategy = BuyHoldStrategy(symbol=symbol)
    engine = BacktestEngine(
        data=df,
        strategy=strategy,
        costs=DEFAULT_COSTS,
        slippage_model=VolatilityAwareSlippage(),
        symbol=symbol,
        initial_cash=initial_cash,
    )
    result = engine.run()
    report = compute_all(result)

    return {
        "symbol": symbol,
        "total_return": report.total_return,
        "cagr": report.cagr,
        "sharpe": report.sharpe_ratio,
        "sortino": report.sortino_ratio,
        "max_drawdown": report.max_drawdown,
        "calmar": report.calmar_ratio,
        "n_trades": report.n_trades,
        "equity_curve": result.equity_curve,
        "result": result,
    }


def main() -> None:
    args = parse_args()
    symbols = [s.strip() for s in args.symbol.split(",")]

    start_dt = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = (
        datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if args.end else None
    )

    with mlflow_run(experiment_name="V1_baselines", run_name="buyhold"):
        log_dict_as_params({"initial_cash": args.initial_cash, "symbols": args.symbol})

        for symbol in symbols:
            sym_key = symbol.replace("/", "_")
            parquet = PATHS.DATA_RAW / "binance" / sym_key / "1h.parquet"
            if not parquet.exists():
                print(f"[WARN] No data for {symbol} at {parquet}")
                continue

            df = pl.read_parquet(parquet)
            df = df.filter(pl.col("ts") >= start_dt)
            if end_dt:
                df = df.filter(pl.col("ts") <= end_dt)

            if len(df) == 0:
                print(f"[WARN] Empty DataFrame for {symbol}")
                continue

            metrics = run_buyhold(symbol, df, args.initial_cash)
            print(
                f"{symbol}: TR={metrics['total_return']:.1%}  "
                f"CAGR={metrics['cagr']:.1%}  "
                f"Sharpe={metrics['sharpe']:.2f}  "
                f"MaxDD={metrics['max_drawdown']:.1%}"
            )

            import mlflow
            mlflow.log_metrics({
                f"{sym_key}_total_return": metrics["total_return"],
                f"{sym_key}_cagr": metrics["cagr"],
                f"{sym_key}_sharpe": metrics["sharpe"],
                f"{sym_key}_max_drawdown": metrics["max_drawdown"],
            })


if __name__ == "__main__":
    main()
