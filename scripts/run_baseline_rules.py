"""CLI script: run rule-based baselines (Donchian, MA Cross, RSI) for BTC and ETH."""

import argparse
from datetime import datetime, timezone

import polars as pl

from src.backtest.engine import BacktestEngine
from src.backtest.metrics import compute_all
from src.backtest.slippage import VolatilityAwareSlippage
from src.config.constants import DEFAULT_SEED
from src.config.costs import DEFAULT_COSTS
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.models.baselines.rules import DonchianBreakout, MovingAverageCross, RSIMeanReversion
from src.tracking.mlflow_utils import log_dict_as_params, mlflow_run

import random
import numpy as np

setup_logging()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run rule-based baselines")
    p.add_argument("--symbol", default="BTC/USDT,ETH/USDT")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--initial-cash", type=float, default=10_000.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    symbols = [s.strip() for s in args.symbol.split(",")]
    start_dt = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = (
        datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if args.end else None
    )

    random.seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)

    with mlflow_run(experiment_name="V1_baselines", run_name="rules"):
        log_dict_as_params({"initial_cash": args.initial_cash, "symbols": args.symbol})

        import mlflow
        for symbol in symbols:
            sym_key = symbol.replace("/", "_")
            parquet = PATHS.DATA_RAW / "binance" / sym_key / "1h.parquet"
            if not parquet.exists():
                print(f"[WARN] No data for {symbol}")
                continue

            df = pl.read_parquet(parquet).filter(pl.col("ts") >= start_dt)
            if end_dt:
                df = df.filter(pl.col("ts") <= end_dt)

            strategies = {
                f"{sym_key}_donchian": DonchianBreakout(symbol=symbol),
                f"{sym_key}_macross": MovingAverageCross(symbol=symbol),
                f"{sym_key}_rsi": RSIMeanReversion(symbol=symbol),
            }

            for name, strategy in strategies.items():
                engine = BacktestEngine(
                    data=df, strategy=strategy, costs=DEFAULT_COSTS,
                    slippage_model=VolatilityAwareSlippage(),
                    symbol=symbol, initial_cash=args.initial_cash,
                )
                result = engine.run()
                report = compute_all(result)
                print(
                    f"{name}: TR={report.total_return:.1%}  "
                    f"Sharpe={report.sharpe_ratio:.2f}  "
                    f"MaxDD={report.max_drawdown:.1%}  "
                    f"Trades={report.n_trades}"
                )
                mlflow.log_metrics({
                    f"{name}_sharpe": report.sharpe_ratio,
                    f"{name}_total_return": report.total_return,
                    f"{name}_max_drawdown": report.max_drawdown,
                })


if __name__ == "__main__":
    main()
