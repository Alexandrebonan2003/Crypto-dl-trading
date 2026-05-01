"""Demo script: Buy & Hold equity curve with MLflow logging.

Usage:
    uv run python scripts/demo_buyhold.py
    uv run python scripts/demo_buyhold.py --symbol BTC/USDT --initial-cash 10000
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from loguru import logger

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.tracking.mlflow_utils import log_dict_as_params, mlflow_run


def compute_equity(close: pl.Series, initial_cash: float = 1.0) -> pl.Series:
    """Compute buy-and-hold equity normalised to initial_cash.

    Args:
        close: Series of close prices (chronological order).
        initial_cash: Starting capital in USD.

    Returns:
        Series of portfolio equity values.
    """
    close_arr = close.to_numpy()
    equity = initial_cash * (close_arr / close_arr[0])
    return pl.Series("equity", equity)


def compute_max_drawdown(equity: pl.Series) -> float:
    """Compute maximum drawdown as a fraction.

    Args:
        equity: Portfolio equity series.

    Returns:
        Maximum drawdown value (0-1, negative means loss).
    """
    arr = equity.to_numpy()
    peak = np.maximum.accumulate(arr)
    drawdown = (arr - peak) / peak
    return float(drawdown.min())


def find_parquet(symbol: str, timeframe: str, exchange: str) -> Path:
    """Locate the parquet file for the given symbol/timeframe."""
    safe_symbol = symbol.replace("/", "_")
    path = PATHS.DATA_RAW / exchange / safe_symbol / f"{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Parquet not found: {path}\nRun `make dataset-demo` first."
        )
    return path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Buy & Hold demo with MLflow logging.")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--initial-cash", type=float, default=1.0)
    args = parser.parse_args()

    parquet_path = find_parquet(args.symbol, args.timeframe, args.exchange)
    df = pl.read_parquet(parquet_path)
    logger.info("Loaded {} bars from {}", len(df), parquet_path)

    equity = compute_equity(df["close"], initial_cash=args.initial_cash)
    total_ret = float(equity[-1] / equity[0] - 1)
    max_dd = compute_max_drawdown(equity)
    n_bars = len(df)

    PATHS.REPORTS.mkdir(parents=True, exist_ok=True)
    png_path = PATHS.REPORTS / "V1_demo_buyhold.png"

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ts = df["ts"].to_list()

    axes[0].plot(ts, equity.to_list(), color="steelblue", linewidth=1.2)
    axes[0].set_title(f"Buy & Hold — {args.symbol} {args.timeframe}")
    axes[0].set_ylabel(f"Equity (USD, start={args.initial_cash})")

    eq_arr = equity.to_numpy()
    peak = np.maximum.accumulate(eq_arr)
    dd = (eq_arr - peak) / peak
    axes[1].fill_between(ts, dd * 100, 0, color="crimson", alpha=0.5)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")

    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    logger.info("Equity chart saved → {}", png_path)

    with mlflow_run("V1_demo", run_name=f"buyhold_{args.symbol.replace('/', '_')}") as run:
        log_dict_as_params({
            "symbol": args.symbol,
            "timeframe": args.timeframe,
            "exchange": args.exchange,
            "n_bars": n_bars,
            "initial_cash": args.initial_cash,
        })
        import mlflow
        mlflow.log_metrics({
            "total_return_pct": round(total_ret * 100, 4),
            "max_drawdown_pct": round(max_dd * 100, 4),
            "n_bars": n_bars,
        })
        mlflow.log_artifact(str(png_path))
        logger.info(
            "MLflow run {} | total_return={:.1f}% | max_dd={:.1f}%",
            run.info.run_id, total_ret * 100, max_dd * 100,
        )

    print(f"\nResults for {args.symbol} ({n_bars} bars):")
    print(f"  Total return : {total_ret*100:+.1f}%")
    print(f"  Max drawdown : {max_dd*100:.1f}%")
    print(f"  Chart        : {png_path}")


if __name__ == "__main__":
    main()
