"""CLI script: generate the V1 baselines HTML comparison report."""

import argparse
import random
from datetime import datetime, timezone

import numpy as np
import polars as pl
from loguru import logger

from src.backtest.engine import BacktestEngine, BacktestResult
from src.backtest.reporting import compare_backtests
from src.backtest.slippage import VolatilityAwareSlippage
from src.config.constants import DEFAULT_SEED, HORIZON_24H
from src.config.costs import DEFAULT_COSTS
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.features.basic import compute_basic_features
from src.labels.direction import label_direction
from src.models.baselines.buyhold import BuyHoldStrategy
from src.models.baselines.lgbm_baseline import FEATURE_COLS, LGBMDirectionBaseline, LGBMStrategy
from src.models.baselines.rules import DonchianBreakout, MovingAverageCross, RSIMeanReversion
from src.validation.splits import split_dataframe, simple_chronological_split

setup_logging()
random.seed(DEFAULT_SEED)
np.random.seed(DEFAULT_SEED)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate V1 baselines report")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--initial-cash", type=float, default=10_000.0)
    p.add_argument("--output", default=str(PATHS.REPORTS / "V1_baselines.html"))
    return p.parse_args()


def _load_df(symbol: str, start_dt: datetime, end_dt: datetime | None) -> pl.DataFrame:
    sym_key = symbol.replace("/", "_")
    parquet = PATHS.DATA_RAW / "binance" / sym_key / "1h.parquet"
    df = pl.read_parquet(parquet).filter(pl.col("ts") >= start_dt)
    if end_dt:
        df = df.filter(pl.col("ts") <= end_dt)
    return df


def _run_engine(
    df: pl.DataFrame, strategy: object, symbol: str, initial_cash: float
) -> BacktestResult:
    engine = BacktestEngine(
        data=df.select(["ts", "open", "high", "low", "close", "volume"]),
        strategy=strategy,
        costs=DEFAULT_COSTS,
        slippage_model=VolatilityAwareSlippage(),
        symbol=symbol,
        initial_cash=initial_cash,
    )
    return engine.run()


def main() -> None:
    args = parse_args()
    start_dt = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = (
        datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if args.end else None
    )

    results: dict[str, BacktestResult] = {}

    for symbol in ["BTC/USDT", "ETH/USDT"]:
        sym_key = symbol.replace("/", "_")
        sym_label = sym_key.split("_")[0]
        parquet = PATHS.DATA_RAW / "binance" / sym_key / "1h.parquet"
        if not parquet.exists():
            logger.warning("No data for {} — skipping", symbol)
            continue

        df = _load_df(symbol, start_dt, end_dt)
        if len(df) < 200:
            logger.warning("Too few bars for {} — skipping", symbol)
            continue

        logger.info("Running baselines for {} ({} bars)", symbol, len(df))

        # Buy & Hold
        results[f"BH_{sym_label}"] = _run_engine(
            df, BuyHoldStrategy(symbol=symbol), symbol, args.initial_cash
        )

        # Donchian
        results[f"Donchian_{sym_label}"] = _run_engine(
            df, DonchianBreakout(symbol=symbol), symbol, args.initial_cash
        )

        # MA Cross
        results[f"MACross_{sym_label}"] = _run_engine(
            df, MovingAverageCross(symbol=symbol), symbol, args.initial_cash
        )

        # RSI
        results[f"RSI_{sym_label}"] = _run_engine(
            df, RSIMeanReversion(symbol=symbol), symbol, args.initial_cash
        )

        # LGBM (chronological split: 70% train, 30% test for report)
        df_feat = compute_basic_features(df)
        df_feat = label_direction(df_feat, horizon_bars=HORIZON_24H, threshold_up=0.0)
        label_col = f"label_dir_h{HORIZON_24H}"

        split = simple_chronological_split(df_feat, train_pct=0.7, val_pct=0.15)
        df_train, _df_val, df_test = split_dataframe(df_feat, split)

        df_train_valid = df_train.filter(
            pl.col(f"label_is_valid_h{HORIZON_24H}") == True
        ).drop_nulls(FEATURE_COLS)

        if len(df_train_valid) > 50:
            model = LGBMDirectionBaseline(symbol=symbol, horizon_bars=HORIZON_24H)
            model.fit(df_train_valid, label_col)

            strategy_lgbm = LGBMStrategy(
                model=model, feature_df=df_test, symbol=symbol
            )
            results[f"LGBM_{sym_label}"] = _run_engine(
                df_test, strategy_lgbm, symbol, args.initial_cash
            )
        else:
            logger.warning("Not enough labelled training data for LGBM {}", symbol)

    if not results:
        logger.error("No results to report — check data availability.")
        return

    output_path = PATHS.REPORTS / "V1_baselines.html"
    compare_backtests(results, output_path)
    logger.info("Report saved to {}", output_path)
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()
