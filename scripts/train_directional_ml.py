"""Train the V2 directional ML strategy (LGBM primary + MetaLabeler).

Walk-forward expanding, 8 folds per asset.  Labels are generated on the fly
using triple_barrier_cost_aware (horizon=5 D1 bars, tp×2.5, sl×1.5).

Usage:
    uv run python scripts/train_directional_ml.py
    uv run python scripts/train_directional_ml.py --symbols BTC/USDT ETH/USDT
    uv run python scripts/train_directional_ml.py --no-meta
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger
from sklearn.metrics import roc_auc_score

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.cost_model import D1_DIRECTIONAL_COSTS
from src.backtest.engine import BacktestEngine
from src.backtest.metrics import compute_all
from src.backtest.slippage import VolatilityAwareSlippage
from src.config.constants import DEFAULT_SEED
from src.config.costs import DEFAULT_COSTS
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.labels.triple_barrier_cost_aware import (
    label_distribution_summary,
    label_triple_barrier_cost_aware,
)
from src.models.directional_lgbm.classifier import DirectionalLGBM, get_feature_cols
from src.models.meta_labeling.meta import (
    MetaLabeler,
    build_meta_features,
    generate_meta_labels,
)
from src.strategies.directional_ml.strategy import DirectionalMLStrategy
from src.tracking.mlflow_utils import mlflow_run
from src.validation.splits import walk_forward_expanding

# ── constants ────────────────────────────────────────────────────────────────
SYMBOLS_DEFAULT = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "AVAX/USDT"]
LABEL_COL = "label_tb_cost_h5"
HORIZON_BARS = 5        # D1 bars
TP_MULT = 2.5
SL_MULT = 1.5
N_FOLDS = 8
MIN_TRAIN_BARS = 365    # ~1 year minimum
VAL_BARS = 90           # ~3 months
TEST_BARS = 90          # ~3 months
EMBARGO_BARS = 5        # 5-day embargo
COST_BPS = 20.0         # round-trip bps for meta-labels

_OHLCV_COLS = ["date", "open", "high", "low", "close", "volume"]


def load_feature_store(symbol: str) -> pl.DataFrame:
    """Load V2 feature store parquet for a symbol.

    Args:
        symbol: Trading pair (e.g. 'BTC/USDT').

    Returns:
        Feature store DataFrame with date column.

    Raises:
        FileNotFoundError: If parquet does not exist.
    """
    sym_key = symbol.replace("/", "_")
    path = PATHS.DATA_PROCESSED / "feature_store" / f"symbol={sym_key}" / "features_v2.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Feature store not found: {path}")
    df = pl.read_parquet(path)
    # Ensure ts column exists for splits
    if "ts" not in df.columns and "date" in df.columns:
        df = df.with_columns(
            pl.col("date").cast(pl.Datetime("us", "UTC")).alias("ts")
        )
    return df.sort("date")


def add_labels(df: pl.DataFrame) -> pl.DataFrame:
    """Generate triple-barrier cost-aware labels if absent.

    Args:
        df: Feature store DataFrame with OHLCV columns.

    Returns:
        DataFrame with label column added.
    """
    if LABEL_COL in df.columns:
        return df
    logger.info("Generating triple-barrier labels (horizon={} D1 bars)...", HORIZON_BARS)
    df = label_triple_barrier_cost_aware(
        df,
        horizon_bars=HORIZON_BARS,
        tp_mult=TP_MULT,
        sl_mult=SL_MULT,
        config=D1_DIRECTIONAL_COSTS,
        volatility_col="atr_14",
        close_col="close",
    )
    dist = label_distribution_summary(df, LABEL_COL)
    logger.info("Label distribution: {}", dist)
    return df


def run_walk_forward_for_symbol(
    symbol: str,
    df: pl.DataFrame,
    feature_cols: list[str],
    use_meta: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Run 8-fold expanding walk-forward for one symbol.

    Args:
        symbol: Trading pair string.
        df: Feature store DataFrame with labels.
        feature_cols: Feature columns to use.
        use_meta: Whether to apply the meta-labeler filter.
        seed: Random seed.

    Returns:
        Dict with per-fold metrics and aggregated statistics.
    """
    np.random.seed(seed)

    # Use ts column for splits
    ts_col = "ts" if "ts" in df.columns else "date"
    splits = walk_forward_expanding(
        df,
        n_folds=N_FOLDS,
        min_train_bars=MIN_TRAIN_BARS,
        val_bars=VAL_BARS,
        test_bars=TEST_BARS,
        embargo_bars=EMBARGO_BARS,
        ts_col=ts_col,
    )

    if not splits:
        logger.warning("No valid splits for {} (insufficient data)", symbol)
        return {}

    fold_metrics = []

    for split in splits:
        # ── split ─────────────────────────────────────────────────────────────
        ts_s = df[ts_col]
        df_train = df.filter(
            (ts_s >= pl.lit(split.train_start)) & (ts_s <= pl.lit(split.train_end))
        )
        df_val = df.filter(
            (ts_s >= pl.lit(split.val_start)) & (ts_s <= pl.lit(split.val_end))
        )
        df_test = df.filter(
            (ts_s >= pl.lit(split.test_start)) & (ts_s <= pl.lit(split.test_end))
        )

        if len(df_train) < 60 or len(df_val) < 20 or len(df_test) < 20:
            logger.warning("Fold {} skipped (too few bars)", split.fold_id)
            continue

        # ── labels ────────────────────────────────────────────────────────────
        y_train = df_train[LABEL_COL].drop_nulls()

        if len(y_train) == 0 or len(np.unique(y_train.to_numpy())) < 2:
            logger.warning("Fold {} skipped (degenerate labels)", split.fold_id)
            continue

        # Align X to non-null labels
        mask_train = df_train[LABEL_COL].is_not_null()
        mask_val = df_val[LABEL_COL].is_not_null()
        df_train_aligned = df_train.filter(mask_train)
        df_val_aligned = df_val.filter(mask_val)

        # ── primary LGBM ───────────────────────────────────────────────────────
        primary = DirectionalLGBM(abstention_threshold=0.35, n_estimators=300)
        primary.fit(
            df_train_aligned,
            df_train_aligned[LABEL_COL],
            df_val_aligned,
            df_val_aligned[LABEL_COL],
            feature_cols=feature_cols,
        )

        # Predict on val (for meta-labeler training) and test
        val_primary_out = primary.predict_with_abstention(df_val_aligned)
        test_primary_out = primary.predict_with_abstention(df_test)

        # AUC on val (binary: long_edge vs rest)
        val_proba = primary.predict_proba(df_val_aligned)
        y_val_binary = (df_val_aligned[LABEL_COL] == 1).cast(pl.Int8)
        try:
            auc_primary = float(roc_auc_score(
                y_val_binary.to_numpy(), val_proba[:, 2]
            ))
        except ValueError:
            auc_primary = float("nan")

        # ── meta-labeler ───────────────────────────────────────────────────────
        final_signals_test = test_primary_out["signal"].clone()
        # meta_prob_test retained for future reporting; not used in backtest

        if use_meta:
            # Realized return = forward close-to-close log return over HORIZON_BARS
            realized_val = (
                df_val_aligned["close"].shift(-HORIZON_BARS)
                / df_val_aligned["close"]
            ).log().fill_null(0.0)

            y_meta_val = generate_meta_labels(
                val_primary_out,
                realized_val.fill_null(0.0),
                transaction_cost_bps=COST_BPS,
            )

            # Only train on non-zero primary signals
            mask_nonzero_val = val_primary_out["signal"] != 0
            n_nonzero = int(mask_nonzero_val.sum())

            if n_nonzero >= 20:
                df_meta_val_full = build_meta_features(
                    df_val_aligned, val_primary_out, feature_cols
                )
                df_meta_train_meta = df_meta_val_full.filter(mask_nonzero_val)
                y_meta_train_meta = y_meta_val.filter(mask_nonzero_val)

                # Meta-labeler val = take last 30% of val as meta-val
                n_meta = len(df_meta_train_meta)
                split_idx = max(1, int(n_meta * 0.7))
                df_meta_tr = df_meta_train_meta[:split_idx]
                y_meta_tr = y_meta_train_meta[:split_idx]
                df_meta_v = df_meta_train_meta[split_idx:]
                y_meta_v = y_meta_train_meta[split_idx:]

                meta_model = MetaLabeler(meta_threshold=0.45, n_estimators=150)
                if len(df_meta_v) >= 5 and len(np.unique(y_meta_tr.to_numpy())) >= 2:
                    meta_model.fit(df_meta_tr, y_meta_tr, df_meta_v, y_meta_v)

                    # Apply to test
                    df_meta_test = build_meta_features(
                        df_test, test_primary_out, feature_cols
                    )
                    meta_result = meta_model.predict_filter(test_primary_out, df_meta_test)
                    final_signals_test = meta_result["final_signal"]

        # ── backtest on test ───────────────────────────────────────────────────
        df_signals_test = df_test.with_columns(
            final_signals_test.alias("final_signal")
        )
        strategy = DirectionalMLStrategy(
            df_signals=df_signals_test,
            symbol=symbol,
            use_meta=use_meta,
        )

        ohlcv_test = df_test.select(
            [c for c in ["ts", "date", "open", "high", "low", "close", "volume"]
             if c in df_test.columns]
        )
        # BacktestEngine requires 'ts' column
        if "ts" not in ohlcv_test.columns:
            ohlcv_test = ohlcv_test.with_columns(
                pl.col("date").cast(pl.Datetime("us", "UTC")).alias("ts")
            )

        engine = BacktestEngine(
            data=ohlcv_test,
            strategy=strategy,
            costs=DEFAULT_COSTS,
            slippage_model=VolatilityAwareSlippage(),
            symbol=symbol,
            initial_cash=10_000.0,
        )
        bt_result = engine.run()
        metrics = compute_all(bt_result)

        # ── compute signal stats ───────────────────────────────────────────────
        sig_arr = final_signals_test.to_numpy()
        n_long = int((sig_arr == 1).sum())
        n_short = int((sig_arr == -1).sum())
        n_flat = int((sig_arr == 0).sum())
        n_test_days = len(df_test)
        test_years = n_test_days / 365.25
        trades_per_year = metrics.n_trades / max(test_years, 0.01)

        # Hit rate: fraction of non-zero signals that led to profitable trades
        if len(bt_result.trades) > 0:
            closed = [t for t in bt_result.trades if t.exit_fill is not None]
            hit_rate = sum(1 for t in closed if t.pnl_net > 0) / max(len(closed), 1)
        else:
            hit_rate = float("nan")

        fold_result = {
            "fold_id": split.fold_id,
            "test_start": str(split.test_start)[:10],
            "test_end": str(split.test_end)[:10],
            "n_train": len(df_train),
            "n_test": n_test_days,
            "sharpe": metrics.sharpe_ratio,
            "sortino": metrics.sortino_ratio,
            "max_dd": metrics.max_drawdown,
            "total_return": metrics.total_return,
            "calmar": metrics.calmar_ratio,
            "n_trades": metrics.n_trades,
            "trades_per_year": trades_per_year,
            "hit_rate": hit_rate,
            "n_long_signals": n_long,
            "n_short_signals": n_short,
            "n_flat_signals": n_flat,
            "auc_primary_val": auc_primary,
        }

        logger.info(
            "Fold {:d}: Sharpe={:.3f} MaxDD={:.1%} Trades/yr={:.0f} HitRate={:.1%} AUC={:.3f}",
            split.fold_id,
            metrics.sharpe_ratio,
            metrics.max_drawdown,
            trades_per_year,
            hit_rate if not np.isnan(hit_rate) else 0.0,
            auc_primary if not np.isnan(auc_primary) else 0.0,
        )
        fold_metrics.append(fold_result)

    if not fold_metrics:
        return {}

    sharpes = [f["sharpe"] for f in fold_metrics if np.isfinite(f["sharpe"])]
    median_sharpe = float(np.median(sharpes)) if sharpes else float("nan")
    iqr_sharpe = (
        (float(np.percentile(sharpes, 25)), float(np.percentile(sharpes, 75)))
        if len(sharpes) >= 4 else (float("nan"), float("nan"))
    )

    return {
        "symbol": symbol,
        "fold_metrics": fold_metrics,
        "median_sharpe": median_sharpe,
        "iqr_sharpe": iqr_sharpe,
        "mean_trades_per_year": float(np.mean([f["trades_per_year"] for f in fold_metrics])),
        "mean_hit_rate": float(np.nanmean([f["hit_rate"] for f in fold_metrics])),
        "mean_auc": float(np.nanmean([f["auc_primary_val"] for f in fold_metrics])),
        "mean_max_dd": float(np.mean([f["max_dd"] for f in fold_metrics])),
        "feature_cols": feature_cols,
    }


def main() -> None:
    """Entry point for directional ML walk-forward training."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Train V2 directional ML strategy")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS_DEFAULT)
    parser.add_argument("--no-meta", action="store_true", help="Disable meta-labeler")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    use_meta = not args.no_meta
    all_results: dict[str, dict] = {}

    with mlflow_run(
        experiment_name="V2_P3a_directional_ml",
        run_name=f"wf8_meta={'on' if use_meta else 'off'}_"
        f"{datetime.utcnow().strftime('%Y%m%d_%H%M')}",
        tags={"use_meta": str(use_meta), "n_folds": str(N_FOLDS)},
    ):
        import mlflow

        mlflow.log_params(
            {
                "n_folds": N_FOLDS,
                "horizon_bars": HORIZON_BARS,
                "tp_mult": TP_MULT,
                "sl_mult": SL_MULT,
                "use_meta": use_meta,
                "min_train_bars": MIN_TRAIN_BARS,
                "embargo_bars": EMBARGO_BARS,
                "seed": args.seed,
            }
        )

        for sym in args.symbols:
            logger.info("=" * 60)
            logger.info("Processing {}", sym)
            try:
                df = load_feature_store(sym)
            except FileNotFoundError as e:
                logger.warning("{}", e)
                continue

            df = add_labels(df)
            feature_cols = get_feature_cols(df, exclude_oi_lsr=True)
            logger.info("{} features selected (OI/LSR excluded)", len(feature_cols))

            result = run_walk_forward_for_symbol(
                sym, df, feature_cols, use_meta=use_meta, seed=args.seed
            )
            if not result:
                logger.warning("No results for {}", sym)
                continue

            all_results[sym] = result

            # Log per-symbol summary
            sym_tag = sym.replace("/", "_")
            mlflow.log_metrics(
                {
                    f"{sym_tag}_median_sharpe": result["median_sharpe"],
                    f"{sym_tag}_mean_trades_per_year": result["mean_trades_per_year"],
                    f"{sym_tag}_mean_hit_rate": result["mean_hit_rate"],
                    f"{sym_tag}_mean_auc": result["mean_auc"],
                    f"{sym_tag}_mean_max_dd": result["mean_max_dd"],
                }
            )

            logger.info(
                "{}: median_sharpe={:.3f} trades/yr={:.0f} hit_rate={:.1%} AUC={:.3f} MaxDD={:.1%}",
                sym,
                result["median_sharpe"],
                result["mean_trades_per_year"],
                result["mean_hit_rate"],
                result["mean_auc"],
                result["mean_max_dd"],
            )

    # ── print summary table ────────────────────────────────────────────────────
    logger.info("\n{'='*70}")
    logger.info("SUMMARY — V2-P3a Walk-Forward 8 folds (meta={})", use_meta)
    logger.info("{:<12} {:>8} {:>12} {:>10} {:>8} {:>8}", "Symbol", "SharpeM", "Trades/yr", "HitRate", "AUC", "MaxDD")  # noqa: E501
    gate_check: list[bool] = []
    for sym, r in all_results.items():
        ok = r["median_sharpe"] > 0.8 and 30 <= r["mean_trades_per_year"] <= 200
        gate_check.append(ok)
        logger.info(
            "{:<12} {:>8.3f} {:>12.0f} {:>10.1%} {:>8.3f} {:>8.1%} {}",
            sym,
            r["median_sharpe"],
            r["mean_trades_per_year"],
            r["mean_hit_rate"],
            r["mean_auc"],
            r["mean_max_dd"],
            "✓" if ok else "✗",
        )

    btc_ok = "BTC/USDT" in all_results and all_results["BTC/USDT"]["median_sharpe"] > 0.8
    eth_ok = "ETH/USDT" in all_results and all_results["ETH/USDT"]["median_sharpe"] > 0.8
    gate_passed = btc_ok and eth_ok
    gate_status = "PASSED ✓" if gate_passed else "NOT PASSED ✗"
    logger.info("Gate V2-P3a (BTC+ETH Sharpe > 0.8): {}", gate_status)

    # Save results for report generation
    import json as _json
    results_path = PATHS.REPORTS / "v2_p3a_results.json"
    with open(results_path, "w") as f:
        _json.dump(
            {k: {kk: vv for kk, vv in v.items() if kk != "feature_cols"}
             for k, v in all_results.items()},
            f,
            indent=2,
            default=str,
        )
    logger.info("Results saved to {}", results_path)


if __name__ == "__main__":
    main()
