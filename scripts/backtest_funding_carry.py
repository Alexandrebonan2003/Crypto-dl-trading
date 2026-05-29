"""V2-P3c — Funding carry walk-forward backtest.

Runs 8-fold expanding walk-forward on BTC/USDT and ETH/USDT.
Strategy: short perp + long spot, entry when funding_zscore_30d > 1.0
and funding_rate > 0.0001 (8h), exit when funding normalises or time stop.

Usage:
    uv run python scripts/backtest_funding_carry.py
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.backtest.metrics import compute_all, max_drawdown, sharpe_ratio
from src.config.paths import PATHS
from src.strategies.funding_carry.strategy import (
    FundingCarryConfig,
    FundingCarryEngine,
    FundingCarryResult,
    build_daily_funding,
)
from src.strategies.funding_carry.signal import FundingCarrySignalConfig
from src.strategies.funding_carry.perp_spot_pair import PerpSpotPairConfig

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYMBOLS = ["BTC/USDT", "ETH/USDT"]
N_FOLDS = 8
FULL_START = datetime(2021, 1, 1, tzinfo=UTC)
FULL_END = datetime(2026, 5, 1, tzinfo=UTC)
INITIAL_CASH = 10_000.0
CAPITAL_PER_PAIR = 4_000.0  # 40% of capital per pair

CARRY_CONFIG = FundingCarryConfig(
    signal=FundingCarrySignalConfig(
        entry_funding_threshold=0.00015,  # grid-search optimised (was 0.0001)
        entry_zscore_threshold=1.5,       # grid-search optimised (was 1.0)
        exit_funding_threshold=0.0,
        exit_zscore_threshold=0.0,
        max_hold_days=21,
    ),
    pair=PerpSpotPairConfig(
        spot_taker_fee_bps=7.5,
        perp_taker_fee_bps=4.0,
        slippage_bps=2.0,
        basis_divergence_threshold=0.01,
    ),
    capital_per_pair_usd=CAPITAL_PER_PAIR,
    initial_cash_usd=INITIAL_CASH,
    daily_dd_stop_pct=0.04,
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _sym_key(symbol: str) -> str:
    return symbol.replace("/", "_")


def load_d1(symbol: str) -> pl.DataFrame:
    """Load D1 OHLCV + funding features from feature store V2."""
    key = _sym_key(symbol)
    path = PATHS.DATA_PROCESSED / "feature_store" / f"symbol={key}" / "features_v2.parquet"
    df = pl.read_parquet(path).sort("ts")
    # Keep only required columns
    cols = ["ts", "open", "high", "low", "close", "volume", "funding_rate", "funding_zscore_30d"]
    df = df.select([c for c in cols if c in df.columns])
    return df.filter(pl.col("ts") >= FULL_START).filter(pl.col("ts") <= FULL_END)


def load_funding_8h(symbol: str) -> pl.DataFrame:
    """Load raw 8h funding rates."""
    key = _sym_key(symbol)
    path = PATHS.DATA_PROCESSED / "funding" / f"{key}_funding.parquet"
    return pl.read_parquet(path).sort("ts")


# ---------------------------------------------------------------------------
# Walk-forward folds
# ---------------------------------------------------------------------------


def build_folds(
    df: pl.DataFrame, n_folds: int = 8,
) -> list[tuple[pl.DataFrame, pl.DataFrame, str, str]]:
    """Build expanding walk-forward folds on D1 data.

    Returns list of (train_df, test_df, test_start_str, test_end_str).
    Training is expanding (all data before test window).
    test_end is capped at the last date in the data to avoid phantom future folds.
    """
    dates = df["ts"].sort()
    last_date = dates[-1]
    total_days = (last_date - dates[0]).total_seconds() / 86400
    fold_size = int(total_days / n_folds)
    min_train = 180  # days minimum train

    folds = []
    start_dt = dates[0]

    for f in range(n_folds):
        test_start = start_dt + timedelta(days=min_train + f * fold_size)
        test_end = min(test_start + timedelta(days=fold_size), last_date)

        if test_start >= last_date:
            break

        train_df = df.filter(pl.col("ts") < test_start)
        test_df = df.filter(
            (pl.col("ts") >= test_start) & (pl.col("ts") <= test_end)
        )

        if len(train_df) < 30 or len(test_df) < 10:
            continue

        folds.append((
            train_df,
            test_df,
            str(test_start)[:10],
            str(test_end)[:10],
        ))

    return folds


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def compute_sharpe(equity_curve: pl.DataFrame) -> float:
    """Compute annualised Sharpe from daily equity curve."""
    eq = equity_curve["equity"].to_numpy()
    if len(eq) < 5:
        return float("nan")
    rets = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], 1.0)
    if rets.std() < 1e-10:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(365))


def compute_max_dd(equity_curve: pl.DataFrame) -> float:
    """Compute maximum drawdown from peak."""
    eq = equity_curve["equity"].to_numpy()
    if len(eq) < 2:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.where(peak > 0, peak, 1.0)
    return float(np.min(dd))


def compute_beta_vs_btc(
    equity_curve: pl.DataFrame, df_btc: pl.DataFrame,
) -> float:
    """Compute beta of strategy returns vs BTC D1 returns."""
    eq = equity_curve.with_columns(pl.col("ts").dt.date().alias("date"))
    btc = df_btc.with_columns(
        pl.col("ts").dt.date().alias("date"),
        (pl.col("close") / pl.col("close").shift(1) - 1).alias("btc_ret"),
    ).select(["date", "btc_ret"])
    joined = eq.join(btc, on="date", how="inner")
    strat_ret = joined["daily_pnl"].to_numpy() / np.maximum(
        joined["equity"].to_numpy(), 1.0
    )
    btc_ret = joined["btc_ret"].drop_nulls().to_numpy()
    min_len = min(len(strat_ret), len(btc_ret))
    if min_len < 10:
        return float("nan")
    s, b = strat_ret[:min_len], btc_ret[:min_len]
    cov_mat = np.cov(s, b)
    if cov_mat[1, 1] < 1e-10:
        return 0.0
    return float(cov_mat[0, 1] / cov_mat[1, 1])


# ---------------------------------------------------------------------------
# Basis stress test
# ---------------------------------------------------------------------------


def compute_basis_stress(
    trades: list,
    initial_cash: float,
    capital_per_pair: float,
    basis_bps_levels: list[float] | None = None,
) -> dict:
    """Post-hoc adverse basis stress on completed trades.

    Models the scenario where the perp trades at a premium over spot at exit
    (contango widening during hold).  For a SHORT perp position, buying back at
    a higher-than-spot price is adverse.

    ``adverse_cost_per_trade = basis_bps / 10_000 × notional``

    Args:
        trades: Completed trade records (TradeRecord instances).
        initial_cash: Starting portfolio cash for return normalisation.
        capital_per_pair: Notional per pair trade.
        basis_bps_levels: Adverse basis scenarios in bps.

    Returns:
        Dict with per-scenario net PnL, return, and breakeven info.
    """
    if basis_bps_levels is None:
        basis_bps_levels = [10.0, 25.0, 50.0]

    n_trades = len(trades)
    total_notional = n_trades * capital_per_pair
    base_net_pnl = sum(t.net_pnl for t in trades)
    base_return_pct = base_net_pnl / initial_cash * 100.0

    scenarios = {}
    for bps in basis_bps_levels:
        adverse_cost = total_notional * bps / 10_000
        stressed_net = base_net_pnl - adverse_cost
        scenarios[f"{int(bps)}bps"] = {
            "adverse_cost_usd": round(adverse_cost, 2),
            "stressed_net_pnl_usd": round(stressed_net, 2),
            "stressed_return_pct": round(stressed_net / initial_cash * 100, 2),
            "still_positive": stressed_net > 0,
        }

    # Breakeven: how many bps of basis brings net PnL to zero
    if n_trades > 0 and total_notional > 0:
        breakeven_bps = base_net_pnl / total_notional * 10_000
    else:
        breakeven_bps = float("nan")

    return {
        "n_trades": n_trades,
        "total_notional_usd": round(total_notional, 2),
        "base_net_pnl_usd": round(base_net_pnl, 2),
        "base_return_pct": round(base_return_pct, 2),
        "breakeven_basis_bps": round(breakeven_bps, 1) if not np.isnan(breakeven_bps) else None,
        "scenarios": scenarios,
        "assumption": "adverse basis applied only at EXIT, entry basis=0 (worst case for short perp)",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_backtest() -> dict:
    logger.info("V2-P3c Funding Carry backtest starting")

    # Load BTC D1 for beta computation
    df_btc = load_d1("BTC/USDT")

    all_results: dict = {
        "config": {
            "entry_funding_threshold": CARRY_CONFIG.signal.entry_funding_threshold,
            "entry_zscore_threshold": CARRY_CONFIG.signal.entry_zscore_threshold,
            "exit_funding_threshold": CARRY_CONFIG.signal.exit_funding_threshold,
            "exit_zscore_threshold": CARRY_CONFIG.signal.exit_zscore_threshold,
            "max_hold_days": CARRY_CONFIG.signal.max_hold_days,
            "capital_per_pair_usd": CAPITAL_PER_PAIR,
            "initial_cash_usd": INITIAL_CASH,
            "round_trip_bps": (
                2 * (CARRY_CONFIG.pair.spot_taker_fee_bps
                     + CARRY_CONFIG.pair.perp_taker_fee_bps
                     + 2 * CARRY_CONFIG.pair.slippage_bps)
            ),
            "basis_assumption": "perp_price == spot_price at entry and exit (basis=0)",
        },
        "full_period": {},
        "walk_forward": {},
        "basis_stress": {},
        "gate_check": {},
    }

    sharpe_per_fold_per_sym: dict[str, list[float]] = {}

    for symbol in SYMBOLS:
        logger.info("Processing {}", symbol)
        df_d1 = load_d1(symbol)
        df_8h = load_funding_8h(symbol)
        df_daily = build_daily_funding(df_8h)

        engine = FundingCarryEngine(CARRY_CONFIG)

        # --- Full period ---
        result_full = engine.run(symbol, df_d1, df_daily)
        sharpe_full = compute_sharpe(result_full.equity_curve)
        maxdd_full = compute_max_dd(result_full.equity_curve)
        beta_full = compute_beta_vs_btc(result_full.equity_curve, df_btc)
        final_eq = result_full.equity_curve["equity"][-1]
        total_return = (final_eq - INITIAL_CASH) / INITIAL_CASH

        # Funding stats
        trades = result_full.trades
        n_pos_fund = sum(1 for t in trades if t.funding_was_positive)
        pct_pos_fund = n_pos_fund / max(len(trades), 1)
        avg_hold = float(np.mean([t.hold_days for t in trades])) if trades else 0.0

        net_pnl_full = sum(t.net_pnl for t in trades)
        all_results["full_period"][symbol] = {
            "sharpe": round(sharpe_full, 3),
            "max_dd_pct": round(maxdd_full * 100, 2),
            "total_return_pct": round(total_return * 100, 2),
            "net_pnl_usd": round(net_pnl_full, 2),
            "beta_vs_btc": round(beta_full, 3),
            "n_trades": len(trades),
            "pct_positive_funding": round(pct_pos_fund * 100, 1),
            "avg_hold_days": round(avg_hold, 1),
            "total_funding_income_usd": round(result_full.total_funding_income, 2),
            "total_fees_usd": round(result_full.total_fees, 2),
            "spot_pnl_usd": round(sum(t.spot_pnl for t in trades), 2),
            "perp_pnl_usd": round(sum(t.perp_pnl for t in trades), 2),
            "funding_pnl_usd": round(result_full.total_funding_income, 2),
            "return_note": (
                f"Return on total capital (${INITIAL_CASH:.0f}), "
                f"not on deployed capital (${CAPITAL_PER_PAIR:.0f}/pair). "
                "Basis assumption: perp=spot at entry and exit."
            ),
        }

        # Basis stress test (post-hoc)
        all_results["basis_stress"][symbol] = compute_basis_stress(
            trades=trades,
            initial_cash=INITIAL_CASH,
            capital_per_pair=CAPITAL_PER_PAIR,
            basis_bps_levels=[10.0, 25.0, 50.0],
        )

        logger.info(
            "{} full: Sharpe={:.2f} MaxDD={:.1f}% Return={:.1f}% "
            "Trades={} FundPos={:.0f}% Beta={:.2f}",
            symbol, sharpe_full, maxdd_full * 100, total_return * 100,
            len(trades), pct_pos_fund * 100, beta_full,
        )

        # --- Walk-forward ---
        folds = build_folds(df_d1, N_FOLDS)
        fold_results_sym = []
        sharpe_per_fold_per_sym[symbol] = []

        for fold_idx, (train_df, test_df, ts_start, ts_end) in enumerate(folds):
            fold_engine = FundingCarryEngine(CARRY_CONFIG)
            # For carry strategy (rule-based), we don't use train data for ML.
            # The z-score in features is already computed causally over the full history.
            # We only run on test_df.
            fold_result = fold_engine.run(symbol, test_df, df_daily)
            sharpe_f = compute_sharpe(fold_result.equity_curve)
            maxdd_f = compute_max_dd(fold_result.equity_curve)

            fold_results_sym.append({
                "fold": fold_idx + 1,
                "test_start": ts_start,
                "test_end": ts_end,
                "sharpe": round(sharpe_f, 3) if not np.isnan(sharpe_f) else None,
                "max_dd_pct": round(maxdd_f * 100, 2),
                "n_trades": fold_result.n_trades,
                "total_funding_income": round(fold_result.total_funding_income, 2),
                "total_fees": round(fold_result.total_fees, 2),
            })

            if not np.isnan(sharpe_f):
                sharpe_per_fold_per_sym[symbol].append(sharpe_f)

            logger.info(
                "  Fold {} ({} → {}): Sharpe={} Trades={} Fund={:.2f}",
                fold_idx + 1, ts_start, ts_end,
                round(sharpe_f, 3) if not np.isnan(sharpe_f) else "nan",
                fold_result.n_trades, fold_result.total_funding_income,
            )

        all_results["walk_forward"][symbol] = {
            "folds": fold_results_sym,
            "median_sharpe": round(float(np.median(sharpe_per_fold_per_sym[symbol])), 3)
            if sharpe_per_fold_per_sym[symbol] else None,
            "iqr_sharpe": [
                round(float(np.percentile(sharpe_per_fold_per_sym[symbol], 25)), 3),
                round(float(np.percentile(sharpe_per_fold_per_sym[symbol], 75)), 3),
            ] if sharpe_per_fold_per_sym[symbol] else None,
        }

    # --- Gate check ---
    gate_passed = True
    gate_details = {}
    for sym in SYMBOLS:
        median_sharpe = all_results["walk_forward"][sym].get("median_sharpe")
        full = all_results["full_period"][sym]
        sym_gate = {
            "median_sharpe_wf": median_sharpe,
            "sharpe_threshold": 1.0,
            "sharpe_pass": median_sharpe is not None and median_sharpe >= 1.0,
            "max_dd_pct": full["max_dd_pct"],
            "max_dd_pass": full["max_dd_pct"] > -15.0,  # maxdd stored negative
            "beta_vs_btc": full["beta_vs_btc"],
            "beta_pass": abs(full["beta_vs_btc"]) < 0.1,
            "pct_positive_funding": full["pct_positive_funding"],
            "fund_pass": full["pct_positive_funding"] >= 80.0,
        }
        sym_gate["all_pass"] = all(
            [sym_gate["sharpe_pass"], sym_gate["max_dd_pass"],
             sym_gate["beta_pass"], sym_gate["fund_pass"]]
        )
        gate_details[sym] = sym_gate
        if not sym_gate["all_pass"]:
            gate_passed = False

    all_results["gate_check"] = {
        "overall_pass": gate_passed,
        "criteria": {
            "sharpe_wf_median": ">= 1.0 net (BTC + ETH)",
            "max_dd": "> -15%",
            "beta_vs_btc": "< 0.1",
            "pct_positive_funding": ">= 80%",
        },
        "per_symbol": gate_details,
    }

    logger.info("Gate passed: {}", gate_passed)
    for sym in SYMBOLS:
        gd = gate_details[sym]
        logger.info(
            "  {} Sharpe={} (pass:{}) MaxDD={:.1f}% Beta={:.2f} FundPos={:.0f}%",
            sym, gd["median_sharpe_wf"], gd["sharpe_pass"],
            gd["max_dd_pct"], gd["beta_vs_btc"], gd["pct_positive_funding"],
        )

    out_path = PATHS.REPORTS / "v2_p3c_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("Results saved to {}", out_path)

    return all_results


if __name__ == "__main__":
    from src.config.logging import setup_logging
    setup_logging("INFO")
    run_backtest()
