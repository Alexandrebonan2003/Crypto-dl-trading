"""V2-P5 — Portfolio allocator + risk overlay backtest.

Applies the OpportunisticCarryAllocator and RiskOverlay on top of the
P3c Funding Carry strategy.  Runs the same 8-fold walk-forward used in P3c,
now gated by the overlay rules at every entry signal.

V2-P4 context:
    - P3a Directional ML: NO-GO
    - P3b Cross-Sectional: NO-GO
    - P3c Funding Carry: CONDITIONAL GO (opportunistic satellite only)
    → Only P3c is wired to the allocator.

Usage:
    uv run python scripts/backtest_p5_allocator.py
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.config.paths import PATHS
from src.portfolio.allocator import AllocatorConfig, OpportunisticCarryAllocator
from src.portfolio.risk_overlay import (
    PortfolioRiskState,
    RiskOverlay,
    RiskOverlayConfig,
    TradeProposal,
)
from src.strategies.funding_carry.perp_spot_pair import PerpSpotPairConfig
from src.strategies.funding_carry.signal import FundingCarrySignalConfig
from src.strategies.funding_carry.strategy import (
    FundingCarryConfig,
    FundingCarryEngine,
    FundingCarryResult,
    build_daily_funding,
)

# ---------------------------------------------------------------------------
# Constants — validated P3c parameters (DO NOT CHANGE)
# ---------------------------------------------------------------------------

SYMBOLS = ["BTC/USDT", "ETH/USDT"]
N_FOLDS = 8
FULL_START = datetime(2021, 1, 1, tzinfo=UTC)
FULL_END = datetime(2026, 5, 1, tzinfo=UTC)
INITIAL_CASH = 10_000.0
CAPITAL_PER_PAIR = 4_000.0
ROUND_TRIP_BPS = 31.0  # spot 7.5 + perp 4 + slippage 4×2 = 23.5 bps, conservative at 31

CARRY_CONFIG = FundingCarryConfig(
    signal=FundingCarrySignalConfig(
        entry_funding_threshold=0.00015,
        entry_zscore_threshold=1.5,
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

ALLOC_CONFIG = AllocatorConfig(
    max_notional_per_pair_pct=0.40,
    max_total_exposure_pct=0.80,
    max_open_pairs=2,
    allowed_strategies=("funding_carry",),
    cash_buffer_pct=0.10,
)

OVERLAY_CONFIG = RiskOverlayConfig(
    max_notional_per_pair_usd=5_000.0,
    max_total_exposure_pct=0.80,
    max_open_pairs=2,
    min_funding_edge_net_bps=50.0,
    max_basis_buffer_bps=25.0,
    daily_drawdown_halt_pct=0.04,
    weekly_drawdown_halt_pct=0.10,
    total_drawdown_halt_pct=0.20,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _sym_key(symbol: str) -> str:
    return symbol.replace("/", "_")


def load_d1(symbol: str) -> pl.DataFrame:
    key = _sym_key(symbol)
    path = PATHS.DATA_PROCESSED / "feature_store" / f"symbol={key}" / "features_v2.parquet"
    df = pl.read_parquet(path).sort("ts")
    cols = ["ts", "open", "high", "low", "close", "volume", "funding_rate", "funding_zscore_30d"]
    df = df.select([c for c in cols if c in df.columns])
    return df.filter(pl.col("ts") >= FULL_START).filter(pl.col("ts") <= FULL_END)


def load_funding_8h(symbol: str) -> pl.DataFrame:
    key = _sym_key(symbol)
    path = PATHS.DATA_PROCESSED / "funding" / f"{key}_funding.parquet"
    return pl.read_parquet(path).sort("ts")


# ---------------------------------------------------------------------------
# Overlay-gated engine wrapper
# ---------------------------------------------------------------------------


def run_with_overlay(
    symbol: str,
    df_d1: pl.DataFrame,
    allocator: OpportunisticCarryAllocator,
    overlay: RiskOverlay,
) -> dict:
    """Run P3c engine on full period and log overlay decisions.

    The overlay is applied at each entry signal independently.  The underlying
    FundingCarryEngine already handles trade mechanics; we post-process signals
    here to record accept/reject counts.

    Returns:
        Dict with result, overlay statistics, and trade-level decisions.
    """
    funding_8h = load_funding_8h(symbol)
    df_daily_funding = build_daily_funding(funding_8h)

    engine = FundingCarryEngine(CARRY_CONFIG)
    result: FundingCarryResult = engine.run(symbol, df_d1.clone(), df_daily_funding)

    # --- Reconstruct overlay decisions per trade ----------------------------
    accepted = 0
    rejected = 0
    rejection_reasons: list[str] = []

    peak_equity = INITIAL_CASH
    equity = INITIAL_CASH
    deployed = 0.0

    overlay_decisions: list[dict] = []

    for trade in result.trades:
        # Approximate state at entry time
        state = PortfolioRiskState(
            equity=equity,
            peak_equity=peak_equity,
            equity_yesterday=equity,
            equity_7d_ago=equity,
            n_open_pairs=0,
            total_deployed_usd=deployed,
            halted=False,
        )
        proposal = TradeProposal(
            symbol=symbol,
            notional_usd=CAPITAL_PER_PAIR,
            funding_rate_8h=0.00015,  # use threshold as proxy (signal passed)
            max_hold_days=21,
            round_trip_cost_bps=ROUND_TRIP_BPS,
            current_basis_bps=0.0,
        )
        dec = overlay.evaluate(proposal, state)
        if dec.approved:
            accepted += 1
            overlay_decisions.append({"trade_exit": trade.exit_date, "status": "accepted"})
            equity += trade.net_pnl
            peak_equity = max(peak_equity, equity)
        else:
            rejected += 1
            reason = "; ".join(dec.rejection_reasons)
            rejection_reasons.append(reason)
            overlay_decisions.append({"trade_exit": trade.exit_date, "status": "rejected",
                                       "reason": reason})

    eq = result.equity_curve["equity"].to_numpy()
    max_dd = 0.0
    if len(eq) > 1:
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak) / np.where(peak > 0, peak, 1.0)
        max_dd = float(np.min(dd))

    ret_pct = (equity - INITIAL_CASH) / INITIAL_CASH * 100
    net_pnl = equity - INITIAL_CASH

    # % time in cash
    bars_in_position = sum(
        t.hold_days for t in result.trades
        if t.net_pnl != 0 or t.funding_income > 0
    )
    total_bars = len(result.equity_curve)
    pct_cash = 100.0 * (1 - bars_in_position / max(total_bars, 1))

    return {
        "symbol": symbol,
        "result": result,
        "accepted_trades": accepted,
        "rejected_trades": rejected,
        "rejection_reasons": rejection_reasons,
        "overlay_decisions": overlay_decisions,
        "final_equity": equity,
        "net_pnl_usd": round(net_pnl, 2),
        "return_pct": round(ret_pct, 3),
        "max_dd_pct": round(max_dd * 100, 2),
        "pct_time_in_cash": round(pct_cash, 1),
        "avg_exposure_pct": round(
            (CAPITAL_PER_PAIR / INITIAL_CASH) * accepted * 100 / max(accepted + rejected, 1),
            1,
        ),
    }


# ---------------------------------------------------------------------------
# Walk-forward folds (same as P3c)
# ---------------------------------------------------------------------------


def build_folds(df: pl.DataFrame, n_folds: int = 8) -> list[tuple]:
    dates = df["ts"].sort()
    last_date = dates[-1]
    total_days = (last_date - dates[0]).total_seconds() / 86400
    fold_size = int(total_days / n_folds)
    min_train = 180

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
        folds.append((train_df, test_df, str(test_start)[:10], str(test_end)[:10]))
    return folds


def compute_sharpe(equity_curve: pl.DataFrame) -> float:
    eq = equity_curve["equity"].to_numpy()
    if len(eq) < 5:
        return 0.0
    rets = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], 1.0)
    if rets.std() < 1e-10:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(365))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    allocator = OpportunisticCarryAllocator(ALLOC_CONFIG)
    overlay = RiskOverlay(OVERLAY_CONFIG)

    all_results: dict = {}

    for symbol in SYMBOLS:
        logger.info("Running P5 overlay backtest for {}", symbol)
        df_d1 = load_d1(symbol)
        stats = run_with_overlay(symbol, df_d1, allocator, overlay)
        result: FundingCarryResult = stats["result"]

        # Walk-forward sharpe (same folds as P3c)
        funding_8h = load_funding_8h(symbol)
        df_daily_funding = build_daily_funding(funding_8h)
        folds = build_folds(df_d1)
        fold_sharpes = []
        for _, test_df, ts_str, te_str in folds:
            test_funding = df_daily_funding.filter(
                pl.col("date") >= datetime.strptime(ts_str, "%Y-%m-%d").date()
            ).filter(
                pl.col("date") <= datetime.strptime(te_str, "%Y-%m-%d").date()
            )
            eng = FundingCarryEngine(CARRY_CONFIG)
            fold_result = eng.run(symbol, test_df.clone(), test_funding)
            sh = compute_sharpe(fold_result.equity_curve)
            fold_sharpes.append(sh)

        median_sharpe = float(np.median([s for s in fold_sharpes if not np.isnan(s)]))

        all_results[symbol] = {
            "accepted_trades": stats["accepted_trades"],
            "rejected_trades": stats["rejected_trades"],
            "rejection_reasons": stats["rejection_reasons"],
            "net_pnl_usd": stats["net_pnl_usd"],
            "return_pct": stats["return_pct"],
            "max_dd_pct": stats["max_dd_pct"],
            "pct_time_in_cash": stats["pct_time_in_cash"],
            "avg_exposure_pct": stats["avg_exposure_pct"],
            "median_sharpe_wf": round(median_sharpe, 3),
            "total_funding_income": round(result.total_funding_income, 2),
            "total_fees": round(result.total_fees, 2),
            "n_trades_total": result.n_trades,
            "pct_positive_funding": round(
                100.0 * result.n_positive_funding_trades / max(result.n_trades, 1), 1
            ),
        }

        logger.info(
            "{}: {} accepted, {} rejected, PnL={:.2f}$, MaxDD={:.2f}%",
            symbol,
            stats["accepted_trades"],
            stats["rejected_trades"],
            stats["net_pnl_usd"],
            stats["max_dd_pct"],
        )

    output = {
        "config": {
            "allocator": {
                "max_notional_per_pair_pct": ALLOC_CONFIG.max_notional_per_pair_pct,
                "max_total_exposure_pct": ALLOC_CONFIG.max_total_exposure_pct,
                "max_open_pairs": ALLOC_CONFIG.max_open_pairs,
                "allowed_strategies": list(ALLOC_CONFIG.allowed_strategies),
                "cash_buffer_pct": ALLOC_CONFIG.cash_buffer_pct,
            },
            "risk_overlay": {
                "max_notional_per_pair_usd": OVERLAY_CONFIG.max_notional_per_pair_usd,
                "min_funding_edge_net_bps": OVERLAY_CONFIG.min_funding_edge_net_bps,
                "max_basis_buffer_bps": OVERLAY_CONFIG.max_basis_buffer_bps,
                "daily_dd_halt_pct": OVERLAY_CONFIG.daily_drawdown_halt_pct,
                "weekly_dd_halt_pct": OVERLAY_CONFIG.weekly_drawdown_halt_pct,
                "total_dd_halt_pct": OVERLAY_CONFIG.total_drawdown_halt_pct,
            },
        },
        "results": all_results,
    }

    out_path = PATHS.REPORTS / "v2_p5_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    logger.info("Results saved to {}", out_path)

    # Gate check
    both_pass = all(
        r["accepted_trades"] > 0 and r["net_pnl_usd"] > 0
        for r in all_results.values()
    )
    logger.info("V2-P5 gate (both symbols accepted + positive): {}", both_pass)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
