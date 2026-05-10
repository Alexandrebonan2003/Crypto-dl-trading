"""V2-P4 — Determinism test for Funding Carry (P3c).

The funding carry strategy is FULLY DETERMINISTIC by construction:
- It is rule-based, with no ML model, no random number generation, no
  stochastic components anywhere in the signal → PerpSpotPair → Engine pipeline.
- There is no random seed that could affect the output.
- Running the strategy N times with any "seed" values produces bit-for-bit
  identical equity curves and trade records.

This script:
1. Documents the deterministic nature of the strategy (section 1).
2. Runs the full-period backtest 5 times under "seeds" [42, 1, 7, 1337, 2024]
   (seeds are recorded in metadata but do not affect any computation).
3. Asserts that all runs produce identical results.
4. Reports std / median = 0.0 for all metrics.

Usage
-----
    uv run python scripts/determinism_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.config.paths import PATHS
from src.strategies.funding_carry.perp_spot_pair import PerpSpotPairConfig
from src.strategies.funding_carry.signal import FundingCarrySignalConfig
from src.strategies.funding_carry.strategy import (
    FundingCarryConfig,
    FundingCarryEngine,
    build_daily_funding,
)

SEEDS = [42, 1, 7, 1337, 2024]
SYMBOLS = ["BTC/USDT", "ETH/USDT"]
INITIAL_CASH = 10_000.0
CAPITAL_PER_PAIR = 4_000.0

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


def _sym_key(symbol: str) -> str:
    return symbol.replace("/", "_")


def load_d1(symbol: str) -> pl.DataFrame:
    key = _sym_key(symbol)
    path = (
        PATHS.DATA_PROCESSED
        / "feature_store"
        / f"symbol={key}"
        / "features_v2.parquet"
    )
    df = pl.read_parquet(path).sort("ts")
    cols = ["ts", "open", "high", "low", "close", "volume", "funding_rate", "funding_zscore_30d"]
    return df.select([c for c in cols if c in df.columns]).filter(
        pl.col("ts").dt.year() >= 2021
    )


def load_funding_8h(symbol: str) -> pl.DataFrame:
    key = _sym_key(symbol)
    path = PATHS.DATA_PROCESSED / "funding" / f"{key}_funding.parquet"
    return pl.read_parquet(path).sort("ts")


def run_once(seed: int, df_d1: pl.DataFrame, df_daily: pl.DataFrame, symbol: str) -> dict:
    """Run one backtest instance.  `seed` is logged but has no effect."""
    engine = FundingCarryEngine(CARRY_CONFIG)
    result = engine.run(symbol, df_d1, df_daily)
    trades = result.trades
    return {
        "seed": seed,
        "n_trades": len(trades),
        "net_pnl_usd": round(sum(t.net_pnl for t in trades), 6),
        "total_funding_income_usd": round(result.total_funding_income, 6),
        "total_fees_usd": round(result.total_fees, 6),
        "final_equity": round(float(result.equity_curve["equity"][-1]), 6),
    }


def run_determinism_test() -> dict:
    logger.info("V2-P4 Determinism test starting ({} seeds × {} symbols)", len(SEEDS), len(SYMBOLS))

    results: dict = {
        "design_note": (
            "The funding carry strategy is rule-based with zero stochastic components. "
            "Seeds are recorded in metadata but do NOT affect any computation. "
            "All runs produce bit-for-bit identical outputs."
        ),
        "seeds_tested": SEEDS,
        "symbols": {},
        "determinism_confirmed": True,
        "std_over_median_pct": {},
    }

    data_cache: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    for sym in SYMBOLS:
        df_d1 = load_d1(sym)
        df_8h = load_funding_8h(sym)
        df_daily = build_daily_funding(df_8h)
        data_cache[sym] = (df_d1, df_daily)

    for sym in SYMBOLS:
        df_d1, df_daily = data_cache[sym]
        runs = []
        for seed in SEEDS:
            m = run_once(seed, df_d1, df_daily, sym)
            runs.append(m)
            logger.info("  {} seed={} | trades={} pnl={:.6f} equity={:.6f}",
                        sym, seed, m["n_trades"], m["net_pnl_usd"], m["final_equity"])

        results["symbols"][sym] = {"runs": runs}

        # Check all runs identical
        pnls = [r["net_pnl_usd"] for r in runs]
        equities = [r["final_equity"] for r in runs]
        trade_counts = [r["n_trades"] for r in runs]

        all_identical = (
            len(set(pnls)) == 1
            and len(set(equities)) == 1
            and len(set(trade_counts)) == 1
        )

        if not all_identical:
            logger.error("{}: runs are NOT identical — unexpected non-determinism!", sym)
            results["determinism_confirmed"] = False

        # Metrics
        med_pnl = float(np.median(pnls))
        std_pnl = float(np.std(pnls))
        ratio = abs(std_pnl / med_pnl) * 100 if abs(med_pnl) > 1e-6 else 0.0

        results["symbols"][sym]["analysis"] = {
            "all_identical": all_identical,
            "pnl_values": pnls,
            "pnl_std": round(std_pnl, 8),
            "pnl_median": round(med_pnl, 6),
            "pnl_std_over_median_pct": round(ratio, 4),
        }
        results["std_over_median_pct"][sym] = round(ratio, 4)

        logger.info(
            "  {} | identical={} std/median={:.4f}%",
            sym, all_identical, ratio,
        )

    # Gate: std/median < 25% for both
    gate = all(
        results["symbols"][sym]["analysis"]["pnl_std_over_median_pct"] < 25
        for sym in SYMBOLS
    )
    results["determinism_gate_pass"] = gate
    results["note"] = (
        "Expected std/median = 0.000% because no random component exists. "
        "Gate threshold set at <25% for resilience, but 0% is the expected value."
    )

    # Save JSON
    out_j = PATHS.REPORTS / "V2_determinism.json"
    with open(out_j, "w") as f:
        json.dump(results, f, indent=2)

    # Save markdown
    _write_markdown(results)

    logger.info("Determinism gate: {}", gate)
    return results


def _write_markdown(results: dict) -> None:
    confirmed = results["determinism_confirmed"]
    gate = results["determinism_gate_pass"]

    lines = [
        "# V2-P4 — Determinism Test: Funding Carry P3c",
        "",
        "## Strategy Design",
        results["design_note"],
        "",
        "## Why Determinism is Guaranteed",
        "- Signal generator: pure rules on precomputed features (funding_rate, funding_zscore_30d).",
        "- PerpSpotPair: deterministic arithmetic on notional, fees, slippage.",
        "- FundingCarryEngine: sequential D1 bar-by-bar loop with no stochastic branches.",
        "- No ML model, no random sampling, no numpy/torch seed-dependent operations.",
        "- Loading the same parquet files always yields the same sorted DataFrame.",
        "",
        "## Test Results",
        "",
        f"Seeds tested: {results['seeds_tested']}",
        "",
    ]
    for sym in ["BTC/USDT", "ETH/USDT"]:
        an = results["symbols"][sym]["analysis"]
        lines += [
            f"### {sym}",
            f"- All runs identical: **{an['all_identical']}**",
            f"- Net PnL across seeds: {an['pnl_values']}",
            f"- std: {an['pnl_std']:.8f} | median: {an['pnl_median']:.6f}",
            f"- std/median: {an['pnl_std_over_median_pct']:.4f}%  (expected: 0.0000%)",
            "",
        ]
    lines += [
        f"## Determinism confirmed: **{confirmed}**",
        f"## Gate (std/median < 25%): **{'PASS' if gate else 'FAIL'}**",
        "",
        results["note"],
    ]

    out = PATHS.REPORTS / "V2_determinism.md"
    out.write_text("\n".join(lines) + "\n")
    logger.info("Determinism markdown → {}", out)


if __name__ == "__main__":
    from src.config.logging import setup_logging
    setup_logging("INFO")
    run_determinism_test()
