"""V2-P4 — Stress costs analysis for Funding Carry (P3c).

Scenarios tested
----------------
baseline           — validated params (no additional stress)
fees_1.5x          — spot + perp taker fees × 1.5
fees_2x            — spot + perp taker fees × 2
slippage_2x        — slippage_bps × 2
basis_10bps        — post-hoc adverse exit basis 10 bps
basis_25bps        — post-hoc adverse exit basis 25 bps
basis_50bps        — post-hoc adverse exit basis 50 bps
funding_75pct      — daily funding income × 0.75
funding_50pct      — daily funding income × 0.50
combo_adverse      — fees×1.5 + slippage×2 + basis 25bps + funding×0.75

Usage
-----
    uv run python scripts/stress_costs.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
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

# ---------------------------------------------------------------------------
# Validated P3c baseline params
# ---------------------------------------------------------------------------

SYMBOLS = ["BTC/USDT", "ETH/USDT"]
INITIAL_CASH = 10_000.0
CAPITAL_PER_PAIR = 4_000.0
FULL_START_YEAR = 2021
BASE_SIGNAL = FundingCarrySignalConfig(
    entry_funding_threshold=0.00015,
    entry_zscore_threshold=1.5,
    exit_funding_threshold=0.0,
    exit_zscore_threshold=0.0,
    max_hold_days=21,
)
BASE_PAIR = PerpSpotPairConfig(
    spot_taker_fee_bps=7.5,
    perp_taker_fee_bps=4.0,
    slippage_bps=2.0,
    basis_divergence_threshold=0.01,
)


# ---------------------------------------------------------------------------
# Scenario definition
# ---------------------------------------------------------------------------

@dataclass
class StressScenario:
    name: str
    label: str
    fee_multiplier: float = 1.0
    slippage_multiplier: float = 1.0
    funding_multiplier: float = 1.0
    basis_adverse_bps: float = 0.0


SCENARIOS: list[StressScenario] = [
    StressScenario("baseline", "Baseline (no stress)"),
    StressScenario("fees_1.5x", "Fees × 1.5", fee_multiplier=1.5),
    StressScenario("fees_2x", "Fees × 2", fee_multiplier=2.0),
    StressScenario("slippage_2x", "Slippage × 2", slippage_multiplier=2.0),
    StressScenario("basis_10bps", "Basis adverse 10 bps", basis_adverse_bps=10.0),
    StressScenario("basis_25bps", "Basis adverse 25 bps", basis_adverse_bps=25.0),
    StressScenario("basis_50bps", "Basis adverse 50 bps", basis_adverse_bps=50.0),
    StressScenario("funding_75pct", "Funding received × 0.75", funding_multiplier=0.75),
    StressScenario("funding_50pct", "Funding received × 0.50", funding_multiplier=0.50),
    StressScenario(
        "combo_adverse",
        "Combo: fees×1.5 + slippage×2 + basis 25bps + funding×0.75",
        fee_multiplier=1.5,
        slippage_multiplier=2.0,
        funding_multiplier=0.75,
        basis_adverse_bps=25.0,
    ),
]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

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
    df = df.select([c for c in cols if c in df.columns])
    return df.filter(pl.col("ts").dt.year() >= FULL_START_YEAR)


def load_funding_8h(symbol: str) -> pl.DataFrame:
    key = _sym_key(symbol)
    path = PATHS.DATA_PROCESSED / "funding" / f"{key}_funding.parquet"
    return pl.read_parquet(path).sort("ts")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _sharpe(equity_curve: pl.DataFrame) -> float:
    eq = equity_curve["equity"].to_numpy()
    if len(eq) < 5:
        return float("nan")
    rets = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], 1.0)
    if rets.std() < 1e-10:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(365))


def _max_dd(equity_curve: pl.DataFrame) -> float:
    eq = equity_curve["equity"].to_numpy()
    if len(eq) < 2:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.where(peak > 0, peak, 1.0)
    return float(np.min(dd))


# ---------------------------------------------------------------------------
# Stress runner
# ---------------------------------------------------------------------------

def run_scenario(
    scenario: StressScenario,
    df_d1: pl.DataFrame,
    df_daily_fund_raw: pl.DataFrame,
    symbol: str,
) -> dict:
    """Run one stress scenario for one symbol, return metrics dict."""
    pair_cfg = PerpSpotPairConfig(
        spot_taker_fee_bps=BASE_PAIR.spot_taker_fee_bps * scenario.fee_multiplier,
        perp_taker_fee_bps=BASE_PAIR.perp_taker_fee_bps * scenario.fee_multiplier,
        slippage_bps=BASE_PAIR.slippage_bps * scenario.slippage_multiplier,
        basis_divergence_threshold=BASE_PAIR.basis_divergence_threshold,
    )

    # Scale funding income by adjusting daily_rate_sum
    df_fund = df_daily_fund_raw
    if scenario.funding_multiplier != 1.0:
        df_fund = df_fund.with_columns(
            (pl.col("daily_rate_sum") * scenario.funding_multiplier).alias("daily_rate_sum")
        )

    cfg = FundingCarryConfig(
        signal=BASE_SIGNAL,
        pair=pair_cfg,
        capital_per_pair_usd=CAPITAL_PER_PAIR,
        initial_cash_usd=INITIAL_CASH,
        daily_dd_stop_pct=0.04,
    )
    engine = FundingCarryEngine(cfg)
    result = engine.run(symbol, df_d1, df_fund)

    trades = result.trades
    n = len(trades)
    base_net_pnl = sum(t.net_pnl for t in trades)

    # Post-hoc basis stress
    total_notional = n * CAPITAL_PER_PAIR
    adverse_basis_cost = total_notional * scenario.basis_adverse_bps / 10_000
    net_pnl_final = base_net_pnl - adverse_basis_cost
    total_return = net_pnl_final / INITIAL_CASH * 100

    sharpe = _sharpe(result.equity_curve)
    maxdd = _max_dd(result.equity_curve)
    final_eq = float(result.equity_curve["equity"][-1]) if len(result.equity_curve) > 0 else INITIAL_CASH
    # Adjust equity for basis stress (post-hoc)
    final_eq_adj = final_eq - adverse_basis_cost

    return {
        "n_trades": n,
        "total_funding_income_usd": round(result.total_funding_income, 2),
        "total_fees_usd": round(result.total_fees, 2),
        "adverse_basis_cost_usd": round(adverse_basis_cost, 2),
        "net_pnl_usd": round(net_pnl_final, 2),
        "total_return_pct": round(total_return, 2),
        "sharpe_approx": round(sharpe, 3) if not np.isnan(sharpe) else None,
        "max_dd_pct": round(maxdd * 100, 2),
        "positive": net_pnl_final > 0,
        "round_trip_bps": round(
            2 * (pair_cfg.spot_taker_fee_bps + pair_cfg.perp_taker_fee_bps
                 + 2 * pair_cfg.slippage_bps), 1
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_stress_analysis() -> dict:
    logger.info("V2-P4 Stress costs analysis starting")

    results: dict = {"scenarios": {}, "summary": {}, "pass_fail": {}}
    data_cache: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}

    for symbol in SYMBOLS:
        logger.info("Loading data for {}", symbol)
        df_d1 = load_d1(symbol)
        df_8h = load_funding_8h(symbol)
        df_daily = build_daily_funding(df_8h)
        data_cache[symbol] = (df_d1, df_daily)

    for scen in SCENARIOS:
        logger.info("Running scenario: {}", scen.name)
        results["scenarios"][scen.name] = {
            "label": scen.label,
            "params": {
                "fee_multiplier": scen.fee_multiplier,
                "slippage_multiplier": scen.slippage_multiplier,
                "funding_multiplier": scen.funding_multiplier,
                "basis_adverse_bps": scen.basis_adverse_bps,
            },
            "symbols": {},
        }
        all_positive = True
        for symbol in SYMBOLS:
            df_d1, df_daily = data_cache[symbol]
            m = run_scenario(scen, df_d1, df_daily, symbol)
            results["scenarios"][scen.name]["symbols"][symbol] = m
            if not m["positive"]:
                all_positive = False
            logger.info(
                "  {} | net_pnl={:.2f} return={:.2f}% sharpe={} positive={}",
                symbol, m["net_pnl_usd"], m["total_return_pct"],
                m["sharpe_approx"], m["positive"],
            )
        results["scenarios"][scen.name]["both_positive"] = all_positive

    # Summary table
    summary = []
    for scen in SCENARIOS:
        s = results["scenarios"][scen.name]
        row = {
            "scenario": scen.name,
            "label": scen.label,
            "btc_pnl": s["symbols"]["BTC/USDT"]["net_pnl_usd"],
            "btc_return_pct": s["symbols"]["BTC/USDT"]["total_return_pct"],
            "btc_positive": s["symbols"]["BTC/USDT"]["positive"],
            "eth_pnl": s["symbols"]["ETH/USDT"]["net_pnl_usd"],
            "eth_return_pct": s["symbols"]["ETH/USDT"]["total_return_pct"],
            "eth_positive": s["symbols"]["ETH/USDT"]["positive"],
            "both_positive": s["both_positive"],
        }
        summary.append(row)
    results["summary"] = summary

    # Pass/fail: how many scenarios both-positive
    n_pass = sum(1 for s in summary if s["both_positive"])
    n_total = len(summary)
    results["pass_fail"] = {
        "n_scenarios": n_total,
        "n_pass_both_positive": n_pass,
        "n_fail": n_total - n_pass,
        "stress_gate_pass": n_pass >= int(n_total * 0.6),  # at least 60% scenarios pass
        "critical_combo_adverse_pass": results["scenarios"]["combo_adverse"]["both_positive"],
    }
    logger.info(
        "Stress gate: {}/{} scenarios both-positive (gate=60%: {})",
        n_pass, n_total, results["pass_fail"]["stress_gate_pass"],
    )

    # Save JSON
    out = PATHS.REPORTS / "V2_stress_costs.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Stress results → {}", out)

    # Save markdown
    _write_markdown(results)

    return results


def _write_markdown(results: dict) -> None:
    summary = results["summary"]
    pf = results["pass_fail"]

    lines = [
        "# V2-P4 — Stress Costs Analysis: Funding Carry P3c",
        "",
        "## Context",
        "Validated P3c params: `entry_funding_threshold=0.00015`, "
        "`entry_zscore_threshold=1.5`, `max_hold_days=21`.",
        "Capital: $10 000 total, $4 000 per pair (BTC/USDT + ETH/USDT).",
        "Period: 2021-01-01 → 2026-05-01.",
        "",
        "## Results by Scenario",
        "",
        "| Scenario | BTC Net PnL | BTC Return% | BTC+ | ETH Net PnL | ETH Return% | ETH+ | Both+ |",
        "|----------|------------|------------|------|------------|------------|------|-------|",
    ]
    for row in summary:
        btc_ok = "✓" if row["btc_positive"] else "✗"
        eth_ok = "✓" if row["eth_positive"] else "✗"
        both_ok = "✓" if row["both_positive"] else "✗"
        lines.append(
            f"| {row['label']} "
            f"| ${row['btc_pnl']:+.0f} | {row['btc_return_pct']:+.2f}% | {btc_ok} "
            f"| ${row['eth_pnl']:+.0f} | {row['eth_return_pct']:+.2f}% | {eth_ok} "
            f"| {both_ok} |"
        )

    lines += [
        "",
        f"## Gate: {pf['n_pass_both_positive']}/{pf['n_scenarios']} scenarios both-positive",
        f"- Stress gate (≥60% scenarios pass): **{'PASS' if pf['stress_gate_pass'] else 'FAIL'}**",
        f"- Combo adverse scenario: **{'PASS' if pf['critical_combo_adverse_pass'] else 'FAIL'}**",
        "",
        "## Notes",
        "- Basis stress is post-hoc: applied uniformly at exit over all trades.",
        "- Funding stress scales the actual daily_rate_sum fed to the engine (changes simulation).",
        "- Fees/slippage stress modifies the PerpSpotPairConfig (changes simulation).",
        "- Signal params (threshold, zscore, hold_days) are unchanged across all scenarios.",
        "- The very few trades (10 BTC, 13 ETH over 5 years) mean each trade has high weight.",
        "  Stress results reflect structural fragility to cost assumptions.",
    ]

    out = PATHS.REPORTS / "V2_stress_costs.md"
    out.write_text("\n".join(lines) + "\n")
    logger.info("Markdown → {}", out)


if __name__ == "__main__":
    from src.config.logging import setup_logging
    setup_logging("INFO")
    run_stress_analysis()
