"""Daily monitoring report for the V2-P7.1 paper trading session.

Generates ``data/paper/monitoring_status.json`` and prints a human-readable
summary to stdout.  This script is read-only with respect to the paper trading
data files and never modifies strategy parameters, accounting, or positions.

Run with:
    uv run python scripts/run_monitoring.py

Or with custom paper data directory:
    uv run python scripts/run_monitoring.py --paper-dir data/paper
"""
from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger

from src.config.paths import PATHS
from src.monitoring.dashboard import load_paper_session
from src.monitoring.session import run_session_checks
from src.monitoring.status import generate_monitoring_status, save_monitoring_status

_DEFAULT_PAPER_DIR = PATHS.DATA_PROCESSED.parent / "paper"

_STATUS_ICONS = {
    "OK": "✅",
    "WARN": "⚠️ ",
    "ALERT": "🚨",
    "FAIL": "❌",
    "SKIPPED": "⏸ ",
    "UNRELIABLE": "⚠️ ",
    "LOW": "⚠️ ",
    "DISABLED": "⏸ ",
    "ENABLED": "✅",
    "UNKNOWN": "❓",
}


def _icon(value: str) -> str:
    return _STATUS_ICONS.get(value, "❓")


def _section(title: str) -> None:
    print(f"\n{'─' * 50}")
    print(f"  {title}")
    print("─" * 50)


def main(paper_dir: Path) -> None:
    """Generate and print the monitoring status report."""
    logger.info("Running monitoring checks on {}", paper_dir)

    # Load session for equity/trade summary + session metadata
    session = load_paper_session(paper_dir)
    s = session.summary

    # Generate monitoring status (includes session checks)
    status = generate_monitoring_status(paper_dir)
    out_path = save_monitoring_status(paper_dir, status)

    # -----------------------------------------------------------------------
    # Print human-readable report
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("  V2-P7.1 Monitoring Report")
    print(f"  {status.ts}")
    print("=" * 50)

    global_icon = _icon(status.global_status)
    print(f"\nGlobal status : {global_icon} {status.global_status}")
    print(f"Alerting      : {_icon(status.alerting_status)} {status.alerting_status}")

    # --- Session metadata ---
    sess_st = status.session_status
    _section(f"Session Data  [{_icon(sess_st)} {sess_st}]")
    meta = session.session
    if meta is not None:
        print(f"  session_id  : {meta.session_id}")
        print(f"  created_at  : {meta.created_at[:19]} UTC")
        print(f"  mode        : {meta.mode}")
        print(f"  initial_eq  : ${meta.initial_equity:,.2f}")
        if meta.start_date:
            print(f"  period      : {meta.start_date} → {meta.end_date or 'today'}")
        if meta.notes:
            print(f"  notes       : {meta.notes}")
    else:
        print("  ⚠️  session.json absent — data may mix multiple runs")
        print("  Run 'make paper-reset' to start a clean session.")
    print()
    for reason in status.session_reasons:
        print(f"  {reason}")

    # --- Portfolio summary ---
    _section("Portfolio")
    print(f"  Bars         : {s.n_bars}")
    print(f"  Start equity : ${s.start_equity:>10,.2f}")
    print(f"  Latest equity: ${s.latest_equity:>10,.2f}")
    print(f"  Total return : {s.total_return_pct:>+.2%}")
    print(f"  Max drawdown : {s.max_drawdown_pct:.2%}")
    print(f"  Total funding: ${s.total_funding_usd:,.2f}")
    print(f"  Open positions: {s.n_open_positions}  |  Completed trades: {s.n_completed_trades}")
    rel_icon = _icon(s.sharpe_reliability)
    sharpe_warn = (
        f"  [{s.sharpe_reliability}]"
        if s.sharpe_reliability != "OK"
        else ""
    )
    print(f"  Sharpe (ann.): {s.sharpe_annualized:>+.3f}  {rel_icon}{sharpe_warn}")

    # --- Accounting invariants ---
    acc_st = status.accounting_status
    _section(f"Accounting Invariants  [{_icon(acc_st)} {acc_st}]")
    for reason in status.accounting_reasons:
        print(f"  {reason}")

    # --- Portfolio drift ---
    _section(
        f"Portfolio Drift  [{_icon(status.portfolio_drift_status)} {status.portfolio_drift_status}]"
    )
    for reason in status.portfolio_drift_reasons:
        print(f"  {reason}")

    # --- Market drift ---
    _section(
        f"Market / Input Drift  [{_icon(status.market_drift_status)} {status.market_drift_status}]"
    )
    for reason in status.market_drift_reasons:
        print(f"  {reason}")

    # --- Verdict ---
    _section("Verdict")
    if status.global_status in ("OK", "SKIPPED"):
        if sess_st in ("WARN", "ALERT"):
            print(
                "  ⚠️  Monitoring infra OK — but SESSION DATA may be suspect.\n"
                "  Review 'Session Data' section above before trusting metrics.\n"
                "  Run 'make paper-reset' to start a verified clean session."
            )
        else:
            print("  ✅ Monitoring infra OK — paper data session clean.")
    else:
        print(f"  🚨 Monitoring infra {status.global_status} — investigate before trading.")

    print(f"\n  Status file  → {out_path}")
    print("=" * 50 + "\n")

    # Exit code 1 on ALERT/FAIL so CI/cron can detect critical issues
    critical_statuses = {"ALERT", "FAIL"}
    if status.global_status in critical_statuses:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V2-P7.1 daily monitoring report")
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=_DEFAULT_PAPER_DIR,
        help="Directory containing equity.jsonl, positions.json, trades.jsonl",
    )
    args = parser.parse_args()
    main(args.paper_dir)
