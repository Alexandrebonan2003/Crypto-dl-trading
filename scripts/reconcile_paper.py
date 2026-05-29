"""V2-P6 — Daily paper trading reconciliation.

Compares the expected portfolio state (from persisted equity.jsonl + positions.json)
with itself as a self-consistency check.  In the current offline/paper mode there
is no external exchange to compare against, so reconciliation validates internal
ledger consistency.

Usage:
    uv run python scripts/reconcile_paper.py

Exit codes:
    0  — OK or WARN
    1  — FAIL (critical divergence detected)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from loguru import logger

from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.paper.reconciliation import (
    PortfolioState,
    load_latest_snapshot,
    load_positions_snapshot,
    reconcile,
)

PAPER_DIR = PATHS.REPO_ROOT / "data" / "paper"


def main() -> None:
    setup_logging("INFO")

    equity_file = PAPER_DIR / "equity.jsonl"
    positions_file = PAPER_DIR / "positions.json"

    if not equity_file.exists():
        logger.warning(
            f"No equity log found at {equity_file}. "
            "Run run_paper_once.py first."
        )
        sys.exit(0)

    snap_equity = load_latest_snapshot(equity_file)
    snap_positions = load_positions_snapshot(positions_file)

    if snap_equity is None:
        logger.warning("equity.jsonl is empty — nothing to reconcile.")
        sys.exit(0)

    # Build expected state from equity log
    expected = snap_equity

    # Build actual state from positions file (if available)
    if snap_positions is not None:
        actual = PortfolioState(
            ts=snap_positions.ts,
            cash=expected.cash,  # cash comes from equity log
            deployed_usd=snap_positions.deployed_usd,
            equity=expected.cash + snap_positions.deployed_usd,
            open_symbols=snap_positions.open_symbols,
            n_trades=expected.n_trades,
        )
    else:
        # No positions file: reconcile against itself (trivially OK)
        actual = PortfolioState(
            ts=expected.ts,
            cash=expected.cash,
            deployed_usd=expected.deployed_usd,
            equity=expected.equity,
            open_symbols=[],
            n_trades=expected.n_trades,
        )

    report = reconcile(expected, actual)

    # --- Print report ---
    print("\n" + "=" * 60)
    print("  V2-P6 Reconciliation Report")
    print("=" * 60)
    print(f"  Status         : {report.status}")
    print(f"  Equity delta   : {report.equity_delta_pct:.4%}")
    print(f"  Expected equity: {expected.equity:.2f} USD")
    print(f"  Actual equity  : {actual.equity:.2f} USD")
    print()
    for check in report.checks:
        status_icon = "✓" if check.passed else ("⚠" if check.severity == "warn" else "✗")
        print(f"  {status_icon} [{check.name:20s}] {check.detail}")
    print("=" * 60 + "\n")

    if report.status == "FAIL":
        logger.error("Reconciliation FAILED — investigate before continuing.")
        sys.exit(1)
    elif report.status == "WARN":
        logger.warning("Reconciliation WARN — minor divergence detected.")
    else:
        logger.info("Reconciliation OK.")


if __name__ == "__main__":
    main()
