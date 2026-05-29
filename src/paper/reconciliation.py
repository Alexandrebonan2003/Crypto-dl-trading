"""Daily reconciliation for the V2-P6 paper trading session.

Reconciliation compares the expected portfolio state (as tracked by the
executor's in-memory ledger) with a reference snapshot (e.g. exported at the
end of a session or read from a persisted file).

Status levels
-------------
``OK``    All checks pass.
``WARN``  Non-critical divergence detected (equity drift, timing mismatch).
``FAIL``  Critical divergence: open positions differ or equity gap > threshold.

Reconciliation does NOT connect to any exchange.  In paper trading mode the
reference snapshot is the last persisted ``equity.jsonl`` entry.  For a future
live integration the reference would come from the exchange account API.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class PortfolioState:
    """Portable representation of portfolio state for reconciliation.

    Args:
        ts: State timestamp (UTC ISO string).
        cash: Cash balance (USD).
        deployed_usd: Total notional deployed.
        equity: cash + deployed_usd.
        open_symbols: Symbols of currently open positions.
        n_trades: Total number of completed trades.
    """

    ts: str
    cash: float
    deployed_usd: float
    equity: float
    open_symbols: list[str] = field(default_factory=list)
    n_trades: int = 0


@dataclass
class ReconciliationCheck:
    """Result of a single reconciliation check.

    Args:
        name: Check name.
        passed: Whether the check passed.
        severity: ``warn`` or ``fail``.
        detail: Human-readable description.
    """

    name: str
    passed: bool
    severity: Literal["warn", "fail"]
    detail: str = ""


@dataclass
class ReconciliationReport:
    """Full reconciliation report comparing two portfolio states.

    Args:
        ts: Reconciliation timestamp (UTC ISO string).
        status: ``OK``, ``WARN``, or ``FAIL``.
        checks: Individual check results.
        expected: Expected portfolio state (from executor memory).
        actual: Actual portfolio state (from persisted snapshot or exchange).
        equity_delta_pct: Relative equity difference (|expected − actual| / expected).
    """

    ts: str
    status: Literal["OK", "WARN", "FAIL"]
    checks: list[ReconciliationCheck] = field(default_factory=list)
    expected: PortfolioState | None = None
    actual: PortfolioState | None = None
    equity_delta_pct: float = 0.0


# ---------------------------------------------------------------------------
# Reconciliation function
# ---------------------------------------------------------------------------


def reconcile(
    expected: PortfolioState,
    actual: PortfolioState,
    equity_warn_pct: float = 0.005,
    equity_fail_pct: float = 0.02,
) -> ReconciliationReport:
    """Compare two portfolio states and produce a reconciliation report.

    Args:
        expected: State as tracked by the in-memory executor.
        actual: State from the persisted snapshot or a reference source.
        equity_warn_pct: Relative equity difference that triggers a WARNING.
        equity_fail_pct: Relative equity difference that triggers a FAILURE.

    Returns:
        :class:`ReconciliationReport` with status and check details.
    """
    checks: list[ReconciliationCheck] = []
    ts = datetime.now(UTC).isoformat()

    # --- Equity check ---
    equity_delta = abs(expected.equity - actual.equity)
    equity_delta_pct = equity_delta / max(expected.equity, 1.0)

    if equity_delta_pct >= equity_fail_pct:
        checks.append(ReconciliationCheck(
            name="equity",
            passed=False,
            severity="fail",
            detail=(
                f"Equity gap {equity_delta_pct:.2%}: "
                f"expected={expected.equity:.2f}, actual={actual.equity:.2f}"
            ),
        ))
    elif equity_delta_pct >= equity_warn_pct:
        checks.append(ReconciliationCheck(
            name="equity",
            passed=False,
            severity="warn",
            detail=(
                f"Minor equity drift {equity_delta_pct:.3%}: "
                f"expected={expected.equity:.2f}, actual={actual.equity:.2f}"
            ),
        ))
    else:
        checks.append(ReconciliationCheck(
            name="equity",
            passed=True,
            severity="warn",
            detail=f"Equity delta {equity_delta_pct:.4%} — within tolerance",
        ))

    # --- Open positions check ---
    expected_syms = set(expected.open_symbols)
    actual_syms = set(actual.open_symbols)
    if expected_syms != actual_syms:
        missing = expected_syms - actual_syms
        extra = actual_syms - expected_syms
        checks.append(ReconciliationCheck(
            name="open_positions",
            passed=False,
            severity="fail",
            detail=(
                f"Position mismatch: missing={missing or '∅'}, extra={extra or '∅'}"
            ),
        ))
    else:
        checks.append(ReconciliationCheck(
            name="open_positions",
            passed=True,
            severity="warn",
            detail=f"Open positions match: {expected_syms or '∅'}",
        ))

    # --- Trade count check ---
    if expected.n_trades != actual.n_trades:
        checks.append(ReconciliationCheck(
            name="trade_count",
            passed=False,
            severity="warn",
            detail=(
                f"Trade count mismatch: "
                f"expected={expected.n_trades}, actual={actual.n_trades}"
            ),
        ))
    else:
        checks.append(ReconciliationCheck(
            name="trade_count",
            passed=True,
            severity="warn",
            detail=f"Trade count matches: {expected.n_trades}",
        ))

    # --- Deployed notional check ---
    notional_delta_pct = (
        abs(expected.deployed_usd - actual.deployed_usd) / max(expected.deployed_usd, 1.0)
        if expected.deployed_usd > 0
        else 0.0
    )
    if notional_delta_pct > 0.01:
        checks.append(ReconciliationCheck(
            name="deployed_notional",
            passed=False,
            severity="warn",
            detail=(
                f"Notional drift {notional_delta_pct:.2%}: "
                f"expected={expected.deployed_usd:.0f}, actual={actual.deployed_usd:.0f}"
            ),
        ))
    else:
        checks.append(ReconciliationCheck(
            name="deployed_notional",
            passed=True,
            severity="warn",
            detail="Deployed notional within tolerance",
        ))

    # --- Determine overall status ---
    has_fail = any(not c.passed and c.severity == "fail" for c in checks)
    has_warn = any(not c.passed for c in checks)
    status: Literal["OK", "WARN", "FAIL"] = (
        "FAIL" if has_fail else ("WARN" if has_warn else "OK")
    )

    return ReconciliationReport(
        ts=ts,
        status=status,
        checks=checks,
        expected=expected,
        actual=actual,
        equity_delta_pct=equity_delta_pct,
    )


# ---------------------------------------------------------------------------
# Helpers to load state from persisted files
# ---------------------------------------------------------------------------


def load_latest_snapshot(equity_jsonl: Path) -> PortfolioState | None:
    """Read the last equity snapshot from the equity.jsonl log.

    Args:
        equity_jsonl: Path to ``data/paper/equity.jsonl``.

    Returns:
        :class:`PortfolioState` from the last line, or ``None`` if file is empty.
    """
    if not equity_jsonl.exists():
        return None
    last: dict | None = None
    with open(equity_jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                last = json.loads(line)
    if last is None:
        return None
    return PortfolioState(
        ts=last.get("ts", ""),
        cash=float(last.get("cash", 0.0)),
        deployed_usd=float(last.get("deployed_usd", 0.0)),
        equity=float(last.get("equity", 0.0)),
        open_symbols=[],
        n_trades=0,
    )


def load_positions_snapshot(positions_json: Path) -> PortfolioState | None:
    """Read open positions from ``positions.json``.

    Args:
        positions_json: Path to ``data/paper/positions.json``.

    Returns:
        Partial :class:`PortfolioState` with open symbols and deployed notional.
    """
    if not positions_json.exists():
        return None
    data = json.loads(positions_json.read_text())
    deployed = sum(v.get("notional_usd", 0.0) for v in data.values())
    return PortfolioState(
        ts=datetime.now(UTC).isoformat(),
        cash=0.0,
        deployed_usd=deployed,
        equity=deployed,
        open_symbols=list(data.keys()),
        n_trades=0,
    )
