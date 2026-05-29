"""Accounting invariants monitoring — V2-P7.1.

Read-only checks against ``data/paper/`` outputs. Never modifies PaperExecutor or
any strategy, parameter, or accounting logic. Verifies internal consistency of the
equity.jsonl data written by the paper session.

Four checks:

1. **equity_balance** — equity ≈ cash + deployed_usd within tolerance
2. **cash_nonneg** — cash ≥ 0 at all times
3. **equity_positive** — equity > 0 at all times
4. **funding_sign** — daily_funding ≥ 0 on most active days (carry strategy)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from loguru import logger

MonitorStatus = Literal["OK", "WARN", "FAIL", "SKIPPED"]

_BALANCE_WARN_PCT = 0.1   # flag if |equity − (cash + deployed)| / equity > 0.1%
_BALANCE_FAIL_PCT = 1.0   # fail  if                                            > 1.0%
_FUNDING_WARN_PCT = 20.0  # flag  if > 20% of active days have negative funding
_CASH_TOL = 0.01          # $0.01 tolerance for floating-point rounding


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class InvariantCheck:
    """Result of a single accounting invariant check.

    Args:
        name: Identifier of the check.
        status: One of OK / WARN / FAIL / SKIPPED.
        detail: Human-readable explanation.
        observed_max_pct: Maximum percentage deviation observed (if applicable).
    """

    name: str
    status: MonitorStatus
    detail: str
    observed_max_pct: float | None = None


@dataclass
class InvariantReport:
    """Aggregated result of all accounting invariant checks.

    Args:
        ts: Report timestamp (UTC ISO string).
        checks: Individual check results.
    """

    ts: str
    checks: list[InvariantCheck] = field(default_factory=list)

    @property
    def overall_status(self) -> MonitorStatus:
        """Worst status across all checks (FAIL > WARN > OK > SKIPPED)."""
        if not self.checks:
            return "SKIPPED"
        statuses = [c.status for c in self.checks]
        if "FAIL" in statuses:
            return "FAIL"
        if "WARN" in statuses:
            return "WARN"
        if all(s == "SKIPPED" for s in statuses):
            return "SKIPPED"
        return "OK"


# ---------------------------------------------------------------------------
# File loader
# ---------------------------------------------------------------------------


def _load_equity_rows(equity_jsonl: Path) -> list[dict]:
    """Return parsed rows from equity.jsonl, oldest first."""
    if not equity_jsonl.exists():
        return []
    rows: list[dict] = []
    with open(equity_jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Individual invariant checks
# ---------------------------------------------------------------------------


def check_equity_balance(rows: list[dict]) -> InvariantCheck:
    """Verify equity ≈ cash + deployed_usd within tolerance on every row.

    Args:
        rows: Parsed equity.jsonl rows.

    Returns:
        :class:`InvariantCheck` with OK / WARN / FAIL / SKIPPED.
    """
    if not rows:
        return InvariantCheck("equity_balance", "SKIPPED", "No equity data available")

    max_violation = 0.0
    violation_count = 0
    for r in rows:
        eq = float(r.get("equity", 0.0))
        if eq <= 0:
            continue
        cash = float(r.get("cash", 0.0))
        deployed = float(r.get("deployed_usd", 0.0))
        pct_diff = abs(eq - (cash + deployed)) / eq * 100.0
        if pct_diff > _BALANCE_WARN_PCT:
            violation_count += 1
            max_violation = max(max_violation, pct_diff)

    if violation_count == 0:
        return InvariantCheck(
            "equity_balance",
            "OK",
            f"equity ≈ cash + deployed on all {len(rows)} rows (tolerance {_BALANCE_WARN_PCT}%)",
        )
    if max_violation > _BALANCE_FAIL_PCT:
        return InvariantCheck(
            "equity_balance",
            "FAIL",
            f"equity ≠ cash + deployed: max deviation {max_violation:.3f}% "
            f"on {violation_count}/{len(rows)} rows (limit {_BALANCE_FAIL_PCT}%)",
            observed_max_pct=max_violation,
        )
    return InvariantCheck(
        "equity_balance",
        "WARN",
        f"equity ≈ cash + deployed: max deviation {max_violation:.3f}% "
        f"on {violation_count}/{len(rows)} rows",
        observed_max_pct=max_violation,
    )


def check_cash_nonnegative(rows: list[dict]) -> InvariantCheck:
    """Verify cash ≥ 0 at all times (spot long-only cannot go short cash).

    Args:
        rows: Parsed equity.jsonl rows.

    Returns:
        :class:`InvariantCheck` with OK / FAIL / SKIPPED.
    """
    if not rows:
        return InvariantCheck("cash_nonneg", "SKIPPED", "No equity data available")

    neg = [r for r in rows if float(r.get("cash", 0.0)) < -_CASH_TOL]
    if neg:
        min_cash = min(float(r.get("cash", 0.0)) for r in neg)
        return InvariantCheck(
            "cash_nonneg",
            "FAIL",
            f"Cash negative on {len(neg)}/{len(rows)} rows, min = ${min_cash:.2f}",
        )
    return InvariantCheck("cash_nonneg", "OK", f"Cash ≥ 0 on all {len(rows)} rows")


def check_equity_positive(rows: list[dict]) -> InvariantCheck:
    """Verify equity > 0 at all times (strategy is not over-leveraged).

    Args:
        rows: Parsed equity.jsonl rows.

    Returns:
        :class:`InvariantCheck` with OK / FAIL / SKIPPED.
    """
    if not rows:
        return InvariantCheck("equity_positive", "SKIPPED", "No equity data available")

    nonpos = [r for r in rows if float(r.get("equity", 1.0)) <= 0]
    if nonpos:
        return InvariantCheck(
            "equity_positive",
            "FAIL",
            f"Equity ≤ 0 on {len(nonpos)}/{len(rows)} rows",
        )
    return InvariantCheck("equity_positive", "OK", f"Equity > 0 on all {len(rows)} rows")


def check_funding_sign_consistency(rows: list[dict]) -> InvariantCheck:
    """Verify daily_funding ≥ 0 on most days when positions are active.

    For a funding carry strategy that only enters when funding is positive,
    negative daily_funding on many active days indicates a problem.

    Args:
        rows: Parsed equity.jsonl rows.

    Returns:
        :class:`InvariantCheck` with OK / WARN / SKIPPED.
    """
    if not rows:
        return InvariantCheck("funding_sign", "SKIPPED", "No equity data available")

    active = [r for r in rows if float(r.get("deployed_usd", 0.0)) > 100.0]
    if not active:
        return InvariantCheck(
            "funding_sign",
            "SKIPPED",
            "No active positions (deployed_usd > $100) to check funding sign",
        )

    neg = [r for r in active if float(r.get("daily_funding", 0.0)) < -0.01]
    pct_neg = len(neg) / len(active) * 100.0
    if pct_neg > _FUNDING_WARN_PCT:
        return InvariantCheck(
            "funding_sign",
            "WARN",
            f"Funding negative on {pct_neg:.1f}% of active days "
            f"({len(neg)}/{len(active)}). "
            "Expected mostly positive for a carry strategy.",
        )
    return InvariantCheck(
        "funding_sign",
        "OK",
        f"Funding sign consistent: {pct_neg:.1f}% of active days have negative funding "
        f"({len(active)} active days total)",
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_invariant_checks(paper_dir: Path) -> InvariantReport:
    """Run all accounting invariant checks against the paper trading data.

    Args:
        paper_dir: Directory containing ``equity.jsonl``.

    Returns:
        :class:`InvariantReport` aggregating all check results.
    """
    equity_jsonl = paper_dir / "equity.jsonl"
    ts = datetime.now(UTC).isoformat()
    rows = _load_equity_rows(equity_jsonl)

    checks: list[InvariantCheck] = [
        check_equity_balance(rows),
        check_cash_nonnegative(rows),
        check_equity_positive(rows),
        check_funding_sign_consistency(rows),
    ]

    report = InvariantReport(ts=ts, checks=checks)
    logger.debug("Invariant checks: overall_status={}", report.overall_status)
    return report
