"""Monitoring status aggregator — V2-P7.1.

Generates a structured ``monitoring_status.json`` in ``data/paper/`` by
combining accounting invariant checks, drift checks, and alerting status.
This file is the single source of truth for the global health of the paper
trading session.

Read-only with respect to PaperExecutor, strategy, parameters, and accounting.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from loguru import logger

from src.monitoring.drift import run_drift_checks
from src.monitoring.invariants import run_invariant_checks
from src.monitoring.session import run_session_checks

_STATUS_FILENAME = "monitoring_status.json"

# Combined status type covering both invariant (FAIL) and drift (ALERT) severity levels
AnyMonitorStatus = Literal["OK", "WARN", "ALERT", "FAIL", "SKIPPED"]


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class MonitoringStatus:
    """Snapshot of the full monitoring state at a given timestamp.

    Args:
        ts: UTC ISO timestamp of this status snapshot.
        global_status: Worst status across accounting, portfolio drift, and
            market drift subsystems.  Session checks are reported separately
            and do not affect ``global_status``.
        accounting_status: Overall accounting invariant status.
        portfolio_drift_status: Overall portfolio drift status.
        market_drift_status: Overall market drift status.
        session_status: Overall data consistency / session metadata status.
        alerting_status: Telegram alerting status (``"ENABLED"`` / ``"DISABLED"``).
        accounting_reasons: Per-check detail strings from invariant checks.
        portfolio_drift_reasons: Per-check detail strings from portfolio drift checks.
        market_drift_reasons: Per-check detail strings from market drift checks.
        session_reasons: Per-check detail strings from session consistency checks.
    """

    ts: str
    global_status: AnyMonitorStatus
    accounting_status: AnyMonitorStatus
    portfolio_drift_status: AnyMonitorStatus
    market_drift_status: AnyMonitorStatus
    session_status: AnyMonitorStatus
    alerting_status: Literal["ENABLED", "DISABLED"]
    accounting_reasons: list[str]
    portfolio_drift_reasons: list[str]
    market_drift_reasons: list[str]
    session_reasons: list[str]


# ---------------------------------------------------------------------------
# Status computation
# ---------------------------------------------------------------------------


def _worst(a: AnyMonitorStatus, b: AnyMonitorStatus) -> AnyMonitorStatus:
    """Return the more severe of two statuses."""
    order = {"ALERT": 0, "FAIL": 1, "WARN": 2, "OK": 3, "SKIPPED": 4}
    return a if order.get(a, 99) <= order.get(b, 99) else b


def generate_monitoring_status(
    paper_dir: Path,
    telegram_enabled: bool = False,
) -> MonitoringStatus:
    """Generate a monitoring status snapshot from current paper session data.

    Runs accounting invariants and drift checks, then aggregates into a single
    global status.  Does not modify any paper trading files.

    Args:
        paper_dir: Directory containing ``equity.jsonl``, ``positions.json``, etc.
        telegram_enabled: Whether the Telegram alerter is configured.

    Returns:
        :class:`MonitoringStatus` aggregating all subsystem statuses.
    """
    ts = datetime.now(UTC).isoformat()

    # --- Accounting invariants ---
    inv_report = run_invariant_checks(paper_dir)
    accounting_status: AnyMonitorStatus = inv_report.overall_status
    accounting_reasons = [
        f"{c.name}: [{c.status}] {c.detail}" for c in inv_report.checks
    ]

    # --- Drift checks ---
    drift_report = run_drift_checks(paper_dir)
    portfolio_drift_status = drift_report.portfolio_status
    market_drift_status = drift_report.market_status

    portfolio_drift_reasons = [
        f"{c.metric}: [{c.monitor_status}] {c.detail}" for c in drift_report.checks
    ]
    market_drift_reasons = [
        f"{c.metric}: [{c.monitor_status}] {c.detail}" for c in drift_report.market_checks
    ]

    # --- Session consistency checks ---
    session_report = run_session_checks(paper_dir)
    session_status: AnyMonitorStatus = session_report.overall_status
    session_reasons = [
        f"{c.name}: [{c.status}] {c.detail}" for c in session_report.checks
    ]

    # --- Global status (worst across accounting + drift subsystems only) ---
    # Session checks are informational and do not affect global_status so that
    # existing tests/alerting based on global_status are not disrupted.
    # Start from SKIPPED so that "all subsystems have no data" → SKIPPED, not OK.
    global_status: AnyMonitorStatus = "SKIPPED"
    for s in (accounting_status, portfolio_drift_status, market_drift_status):
        global_status = _worst(global_status, s)

    alerting_status: Literal["ENABLED", "DISABLED"] = (
        "ENABLED" if telegram_enabled else "DISABLED"
    )

    logger.debug(
        "Monitoring status generated: global={} accounting={} portfolio_drift={} "
        "market_drift={} session={}",
        global_status,
        accounting_status,
        portfolio_drift_status,
        market_drift_status,
        session_status,
    )

    return MonitoringStatus(
        ts=ts,
        global_status=global_status,
        accounting_status=accounting_status,
        portfolio_drift_status=portfolio_drift_status,
        market_drift_status=market_drift_status,
        session_status=session_status,
        alerting_status=alerting_status,
        accounting_reasons=accounting_reasons,
        portfolio_drift_reasons=portfolio_drift_reasons,
        market_drift_reasons=market_drift_reasons,
        session_reasons=session_reasons,
    )


def save_monitoring_status(paper_dir: Path, status: MonitoringStatus) -> Path:
    """Write the monitoring status to ``data/paper/monitoring_status.json``.

    Args:
        paper_dir: Directory where the status file will be written.
        status: The :class:`MonitoringStatus` to persist.

    Returns:
        Path to the written file.
    """
    paper_dir.mkdir(parents=True, exist_ok=True)
    out_path = paper_dir / _STATUS_FILENAME
    out_path.write_text(json.dumps(asdict(status), indent=2))
    logger.debug("Monitoring status written → {}", out_path)
    return out_path
