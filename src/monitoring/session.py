"""Session metadata and data consistency checks for V2-P6 paper trading.

Provides session lifecycle management (session.json) and read-only data
consistency checks that detect probable mixed-session data in data/paper/.

None of these functions modify strategy parameters, accounting, or positions.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from loguru import logger

SessionCheckStatus = Literal["OK", "WARN", "ALERT", "SKIPPED"]

_SESSION_FILENAME = "session.json"


# ---------------------------------------------------------------------------
# Session metadata
# ---------------------------------------------------------------------------


@dataclass
class SessionMetadata:
    """Metadata for a single paper trading session.

    Args:
        session_id: Unique identifier (timestamp + mode).
        created_at: UTC ISO creation timestamp.
        mode: Data source mode used for this session.
        initial_equity: Starting equity in USD.
        phase: V2 phase tag (default V2-P3c).
        strategy_version: Strategy name (default funding_carry).
        parameters_frozen: Whether P3c params are locked.
        source: How this session was created.
        start_date: Optional replay start date (ISO string).
        end_date: Optional replay end date (ISO string).
        notes: Free-form notes.
    """

    session_id: str
    created_at: str
    mode: Literal["mock", "offline", "live_stub"]
    initial_equity: float
    phase: str = "V2-P3c"
    strategy_version: str = "funding_carry"
    parameters_frozen: bool = True
    source: Literal["manual", "reset", "archive"] = "manual"
    start_date: str | None = None
    end_date: str | None = None
    notes: str = ""


def create_session(
    paper_dir: Path,
    mode: Literal["mock", "offline", "live_stub"],
    initial_equity: float,
    start_date: str | None = None,
    end_date: str | None = None,
    source: Literal["manual", "reset", "archive"] = "manual",
    notes: str = "",
) -> SessionMetadata:
    """Create and persist a new session.json.

    Should only be called when session.json does not already exist, to avoid
    overwriting metadata for an ongoing session.

    Args:
        paper_dir: Directory where session.json will be written.
        mode: Data source mode (mock / offline / live_stub).
        initial_equity: Starting portfolio cash in USD.
        start_date: Optional replay start date (ISO string, e.g. ``"2024-01-01"``).
        end_date: Optional replay end date (ISO string).
        source: Creation trigger (manual / reset / archive).
        notes: Optional free-form notes.

    Returns:
        The created :class:`SessionMetadata`.
    """
    ts = datetime.now(UTC)
    session_id = f"{ts.strftime('%Y%m%d_%H%M%S')}_{mode}"
    meta = SessionMetadata(
        session_id=session_id,
        created_at=ts.isoformat(),
        mode=mode,
        initial_equity=initial_equity,
        start_date=start_date,
        end_date=end_date,
        source=source,
        notes=notes,
    )
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / _SESSION_FILENAME).write_text(json.dumps(asdict(meta), indent=2))
    logger.info("Session created: {} (mode={})", session_id, mode)
    return meta


def load_session(paper_dir: Path) -> SessionMetadata | None:
    """Load session.json if it exists.

    Args:
        paper_dir: Directory containing session.json.

    Returns:
        :class:`SessionMetadata` or ``None`` if the file is absent or unreadable.
    """
    path = paper_dir / _SESSION_FILENAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        valid_fields = {f.name for f in dataclasses.fields(SessionMetadata)}
        return SessionMetadata(**{k: v for k, v in data.items() if k in valid_fields})
    except Exception as exc:
        logger.warning("Cannot parse session.json: {}", exc)
        return None


# ---------------------------------------------------------------------------
# Session check data types
# ---------------------------------------------------------------------------


@dataclass
class SessionCheck:
    """Result of a single data consistency check.

    Args:
        name: Machine-readable check name.
        status: One of OK / WARN / ALERT / SKIPPED.
        detail: Human-readable explanation.
    """

    name: str
    status: SessionCheckStatus
    detail: str


@dataclass
class SessionCheckReport:
    """Aggregated result of all session consistency checks.

    Args:
        ts: UTC ISO timestamp of this report.
        checks: Individual check results.
    """

    ts: str
    checks: list[SessionCheck]

    @property
    def overall_status(self) -> SessionCheckStatus:
        """Worst status across all checks (ALERT > WARN > OK > SKIPPED)."""
        order: dict[str, int] = {"ALERT": 0, "WARN": 1, "OK": 2, "SKIPPED": 3}
        worst: SessionCheckStatus = "SKIPPED"
        for c in self.checks:
            if order.get(c.status, 99) < order.get(worst, 99):
                worst = c.status
        return worst


# ---------------------------------------------------------------------------
# Public runner
# ---------------------------------------------------------------------------


def run_session_checks(paper_dir: Path) -> SessionCheckReport:
    """Run all data consistency checks on paper session data.

    Read-only: never modifies any files.

    Checks performed:
    1. session_metadata_present — session.json exists and is readable.
    2. equity_timeline_monotonicity — timestamps in equity.jsonl are strictly
       increasing (ALERT on violation).
    3. large_time_gap — no gap > 7 days between consecutive bars.
    4. equity_reset_detection — equity does not return near start after a
       significant peak (symptom of appended sessions).
    5. funding_scope_consistency — total daily_funding in equity.jsonl is
       consistent with trades.jsonl + positions.json funding totals.
    6. trades_equity_date_range — trade exit timestamps fall within the equity
       date range.
    7. equity_rows_vs_unique_timestamps — row count matches unique timestamp
       count (ALERT if duplicates detected, indicates multi-symbol-per-day bug).
    8. no_activity_warning — warns if many bars elapsed with zero funding and
       no trades (possible stalled session).
    9. decisions_file_absent — warns if decisions.jsonl is not present.

    Args:
        paper_dir: Directory containing paper trading data files.

    Returns:
        :class:`SessionCheckReport` with all check results.
    """
    ts = datetime.now(UTC).isoformat()
    checks: list[SessionCheck] = []

    # 1. Metadata
    checks.append(_check_session_metadata(paper_dir))

    # 2–4. Timeline checks (require equity.jsonl)
    equity_path = paper_dir / "equity.jsonl"
    if not equity_path.exists():
        for name in (
            "equity_timeline_monotonicity",
            "large_time_gap",
            "equity_reset_detection",
            "equity_rows_vs_unique_timestamps",
        ):
            checks.append(SessionCheck(name, "SKIPPED", "equity.jsonl not found"))
    else:
        rows = _load_equity_rows(equity_path)
        if len(rows) < 2:
            for name in (
                "equity_timeline_monotonicity",
                "large_time_gap",
                "equity_reset_detection",
                "equity_rows_vs_unique_timestamps",
            ):
                checks.append(
                    SessionCheck(
                        name,
                        "SKIPPED",
                        f"insufficient data ({len(rows)} bar(s) — need ≥ 2)",
                    )
                )
        else:
            checks.append(_check_timeline_monotonicity(rows))
            checks.append(_check_large_time_gap(rows))
            checks.append(_check_equity_reset(rows))
            checks.append(_check_equity_rows_vs_unique_timestamps(rows))

    # 5. Funding consistency
    checks.append(_check_funding_consistency(paper_dir))

    # 6. Trades date range
    checks.append(_check_trades_date_range(paper_dir))

    # 7. No-activity warning
    checks.append(_check_no_activity_warning(paper_dir))

    # 8. Decisions file absent
    checks.append(_check_decisions_file_absent(paper_dir))

    return SessionCheckReport(ts=ts, checks=checks)


# ---------------------------------------------------------------------------
# Internal check implementations
# ---------------------------------------------------------------------------


def _load_equity_rows(equity_jsonl: Path) -> list[dict]:
    rows: list[dict] = []
    with open(equity_jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _check_session_metadata(paper_dir: Path) -> SessionCheck:
    path = paper_dir / _SESSION_FILENAME
    if not path.exists():
        return SessionCheck(
            "session_metadata_present",
            "WARN",
            "session.json absent — run 'make paper-reset' then restart to create a clean session",
        )
    try:
        data = json.loads(path.read_text())
        sid = data.get("session_id", "unknown")
        mode = data.get("mode", "unknown")
        created = str(data.get("created_at", "unknown"))[:10]
        return SessionCheck(
            "session_metadata_present",
            "OK",
            f"session_id={sid} mode={mode} created={created}",
        )
    except Exception as exc:
        return SessionCheck(
            "session_metadata_present",
            "WARN",
            f"session.json unreadable: {exc}",
        )


def _check_timeline_monotonicity(rows: list[dict]) -> SessionCheck:
    timestamps = [str(r.get("ts", "")) for r in rows if r.get("ts")]
    violations = sum(
        1 for i in range(1, len(timestamps)) if timestamps[i] <= timestamps[i - 1]
    )
    if violations:
        return SessionCheck(
            "equity_timeline_monotonicity",
            "ALERT",
            f"{violations} non-monotone timestamp(s) detected — equity.jsonl has duplicate or "
            "out-of-order rows (multi-symbol-per-day bug or mixed sessions)",
        )
    return SessionCheck(
        "equity_timeline_monotonicity",
        "OK",
        f"{len(timestamps)} timestamps strictly increasing",
    )


def _check_large_time_gap(rows: list[dict], max_gap_days: int = 7) -> SessionCheck:
    parsed: list[datetime] = []
    for r in rows:
        ts_str = str(r.get("ts", ""))
        if ts_str:
            try:
                parsed.append(
                    datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                )
            except ValueError:
                pass

    if len(parsed) < 2:
        return SessionCheck(
            "large_time_gap", "SKIPPED", "< 2 parseable timestamps"
        )

    max_gap = max(
        (parsed[i] - parsed[i - 1]).total_seconds() / 86400
        for i in range(1, len(parsed))
    )
    if max_gap > max_gap_days:
        return SessionCheck(
            "large_time_gap",
            "WARN",
            f"Max gap = {max_gap:.1f} days (threshold {max_gap_days}d)"
            " — possible session boundary or data hole",
        )
    return SessionCheck(
        "large_time_gap",
        "OK",
        f"Max gap = {max_gap:.1f} days",
    )


def _check_equity_reset(rows: list[dict]) -> SessionCheck:
    """Detect equity returning near start value after a significant peak."""
    equities: list[float] = []
    for r in rows:
        eq = r.get("equity")
        if eq is not None:
            try:
                equities.append(float(eq))
            except (ValueError, TypeError):
                pass

    if len(equities) < 10:
        return SessionCheck(
            "equity_reset_detection",
            "SKIPPED",
            f"< 10 equity values ({len(equities)} found)",
        )

    start_eq = equities[0]
    peak_eq = max(equities)
    latest_eq = equities[-1]

    peak_gain = (peak_eq - start_eq) / max(abs(start_eq), 1.0)
    drop_vs_start = abs(latest_eq - start_eq) / max(abs(start_eq), 1.0)

    # Suspicious: equity rose > 2% then returned within 0.5% of start value
    if peak_gain > 0.02 and drop_vs_start < 0.005:
        return SessionCheck(
            "equity_reset_detection",
            "WARN",
            f"Equity peaked at {peak_eq:.2f} (+{peak_gain:.1%} from start={start_eq:.2f}) "
            f"then returned near start (latest={latest_eq:.2f}) — possible appended sessions",
        )
    return SessionCheck(
        "equity_reset_detection",
        "OK",
        f"No reset detected (start={start_eq:.2f} peak={peak_eq:.2f} latest={latest_eq:.2f})",
    )


def _check_funding_consistency(paper_dir: Path) -> SessionCheck:
    """Cross-check total funding in equity.jsonl vs trades.jsonl + positions.json."""
    equity_path = paper_dir / "equity.jsonl"
    trades_path = paper_dir / "trades.jsonl"

    if not equity_path.exists():
        return SessionCheck(
            "funding_scope_consistency", "SKIPPED", "equity.jsonl not found"
        )

    rows = _load_equity_rows(equity_path)
    total_daily = sum(float(r.get("daily_funding", 0.0)) for r in rows)

    if not trades_path.exists():
        return SessionCheck(
            "funding_scope_consistency",
            "SKIPPED",
            "trades.jsonl not found — cannot cross-check funding",
        )

    trade_rows: list[dict] = []
    with open(trades_path) as f:
        for line in f:
            line = line.strip()
            if line:
                trade_rows.append(json.loads(line))

    if not trade_rows:
        return SessionCheck(
            "funding_scope_consistency", "SKIPPED", "no completed trades to compare"
        )

    trades_funding = sum(float(t.get("funding_income", 0.0)) for t in trade_rows)

    open_funding = 0.0
    positions_path = paper_dir / "positions.json"
    if positions_path.exists():
        try:
            positions = json.loads(positions_path.read_text())
            for pos in positions.values():
                open_funding += float(pos.get("funding_collected", 0.0))
        except Exception:
            pass

    expected = trades_funding + open_funding
    if expected == 0.0:
        return SessionCheck(
            "funding_scope_consistency",
            "SKIPPED",
            "zero funding in trades/positions — cannot validate ratio",
        )

    ratio = abs(total_daily - expected) / max(abs(expected), 1.0)
    if ratio > 0.20:
        return SessionCheck(
            "funding_scope_consistency",
            "WARN",
            f"Funding equity.jsonl={total_daily:.2f} vs trades+positions={expected:.2f} "
            f"(Δ={ratio:.1%}) — possible mixed-session data",
        )
    return SessionCheck(
        "funding_scope_consistency",
        "OK",
        f"Funding equity.jsonl={total_daily:.2f} ≈ trades+positions={expected:.2f} (Δ={ratio:.1%})",
    )


def _check_trades_date_range(paper_dir: Path) -> SessionCheck:
    """Verify trade exit timestamps fall within the equity date range."""
    equity_path = paper_dir / "equity.jsonl"
    trades_path = paper_dir / "trades.jsonl"

    if not equity_path.exists() or not trades_path.exists():
        return SessionCheck(
            "trades_equity_date_range",
            "SKIPPED",
            "equity.jsonl or trades.jsonl not found",
        )

    rows = _load_equity_rows(equity_path)
    if not rows:
        return SessionCheck(
            "trades_equity_date_range", "SKIPPED", "no equity rows"
        )

    trade_rows: list[dict] = []
    with open(trades_path) as f:
        for line in f:
            line = line.strip()
            if line:
                trade_rows.append(json.loads(line))

    if not trade_rows:
        return SessionCheck(
            "trades_equity_date_range", "OK", "no completed trades to check"
        )

    eq_timestamps = [str(r.get("ts", "")) for r in rows if r.get("ts")]
    if not eq_timestamps:
        return SessionCheck(
            "trades_equity_date_range", "SKIPPED", "no timestamps in equity rows"
        )

    eq_start = min(eq_timestamps)
    eq_end = max(eq_timestamps)

    out_of_range = sum(
        1
        for t in trade_rows
        if t.get("exit_ts", "")
        and (
            str(t["exit_ts"]) < eq_start
            or str(t["exit_ts"]) > eq_end
        )
    )

    if out_of_range:
        return SessionCheck(
            "trades_equity_date_range",
            "WARN",
            f"{out_of_range} trade(s) with exit_ts outside equity range "
            f"[{eq_start[:10]}, {eq_end[:10]}] — possible session mixing",
        )
    return SessionCheck(
        "trades_equity_date_range",
        "OK",
        f"{len(trade_rows)} trade(s) within equity range [{eq_start[:10]}, {eq_end[:10]}]",
    )


def _check_equity_rows_vs_unique_timestamps(rows: list[dict]) -> SessionCheck:
    """Detect duplicate timestamps in equity.jsonl (multi-symbol-per-day bug)."""
    timestamps = [str(r.get("ts", "")) for r in rows if r.get("ts")]
    unique_ts = set(timestamps)
    duplicates = len(timestamps) - len(unique_ts)
    if duplicates > 0:
        return SessionCheck(
            "equity_rows_vs_unique_timestamps",
            "ALERT",
            f"{len(timestamps)} rows but only {len(unique_ts)} unique timestamps "
            f"({duplicates} duplicate(s)) — multi-symbol-per-day bug or mixed sessions",
        )
    return SessionCheck(
        "equity_rows_vs_unique_timestamps",
        "OK",
        f"{len(timestamps)} rows, {len(unique_ts)} unique timestamps (1:1 match)",
    )


def _check_no_activity_warning(paper_dir: Path) -> SessionCheck:
    """Warn if many equity bars elapsed with zero funding and no completed trades."""
    equity_path = paper_dir / "equity.jsonl"
    trades_path = paper_dir / "trades.jsonl"

    if not equity_path.exists():
        return SessionCheck(
            "no_activity_warning", "SKIPPED", "equity.jsonl not found"
        )

    rows = _load_equity_rows(equity_path)
    if len(rows) < 30:
        return SessionCheck(
            "no_activity_warning",
            "SKIPPED",
            f"< 30 equity rows ({len(rows)} found) — too few bars to assess activity",
        )

    total_funding = sum(float(r.get("daily_funding", 0.0)) for r in rows)

    n_trades = 0
    if trades_path.exists():
        with open(trades_path) as f:
            for line in f:
                if line.strip():
                    n_trades += 1

    if total_funding == 0.0 and n_trades == 0:
        return SessionCheck(
            "no_activity_warning",
            "WARN",
            f"{len(rows)} equity bars with zero total funding and no completed trades "
            "— strategy may be inactive (funding thresholds never met) or funding data missing",
        )
    return SessionCheck(
        "no_activity_warning",
        "OK",
        f"Activity detected: total_funding={total_funding:.4f}, trades={n_trades}",
    )


def _check_decisions_file_absent(paper_dir: Path) -> SessionCheck:
    """Warn if decisions.jsonl is absent (decision tracing not running)."""
    decisions_path = paper_dir / "decisions.jsonl"
    if not decisions_path.exists():
        return SessionCheck(
            "decisions_file_absent",
            "WARN",
            "decisions.jsonl not found — run with updated run_paper_once.py to enable "
            "per-decision tracing (allocator/overlay audit trail)",
        )
    # Count lines to give a useful detail
    n = 0
    with open(decisions_path) as f:
        for line in f:
            if line.strip():
                n += 1
    return SessionCheck(
        "decisions_file_absent",
        "OK",
        f"decisions.jsonl present ({n} decision(s) logged)",
    )
