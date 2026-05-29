"""Unit tests for src/monitoring/session.py and scripts/paper_reset.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.monitoring.session import (
    SessionCheck,
    SessionCheckReport,
    SessionMetadata,
    create_session,
    load_session,
    run_session_checks,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_equity(
    path: Path,
    n_bars: int = 15,
    start: float = 10_000.0,
    monotone: bool = True,
    gap_days: int | None = None,
) -> None:
    """Write a synthetic equity.jsonl."""
    rows = []
    equity = start
    for i in range(n_bars):
        equity *= 1.001
        if gap_days is not None and i == n_bars // 2:
            day_offset = i + gap_days
        else:
            day_offset = i
        # Use day_offset to create large gaps if requested
        ts = f"2024-01-{(day_offset % 28) + 1:02d}T00:00:00+00:00"
        if not monotone and i == 3:
            ts = "2024-01-01T00:00:00+00:00"  # duplicate → non-monotone
        rows.append({
            "ts": ts,
            "cash": equity * 0.6,
            "deployed_usd": equity * 0.4,
            "equity": equity,
            "n_open": 1,
            "daily_funding": 3.0 if i > 0 else 0.0,
        })
    path.write_text("\n".join(json.dumps(r) for r in rows))


def _write_trades(path: Path, n: int = 2, funding_per_trade: float = 48.0) -> None:
    """Write a synthetic trades.jsonl."""
    trades = [
        {
            "symbol": "BTC/USDT",
            "entry_ts": "2024-01-01T00:00:00+00:00",
            "exit_ts": f"2024-01-{i + 5:02d}T00:00:00+00:00",
            "hold_days": 4 + i,
            "notional_usd": 4000.0,
            "funding_income": funding_per_trade,
            "entry_cost": 6.2,
            "exit_cost": 6.2,
            "net_pnl": funding_per_trade - 6.2,
            "exit_reason": "time_stop",
        }
        for i in range(n)
    ]
    path.write_text("\n".join(json.dumps(t) for t in trades))


def _write_session(paper_dir: Path, mode: str = "offline") -> SessionMetadata:
    return create_session(
        paper_dir=paper_dir,
        mode=mode,  # type: ignore[arg-type]
        initial_equity=10_000.0,
        start_date="2024-01-01",
        end_date="2024-03-01",
    )


# ---------------------------------------------------------------------------
# SessionMetadata: create + load
# ---------------------------------------------------------------------------


def test_create_session_writes_json(tmp_path: Path) -> None:
    meta = _write_session(tmp_path)
    path = tmp_path / "session.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["session_id"] == meta.session_id
    assert data["mode"] == "offline"
    assert data["initial_equity"] == 10_000.0
    assert data["parameters_frozen"] is True
    assert data["phase"] == "V2-P3c"
    assert data["strategy_version"] == "funding_carry"


def test_create_session_id_contains_mode(tmp_path: Path) -> None:
    meta = _write_session(tmp_path, mode="mock")
    assert "mock" in meta.session_id


def test_load_session_returns_metadata(tmp_path: Path) -> None:
    created = _write_session(tmp_path)
    loaded = load_session(tmp_path)
    assert loaded is not None
    assert loaded.session_id == created.session_id
    assert loaded.mode == created.mode
    assert loaded.initial_equity == created.initial_equity


def test_load_session_missing_returns_none(tmp_path: Path) -> None:
    assert load_session(tmp_path) is None


def test_load_session_extra_fields_ignored(tmp_path: Path) -> None:
    """Forward-compat: extra JSON keys don't raise."""
    data = {
        "session_id": "test123_offline",
        "created_at": "2024-01-01T00:00:00+00:00",
        "mode": "offline",
        "initial_equity": 10_000.0,
        "unknown_future_field": "should_be_ignored",
    }
    (tmp_path / "session.json").write_text(json.dumps(data))
    loaded = load_session(tmp_path)
    assert loaded is not None
    assert loaded.session_id == "test123_offline"


# ---------------------------------------------------------------------------
# SessionCheckReport.overall_status
# ---------------------------------------------------------------------------


def test_report_overall_status_worst() -> None:
    report = SessionCheckReport(
        ts="2024-01-01T00:00:00+00:00",
        checks=[
            SessionCheck("a", "OK", "fine"),
            SessionCheck("b", "WARN", "suspicious"),
            SessionCheck("c", "SKIPPED", "no data"),
        ],
    )
    assert report.overall_status == "WARN"


def test_report_overall_status_all_skipped() -> None:
    report = SessionCheckReport(
        ts="2024-01-01T00:00:00+00:00",
        checks=[SessionCheck("a", "SKIPPED", "no data")],
    )
    assert report.overall_status == "SKIPPED"


# ---------------------------------------------------------------------------
# run_session_checks: check_session_metadata_present
# ---------------------------------------------------------------------------


def test_session_metadata_absent_gives_warn(tmp_path: Path) -> None:
    report = run_session_checks(tmp_path)
    meta_check = next(c for c in report.checks if c.name == "session_metadata_present")
    assert meta_check.status == "WARN"
    assert "absent" in meta_check.detail.lower()


def test_session_metadata_present_gives_ok(tmp_path: Path) -> None:
    _write_session(tmp_path)
    report = run_session_checks(tmp_path)
    meta_check = next(c for c in report.checks if c.name == "session_metadata_present")
    assert meta_check.status == "OK"


# ---------------------------------------------------------------------------
# run_session_checks: equity_timeline_monotonicity
# ---------------------------------------------------------------------------


def test_equity_monotone_gives_ok(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl", monotone=True)
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "equity_timeline_monotonicity")
    assert check.status == "OK"


def test_equity_non_monotone_gives_alert(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl", monotone=False)
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "equity_timeline_monotonicity")
    assert check.status == "ALERT"
    assert "non-monotone" in check.detail.lower()


def test_equity_missing_skips_timeline(tmp_path: Path) -> None:
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "equity_timeline_monotonicity")
    assert check.status == "SKIPPED"


# ---------------------------------------------------------------------------
# run_session_checks: large_time_gap
# ---------------------------------------------------------------------------


def test_large_gap_detected(tmp_path: Path) -> None:
    """Write equity with a gap > 7 days in the middle."""
    rows = []
    # Jan 01
    rows.append({
        "ts": "2024-01-01T00:00:00+00:00",
        "cash": 6000.0, "deployed_usd": 4000.0, "equity": 10000.0,
        "n_open": 0, "daily_funding": 0.0,
    })
    # Jan 20 — 19-day gap
    rows.append({
        "ts": "2024-01-20T00:00:00+00:00",
        "cash": 6010.0, "deployed_usd": 4000.0, "equity": 10010.0,
        "n_open": 0, "daily_funding": 0.0,
    })
    (tmp_path / "equity.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "large_time_gap")
    assert check.status == "WARN"
    assert "19" in check.detail or "days" in check.detail.lower()


def test_no_large_gap_gives_ok(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl", n_bars=10)
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "large_time_gap")
    assert check.status == "OK"


# ---------------------------------------------------------------------------
# run_session_checks: equity_reset_detection
# ---------------------------------------------------------------------------


def test_equity_reset_detected(tmp_path: Path) -> None:
    """Equity rises significantly then returns near start — suspicious."""
    rows = []
    # Day 0: initial equity at exactly 10 000 (the first recorded value)
    rows.append({
        "ts": "2024-01-01T00:00:00+00:00",
        "cash": 6_000.0, "deployed_usd": 4_000.0,
        "equity": 10_000.0, "n_open": 0, "daily_funding": 0.0,
    })
    equity = 10_000.0
    for i in range(1, 21):
        if i <= 10:
            equity += 250.0  # rises to 12 500 by i=10
        else:
            equity = 10_003.0  # back near start (0.03% of 10 000 → within 0.5%)
        rows.append({
            "ts": f"2024-01-{i + 1:02d}T00:00:00+00:00",
            "cash": equity * 0.6, "deployed_usd": equity * 0.4,
            "equity": equity, "n_open": 0, "daily_funding": 0.0,
        })
    (tmp_path / "equity.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "equity_reset_detection")
    assert check.status == "WARN"
    assert "reset" in check.detail.lower() or "appended" in check.detail.lower()


def test_equity_no_reset_gives_ok(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl", n_bars=15)
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "equity_reset_detection")
    assert check.status == "OK"


# ---------------------------------------------------------------------------
# run_session_checks: funding_scope_consistency
# ---------------------------------------------------------------------------


def test_funding_consistent_gives_ok(tmp_path: Path) -> None:
    """equity.jsonl daily_funding total ≈ trades funding_income total."""
    # 2 trades × 48 USD = 96 USD funding
    _write_trades(tmp_path / "trades.jsonl", n=2, funding_per_trade=48.0)
    # Write equity with matching daily_funding total
    rows = []
    equity = 10_000.0
    for i in range(20):
        daily_f = 4.8  # 4.8 * 20 = 96
        equity += daily_f
        rows.append({
            "ts": f"2024-01-{i + 1:02d}T00:00:00+00:00",
            "cash": equity * 0.6, "deployed_usd": equity * 0.4,
            "equity": equity, "n_open": 0, "daily_funding": daily_f,
        })
    (tmp_path / "equity.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "funding_scope_consistency")
    assert check.status == "OK"


def test_funding_inconsistent_gives_warn(tmp_path: Path) -> None:
    """equity.jsonl total >> trades total → suspicious (possible mixed sessions)."""
    _write_trades(tmp_path / "trades.jsonl", n=2, funding_per_trade=48.0)
    # equity shows 3× more funding than trades
    rows = []
    equity = 10_000.0
    for i in range(20):
        daily_f = 15.0  # 15 * 20 = 300, expected is 96
        equity += daily_f
        rows.append({
            "ts": f"2024-01-{i + 1:02d}T00:00:00+00:00",
            "cash": equity * 0.6, "deployed_usd": equity * 0.4,
            "equity": equity, "n_open": 0, "daily_funding": daily_f,
        })
    (tmp_path / "equity.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "funding_scope_consistency")
    assert check.status == "WARN"


# ---------------------------------------------------------------------------
# run_session_checks: trades_equity_date_range
# ---------------------------------------------------------------------------


def test_trades_within_equity_range_ok(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl", n_bars=28)
    _write_trades(tmp_path / "trades.jsonl", n=2)
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "trades_equity_date_range")
    assert check.status == "OK"


def test_trades_outside_equity_range_warn(tmp_path: Path) -> None:
    """Trade exit_ts is beyond equity date range."""
    _write_equity(tmp_path / "equity.jsonl", n_bars=5)
    # Trade exits in 2025 — far outside Jan 2024 equity range
    trade = {
        "symbol": "BTC/USDT",
        "entry_ts": "2024-01-01T00:00:00+00:00",
        "exit_ts": "2025-06-01T00:00:00+00:00",
        "hold_days": 21,
        "notional_usd": 4000.0,
        "funding_income": 48.0,
        "entry_cost": 6.2,
        "exit_cost": 6.2,
        "net_pnl": 35.6,
        "exit_reason": "time_stop",
    }
    (tmp_path / "trades.jsonl").write_text(json.dumps(trade))
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "trades_equity_date_range")
    assert check.status == "WARN"
    assert "1 trade" in check.detail


# ---------------------------------------------------------------------------
# run_session_checks: clean session gives overall OK
# ---------------------------------------------------------------------------


def test_clean_session_overall_ok(tmp_path: Path) -> None:
    """A properly initialised session with consistent data → overall OK or WARN."""
    _write_session(tmp_path)
    _write_equity(tmp_path / "equity.jsonl", n_bars=20)
    _write_trades(tmp_path / "trades.jsonl", n=0)  # no trades → funding skipped
    # Create decisions.jsonl so decisions_file_absent doesn't trigger WARN
    (tmp_path / "decisions.jsonl").write_text("")
    report = run_session_checks(tmp_path)
    # session_metadata OK, equity checks OK, funding SKIPPED (no trades)
    assert report.overall_status in ("OK", "SKIPPED")
    meta_check = next(c for c in report.checks if c.name == "session_metadata_present")
    assert meta_check.status == "OK"


# ---------------------------------------------------------------------------
# paper_reset: archive without permanent deletion
# ---------------------------------------------------------------------------


def test_paper_reset_archives_files(tmp_path: Path) -> None:
    """Reset must copy files to archive and remove originals."""
    from scripts.paper_reset import archive_and_reset

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    (paper_dir / "equity.jsonl").write_text('{"ts":"2024-01-01","equity":10000}\n')
    (paper_dir / "positions.json").write_text("{}")

    archive_root = tmp_path / "archive"
    dest = archive_and_reset(paper_dir=paper_dir, archive_root=archive_root, auto_confirm=True)

    assert dest is not None
    assert dest.exists()
    # Archived files must be present
    assert (dest / "equity.jsonl").exists()
    assert (dest / "positions.json").exists()
    # Original paper dir must be recreated empty
    assert paper_dir.exists()
    assert list(paper_dir.iterdir()) == []


def test_paper_reset_no_permanent_deletion(tmp_path: Path) -> None:
    """Data must survive in archive even after reset."""
    from scripts.paper_reset import archive_and_reset

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    content = '{"ts":"2024-01-01","equity":10350}\n'
    (paper_dir / "equity.jsonl").write_text(content)

    archive_root = tmp_path / "archive"
    dest = archive_and_reset(paper_dir=paper_dir, archive_root=archive_root, auto_confirm=True)

    assert dest is not None
    recovered = (dest / "equity.jsonl").read_text()
    assert recovered == content


def test_paper_reset_empty_dir_returns_none(tmp_path: Path) -> None:
    """Resetting an empty dir creates it and returns None (nothing to archive)."""
    from scripts.paper_reset import archive_and_reset

    paper_dir = tmp_path / "paper"
    archive_root = tmp_path / "archive"
    result = archive_and_reset(paper_dir=paper_dir, archive_root=archive_root, auto_confirm=True)

    assert result is None
    assert paper_dir.exists()


def test_paper_reset_confirm_env_skips_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PAPER_RESET_CONFIRM=1 must not require user input."""
    from scripts.paper_reset import archive_and_reset

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    (paper_dir / "equity.jsonl").write_text("{}\n")

    archive_root = tmp_path / "archive"
    # auto_confirm=True simulates PAPER_RESET_CONFIRM=1
    dest = archive_and_reset(paper_dir=paper_dir, archive_root=archive_root, auto_confirm=True)
    assert dest is not None


# ---------------------------------------------------------------------------
# MonitoringStatus now includes session_status + session_reasons
# ---------------------------------------------------------------------------


def test_monitoring_status_has_session_fields(tmp_path: Path) -> None:
    from src.monitoring.status import generate_monitoring_status

    status = generate_monitoring_status(tmp_path)
    assert hasattr(status, "session_status")
    assert hasattr(status, "session_reasons")
    assert status.session_status in ("OK", "WARN", "ALERT", "SKIPPED")
    assert isinstance(status.session_reasons, list)


def test_monitoring_status_session_warn_without_json(tmp_path: Path) -> None:
    """Missing session.json → session_status == WARN."""
    from src.monitoring.status import generate_monitoring_status

    status = generate_monitoring_status(tmp_path)
    assert status.session_status == "WARN"


def test_monitoring_status_global_not_affected_by_session(tmp_path: Path) -> None:
    """Session checks must not change global_status (kept for backward compat)."""
    from src.monitoring.status import generate_monitoring_status

    # No data at all → global should be SKIPPED even if session.json is absent
    status = generate_monitoring_status(tmp_path)
    assert status.global_status == "SKIPPED"


# ---------------------------------------------------------------------------
# PaperSession now includes session metadata
# ---------------------------------------------------------------------------


def test_paper_session_includes_session_metadata(tmp_path: Path) -> None:
    from src.monitoring.dashboard import load_paper_session

    _write_session(tmp_path)
    session = load_paper_session(tmp_path)
    assert session.session is not None
    assert session.session.mode == "offline"


def test_paper_session_session_none_when_missing(tmp_path: Path) -> None:
    from src.monitoring.dashboard import load_paper_session

    session = load_paper_session(tmp_path)
    assert session.session is None


# ---------------------------------------------------------------------------
# run_session_checks: equity_rows_vs_unique_timestamps
# ---------------------------------------------------------------------------


def test_equity_rows_unique_timestamps_ok(tmp_path: Path) -> None:
    """Each row has a distinct timestamp → OK."""
    _write_equity(tmp_path / "equity.jsonl", n_bars=10, monotone=True)
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "equity_rows_vs_unique_timestamps")
    assert check.status == "OK"
    assert "1:1" in check.detail


def test_equity_rows_duplicate_timestamps_alert(tmp_path: Path) -> None:
    """Two rows with the same timestamp → ALERT (multi-symbol-per-day bug)."""
    rows = [
        {"ts": "2024-01-01T00:00:00+00:00", "equity": 10000.0,
         "cash": 6000.0, "deployed_usd": 4000.0, "n_open": 1, "daily_funding": 0.0},
        {"ts": "2024-01-01T00:00:00+00:00", "equity": 10001.0,
         "cash": 6001.0, "deployed_usd": 4000.0, "n_open": 1, "daily_funding": 1.0},
        {"ts": "2024-01-02T00:00:00+00:00", "equity": 10002.0,
         "cash": 6002.0, "deployed_usd": 4000.0, "n_open": 1, "daily_funding": 2.0},
    ]
    (tmp_path / "equity.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "equity_rows_vs_unique_timestamps")
    assert check.status == "ALERT"
    assert "duplicate" in check.detail.lower()


# ---------------------------------------------------------------------------
# run_session_checks: no_activity_warning
# ---------------------------------------------------------------------------


def test_no_activity_warning_when_inactive(tmp_path: Path) -> None:
    """Many equity bars but zero funding and no trades → WARN."""
    rows = [
        {
            "ts": f"2024-01-{i + 1:02d}T00:00:00+00:00",
            "cash": 10000.0, "deployed_usd": 0.0, "equity": 10000.0,
            "n_open": 0, "daily_funding": 0.0,
        }
        for i in range(30)
    ]
    (tmp_path / "equity.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    # No trades.jsonl
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "no_activity_warning")
    assert check.status == "WARN"
    assert "zero" in check.detail.lower() or "inactive" in check.detail.lower()


def test_no_activity_ok_when_trades_present(tmp_path: Path) -> None:
    """Activity detected via funding → OK."""
    rows = [
        {
            "ts": f"2024-01-{i + 1:02d}T00:00:00+00:00",
            "cash": 10000.0 + i * 5.0, "deployed_usd": 4000.0,
            "equity": 14000.0 + i * 5.0, "n_open": 1, "daily_funding": 5.0,
        }
        for i in range(30)
    ]
    (tmp_path / "equity.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "no_activity_warning")
    assert check.status == "OK"


def test_no_activity_skipped_few_rows(tmp_path: Path) -> None:
    """< 30 rows → SKIPPED (too few bars to assess)."""
    _write_equity(tmp_path / "equity.jsonl", n_bars=5)
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "no_activity_warning")
    assert check.status == "SKIPPED"


# ---------------------------------------------------------------------------
# run_session_checks: decisions_file_absent
# ---------------------------------------------------------------------------


def test_decisions_file_absent_gives_warn(tmp_path: Path) -> None:
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "decisions_file_absent")
    assert check.status == "WARN"
    assert "decisions.jsonl" in check.detail


def test_decisions_file_present_gives_ok(tmp_path: Path) -> None:
    decisions = [
        {"ts": "2024-01-01T00:00:00+00:00", "symbol": "BTC/USDT",
         "action": "NO_TRADE", "reason": "low_funding"},
    ]
    (tmp_path / "decisions.jsonl").write_text(
        "\n".join(json.dumps(d) for d in decisions)
    )
    report = run_session_checks(tmp_path)
    check = next(c for c in report.checks if c.name == "decisions_file_absent")
    assert check.status == "OK"
    assert "1" in check.detail
