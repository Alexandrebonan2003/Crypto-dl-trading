"""Unit tests for src/monitoring/status.py."""
from __future__ import annotations

import json
from pathlib import Path

from src.monitoring.status import (
    MonitoringStatus,
    generate_monitoring_status,
    save_monitoring_status,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_equity(path: Path, n_bars: int = 5) -> None:
    rows = []
    equity = 10_000.0
    for i in range(n_bars):
        equity *= 1.001
        rows.append({
            "ts": f"2024-01-{i + 1:02d}T00:00:00+00:00",
            "cash": equity * 0.6,
            "deployed_usd": equity * 0.4,
            "equity": equity,
            "n_open": 1,
            "daily_funding": 2.4 if i > 0 else 0.0,
        })
    path.write_text("\n".join(json.dumps(r) for r in rows))


# ---------------------------------------------------------------------------
# generate_monitoring_status
# ---------------------------------------------------------------------------


def test_generate_returns_monitoring_status(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl")
    status = generate_monitoring_status(tmp_path)
    assert isinstance(status, MonitoringStatus)
    assert status.global_status in ("OK", "WARN", "ALERT", "FAIL", "SKIPPED")


def test_generate_no_data_returns_skipped(tmp_path: Path) -> None:
    status = generate_monitoring_status(tmp_path)
    # With no data all checks should be SKIPPED → global SKIPPED
    assert status.global_status == "SKIPPED"


def test_generate_telegram_disabled_by_default(tmp_path: Path) -> None:
    status = generate_monitoring_status(tmp_path, telegram_enabled=False)
    assert status.alerting_status == "DISABLED"


def test_generate_telegram_enabled(tmp_path: Path) -> None:
    status = generate_monitoring_status(tmp_path, telegram_enabled=True)
    assert status.alerting_status == "ENABLED"


def test_generate_has_reasons(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl")
    status = generate_monitoring_status(tmp_path)
    assert len(status.accounting_reasons) == 4  # 4 invariant checks
    assert len(status.portfolio_drift_reasons) == 2  # equity_returns + daily_funding
    assert len(status.market_drift_reasons) == 1  # funding_rate_proxy


# ---------------------------------------------------------------------------
# save_monitoring_status
# ---------------------------------------------------------------------------


def test_save_writes_json(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl")
    status = generate_monitoring_status(tmp_path)
    out = save_monitoring_status(tmp_path, status)
    assert out.exists()
    data = json.loads(out.read_text())
    assert "global_status" in data
    assert "ts" in data


def test_save_creates_directory(tmp_path: Path) -> None:
    new_dir = tmp_path / "paper_data"
    status = generate_monitoring_status(new_dir)
    save_monitoring_status(new_dir, status)
    assert (new_dir / "monitoring_status.json").exists()


def test_save_does_not_mutate_equity(tmp_path: Path) -> None:
    equity_path = tmp_path / "equity.jsonl"
    _write_equity(equity_path, n_bars=3)
    original = equity_path.read_text()
    status = generate_monitoring_status(tmp_path)
    save_monitoring_status(tmp_path, status)
    assert equity_path.read_text() == original  # read-only guarantee
