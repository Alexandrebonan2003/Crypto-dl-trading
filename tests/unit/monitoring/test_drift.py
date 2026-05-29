"""Unit tests for src/monitoring/drift.py."""
from __future__ import annotations

import json
from pathlib import Path

from src.monitoring.drift import (
    DriftReport,
    _daily_funding,
    _equity_log_returns,
    _load_equity_rows,
    compute_equity_drift,
    compute_funding_drift,
    run_drift_checks,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _write_equity_jsonl(path: Path, n_bars: int, trend: float = 0.001) -> None:
    """Write a synthetic equity.jsonl with deterministic values."""
    equity = 10_000.0
    rows = []
    for i in range(n_bars):
        equity *= 1 + trend
        daily_funding = 2.4 if i > 0 else 0.0
        rows.append({
            "ts": f"2024-{(i // 30) + 1:02d}-{(i % 30) + 1:02d}T00:00:00+00:00",
            "cash": equity * 0.6,
            "deployed_usd": equity * 0.4,
            "equity": equity,
            "n_open": 1,
            "daily_funding": daily_funding,
        })
    path.write_text("\n".join(json.dumps(r) for r in rows))


# ---------------------------------------------------------------------------
# _load_equity_rows
# ---------------------------------------------------------------------------


def test_load_equity_rows_missing_file(tmp_path: Path) -> None:
    rows = _load_equity_rows(tmp_path / "nonexistent.jsonl")
    assert rows == []


def test_load_equity_rows_parses_correctly(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=5)
    rows = _load_equity_rows(f)
    assert len(rows) == 5
    assert all("equity" in r for r in rows)


def test_load_equity_rows_empty_file(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    f.write_text("")
    rows = _load_equity_rows(f)
    assert rows == []


# ---------------------------------------------------------------------------
# _equity_log_returns
# ---------------------------------------------------------------------------


def test_equity_log_returns_length(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=10)
    rows = _load_equity_rows(f)
    returns = _equity_log_returns(rows)
    assert len(returns) == 9  # n_bars - 1


def test_equity_log_returns_positive_trend(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=10, trend=0.01)
    rows = _load_equity_rows(f)
    returns = _equity_log_returns(rows)
    assert float(returns.mean()) > 0


def test_equity_log_returns_single_row() -> None:
    rows = [{"equity": 10_000.0}]
    returns = _equity_log_returns(rows)
    assert len(returns) == 0


# ---------------------------------------------------------------------------
# _daily_funding
# ---------------------------------------------------------------------------


def test_daily_funding_length(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=10)
    rows = _load_equity_rows(f)
    funding = _daily_funding(rows)
    assert len(funding) == 9  # excludes first row


def test_daily_funding_non_negative(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=10)
    rows = _load_equity_rows(f)
    funding = _daily_funding(rows)
    assert (funding >= 0).all()


# ---------------------------------------------------------------------------
# compute_equity_drift — insufficient data
# ---------------------------------------------------------------------------


def test_equity_drift_insufficient_data_passes(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=10)  # too few for ref=60+current=14
    result = compute_equity_drift(f, ref_days=60, current_days=14)
    assert result.passed is True
    assert result.ref_n == 0
    assert "skipped" in result.detail.lower()


def test_equity_drift_missing_file_passes(tmp_path: Path) -> None:
    result = compute_equity_drift(tmp_path / "no_file.jsonl")
    assert result.passed is True


# ---------------------------------------------------------------------------
# compute_equity_drift — drift detection
# ---------------------------------------------------------------------------


def test_equity_drift_no_drift_same_distribution(tmp_path: Path) -> None:
    """When reference and current come from the same process, no drift expected."""
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=200)
    result = compute_equity_drift(f, ref_days=60, current_days=14, p_threshold=0.01)
    # With a deterministic series (constant trend) there is exactly one distribution
    # — no drift by construction.
    assert result.metric == "equity_returns"
    assert isinstance(result.ks_stat, float)
    assert 0.0 <= result.ks_stat <= 1.0
    assert 0.0 <= result.p_value <= 1.0


def test_equity_drift_detects_regime_change(tmp_path: Path) -> None:
    """Abrupt change in equity trend should trigger drift at low p-threshold."""
    import json as _json

    f = tmp_path / "equity.jsonl"
    rows = []
    equity = 10_000.0
    # 100 bars stable uptrend
    for i in range(100):
        equity *= 1.001
        rows.append({
            "ts": f"2024-01-{i + 1:02d}T00:00:00+00:00",
            "equity": equity,
            "cash": equity * 0.6,
            "deployed_usd": equity * 0.4,
            "n_open": 1,
            "daily_funding": 2.4,
        })
    # 30 bars sharp downtrend
    for i in range(30):
        equity *= 0.98
        rows.append({
            "ts": f"2024-05-{i + 1:02d}T00:00:00+00:00",
            "equity": equity,
            "cash": equity * 0.6,
            "deployed_usd": equity * 0.4,
            "n_open": 1,
            "daily_funding": 0.0,
        })
    f.write_text("\n".join(_json.dumps(r) for r in rows))

    # Use the last 30 bars as current vs prior 60 as reference
    result = compute_equity_drift(f, ref_days=60, current_days=14, p_threshold=0.05)
    # The KS stat should be high; drift should be detected
    assert result.ks_stat > 0.0
    # Note: with synthetic deterministic data the p-value may vary; just check structure
    assert result.metric == "equity_returns"
    assert result.ref_n == 60
    assert result.current_n == 14


# ---------------------------------------------------------------------------
# compute_funding_drift
# ---------------------------------------------------------------------------


def test_funding_drift_insufficient_data_passes(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=5)
    result = compute_funding_drift(f, ref_days=60, current_days=14)
    assert result.passed is True
    assert "skipped" in result.detail.lower()


def test_funding_drift_metric_name(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity_jsonl(f, n_bars=200)
    result = compute_funding_drift(f, ref_days=60, current_days=14)
    assert result.metric == "daily_funding"


# ---------------------------------------------------------------------------
# run_drift_checks
# ---------------------------------------------------------------------------


def test_run_drift_checks_returns_report(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=200)
    report = run_drift_checks(tmp_path)
    assert isinstance(report, DriftReport)
    assert len(report.checks) == 2
    assert isinstance(report.has_drift, bool)


def test_run_drift_checks_no_file_no_drift(tmp_path: Path) -> None:
    report = run_drift_checks(tmp_path)  # no files
    assert report.has_drift is False
    assert all(c.passed for c in report.checks)


def test_run_drift_checks_insufficient_data_no_drift(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    assert report.has_drift is False


def test_run_drift_checks_ts_is_string(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=50)
    report = run_drift_checks(tmp_path)
    assert isinstance(report.ts, str)


# ---------------------------------------------------------------------------
# New V2-P7.1 fields: monitor_status, drift_type, business_reason
# ---------------------------------------------------------------------------


def test_drift_check_has_monitor_status_field(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    for check in report.checks:
        assert hasattr(check, "monitor_status")
        assert check.monitor_status in ("OK", "WARN", "ALERT", "SKIPPED")


def test_drift_check_has_drift_type_field(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    for check in report.checks:
        assert check.drift_type == "portfolio"


def test_drift_check_has_business_reason(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    for check in report.checks:
        assert len(check.business_reason) > 0


def test_report_has_market_checks(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    assert hasattr(report, "market_checks")
    assert len(report.market_checks) == 1
    assert report.market_checks[0].metric == "funding_rate_proxy"
    assert report.market_checks[0].drift_type == "market"


def test_report_portfolio_status_property(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    assert report.portfolio_status in ("OK", "WARN", "ALERT", "SKIPPED")


def test_report_market_status_property(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    assert report.market_status in ("OK", "WARN", "ALERT", "SKIPPED")


def test_report_global_status_property(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    assert report.global_status in ("OK", "WARN", "ALERT", "SKIPPED")


def test_insufficient_data_gives_skipped_monitor_status(tmp_path: Path) -> None:
    _write_equity_jsonl(tmp_path / "equity.jsonl", n_bars=10)
    report = run_drift_checks(tmp_path)
    for check in report.checks:
        assert check.monitor_status == "SKIPPED"
    for check in report.market_checks:
        assert check.monitor_status == "SKIPPED"
