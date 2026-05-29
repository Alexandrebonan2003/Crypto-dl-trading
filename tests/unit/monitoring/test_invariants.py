"""Unit tests for src/monitoring/invariants.py."""
from __future__ import annotations

import json
from pathlib import Path

from src.monitoring.invariants import (
    InvariantReport,
    check_cash_nonnegative,
    check_equity_balance,
    check_equity_positive,
    check_funding_sign_consistency,
    run_invariant_checks,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _row(
    equity: float = 10_000.0,
    cash: float = 6_000.0,
    deployed_usd: float = 4_000.0,
    daily_funding: float = 2.4,
) -> dict:
    return {
        "equity": equity,
        "cash": cash,
        "deployed_usd": deployed_usd,
        "daily_funding": daily_funding,
        "n_open": 1,
        "ts": "2024-01-01T00:00:00+00:00",
    }


def _write_equity(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows))


# ---------------------------------------------------------------------------
# check_equity_balance
# ---------------------------------------------------------------------------


def test_equity_balance_ok_when_balanced() -> None:
    rows = [_row(equity=10_000.0, cash=6_000.0, deployed_usd=4_000.0)]
    result = check_equity_balance(rows)
    assert result.status == "OK"
    assert "equity_balance" == result.name


def test_equity_balance_warn_on_small_deviation() -> None:
    # 0.5% deviation — above WARN (0.1%) but below FAIL (1%)
    rows = [_row(equity=10_000.0, cash=5_950.0, deployed_usd=4_000.0)]  # delta=50 = 0.5%
    result = check_equity_balance(rows)
    assert result.status == "WARN"
    assert result.observed_max_pct is not None
    assert result.observed_max_pct > 0.1


def test_equity_balance_fail_on_large_deviation() -> None:
    # 2% deviation — above FAIL (1%)
    rows = [_row(equity=10_000.0, cash=5_800.0, deployed_usd=4_000.0)]  # delta=200 = 2%
    result = check_equity_balance(rows)
    assert result.status == "FAIL"
    assert result.observed_max_pct is not None
    assert result.observed_max_pct > 1.0


def test_equity_balance_skipped_with_no_rows() -> None:
    result = check_equity_balance([])
    assert result.status == "SKIPPED"


def test_equity_balance_ok_when_all_zero_equity() -> None:
    # Rows with equity <= 0 are skipped by the balance check (no balance can be computed).
    # With zero violations found the check returns OK; check_equity_positive catches
    # the actual problem.
    rows = [_row(equity=0.0, cash=0.0, deployed_usd=0.0)]
    result = check_equity_balance(rows)
    assert result.status == "OK"


# ---------------------------------------------------------------------------
# check_cash_nonnegative
# ---------------------------------------------------------------------------


def test_cash_nonneg_ok() -> None:
    rows = [_row(cash=1_000.0), _row(cash=500.0)]
    result = check_cash_nonnegative(rows)
    assert result.status == "OK"


def test_cash_negative_fails() -> None:
    rows = [_row(cash=-50.0)]
    result = check_cash_nonnegative(rows)
    assert result.status == "FAIL"
    assert "-$" in result.detail or "negative" in result.detail.lower()


def test_cash_slightly_negative_within_tolerance() -> None:
    # $0.005 is within _CASH_TOL = $0.01 — should pass
    rows = [_row(cash=-0.005)]
    result = check_cash_nonnegative(rows)
    assert result.status == "OK"


def test_cash_nonneg_skipped_with_no_rows() -> None:
    result = check_cash_nonnegative([])
    assert result.status == "SKIPPED"


# ---------------------------------------------------------------------------
# check_equity_positive
# ---------------------------------------------------------------------------


def test_equity_positive_ok() -> None:
    rows = [_row(equity=10_000.0), _row(equity=9_000.0)]
    result = check_equity_positive(rows)
    assert result.status == "OK"


def test_equity_zero_fails() -> None:
    rows = [_row(equity=0.0)]
    result = check_equity_positive(rows)
    assert result.status == "FAIL"


def test_equity_negative_fails() -> None:
    rows = [_row(equity=-100.0)]
    result = check_equity_positive(rows)
    assert result.status == "FAIL"


def test_equity_positive_skipped_no_rows() -> None:
    result = check_equity_positive([])
    assert result.status == "SKIPPED"


# ---------------------------------------------------------------------------
# check_funding_sign_consistency
# ---------------------------------------------------------------------------


def test_funding_sign_ok_when_mostly_positive() -> None:
    rows = [_row(deployed_usd=4_000.0, daily_funding=2.4)] * 10
    result = check_funding_sign_consistency(rows)
    assert result.status == "OK"


def test_funding_sign_warn_when_many_negative() -> None:
    # >20% of active days have negative funding
    pos_rows = [_row(deployed_usd=4_000.0, daily_funding=2.4)] * 7
    neg_rows = [_row(deployed_usd=4_000.0, daily_funding=-5.0)] * 3
    result = check_funding_sign_consistency(pos_rows + neg_rows)
    assert result.status == "WARN"


def test_funding_sign_skipped_with_no_rows() -> None:
    result = check_funding_sign_consistency([])
    assert result.status == "SKIPPED"


def test_funding_sign_skipped_when_no_active_positions() -> None:
    rows = [_row(deployed_usd=0.0, daily_funding=0.0)] * 5
    result = check_funding_sign_consistency(rows)
    assert result.status == "SKIPPED"


# ---------------------------------------------------------------------------
# run_invariant_checks
# ---------------------------------------------------------------------------


def test_run_invariant_checks_returns_report(tmp_path: Path) -> None:
    rows = [_row()] * 5
    _write_equity(tmp_path / "equity.jsonl", rows)
    report = run_invariant_checks(tmp_path)
    assert isinstance(report, InvariantReport)
    assert len(report.checks) == 4


def test_run_invariant_checks_overall_ok_on_clean_data(tmp_path: Path) -> None:
    rows = [_row()] * 5
    _write_equity(tmp_path / "equity.jsonl", rows)
    report = run_invariant_checks(tmp_path)
    assert report.overall_status in ("OK", "SKIPPED")


def test_run_invariant_checks_overall_skipped_no_file(tmp_path: Path) -> None:
    report = run_invariant_checks(tmp_path)
    assert report.overall_status == "SKIPPED"


def test_run_invariant_checks_fail_propagates(tmp_path: Path) -> None:
    rows = [_row(equity=-1.0)]  # equity_positive will FAIL
    _write_equity(tmp_path / "equity.jsonl", rows)
    report = run_invariant_checks(tmp_path)
    assert report.overall_status == "FAIL"


def test_overall_status_worst_check_wins() -> None:
    report = InvariantReport(ts="2024-01-01T00:00:00+00:00")
    from src.monitoring.invariants import InvariantCheck
    report.checks = [
        InvariantCheck("a", "OK", "ok"),
        InvariantCheck("b", "WARN", "warn"),
        InvariantCheck("c", "SKIPPED", "skipped"),
    ]
    assert report.overall_status == "WARN"
