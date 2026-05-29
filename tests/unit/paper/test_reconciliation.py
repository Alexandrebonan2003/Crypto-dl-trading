"""Unit tests for src/paper/reconciliation.py."""
from __future__ import annotations

import json
from pathlib import Path

from src.paper.reconciliation import (
    PortfolioState,
    load_latest_snapshot,
    load_positions_snapshot,
    reconcile,
)


def _state(
    equity: float = 10_000.0,
    cash: float = 10_000.0,
    deployed: float = 0.0,
    open_symbols: list[str] | None = None,
    n_trades: int = 0,
) -> PortfolioState:
    return PortfolioState(
        ts="2024-01-01T00:00:00+00:00",
        cash=cash,
        deployed_usd=deployed,
        equity=equity,
        open_symbols=open_symbols or [],
        n_trades=n_trades,
    )


# ---------------------------------------------------------------------------
# Status OK
# ---------------------------------------------------------------------------


class TestOKStatus:
    def test_identical_states(self) -> None:
        s = _state(equity=10_000.0)
        report = reconcile(s, s)
        assert report.status == "OK"

    def test_negligible_equity_diff(self) -> None:
        expected = _state(equity=10_000.0)
        actual = _state(equity=10_000.1)
        report = reconcile(expected, actual)
        assert report.status == "OK"

    def test_same_open_symbols(self) -> None:
        expected = _state(equity=10_000.0, open_symbols=["BTC/USDT"])
        actual = _state(equity=10_000.0, open_symbols=["BTC/USDT"])
        report = reconcile(expected, actual)
        assert report.status == "OK"


# ---------------------------------------------------------------------------
# Status WARN
# ---------------------------------------------------------------------------


class TestWarnStatus:
    def test_minor_equity_drift(self) -> None:
        expected = _state(equity=10_000.0)
        actual = _state(equity=9_940.0)  # 0.6% drift → warn (threshold: 0.5–2%)
        report = reconcile(expected, actual)
        assert report.status == "WARN"

    def test_trade_count_mismatch_warns(self) -> None:
        expected = _state(equity=10_000.0, n_trades=3)
        actual = _state(equity=10_000.0, n_trades=2)
        report = reconcile(expected, actual)
        assert report.status == "WARN"


# ---------------------------------------------------------------------------
# Status FAIL
# ---------------------------------------------------------------------------


class TestFailStatus:
    def test_large_equity_gap_fails(self) -> None:
        expected = _state(equity=10_000.0)
        actual = _state(equity=9_700.0)  # 3% → fail
        report = reconcile(expected, actual)
        assert report.status == "FAIL"

    def test_open_position_mismatch_fails(self) -> None:
        expected = _state(equity=10_000.0, open_symbols=["BTC/USDT"])
        actual = _state(equity=10_000.0, open_symbols=[])
        report = reconcile(expected, actual)
        assert report.status == "FAIL"

    def test_extra_position_fails(self) -> None:
        expected = _state(equity=10_000.0, open_symbols=[])
        actual = _state(equity=10_000.0, open_symbols=["BTC/USDT"])
        report = reconcile(expected, actual)
        assert report.status == "FAIL"


# ---------------------------------------------------------------------------
# Report structure
# ---------------------------------------------------------------------------


class TestReportStructure:
    def test_report_has_checks(self) -> None:
        s = _state()
        report = reconcile(s, s)
        assert len(report.checks) > 0

    def test_equity_delta_pct_computed(self) -> None:
        expected = _state(equity=10_000.0)
        actual = _state(equity=9_800.0)
        report = reconcile(expected, actual)
        assert abs(report.equity_delta_pct - 0.02) < 1e-6

    def test_expected_and_actual_stored(self) -> None:
        expected = _state(equity=10_000.0)
        actual = _state(equity=9_800.0)
        report = reconcile(expected, actual)
        assert report.expected is expected
        assert report.actual is actual


# ---------------------------------------------------------------------------
# File loaders
# ---------------------------------------------------------------------------


class TestFileLoaders:
    def test_load_latest_snapshot_nonexistent(self, tmp_path: Path) -> None:
        result = load_latest_snapshot(tmp_path / "equity.jsonl")
        assert result is None

    def test_load_latest_snapshot_returns_last_row(self, tmp_path: Path) -> None:
        f = tmp_path / "equity.jsonl"
        f.write_text(
            '{"ts":"2024-01-01","cash":10000,"deployed_usd":0,"equity":10000,"n_open":0,"daily_funding":0}\n'
            '{"ts":"2024-01-02","cash":9000,"deployed_usd":4000,"equity":13000,"n_open":1,"daily_funding":2}\n'
        )
        snap = load_latest_snapshot(f)
        assert snap is not None
        assert snap.equity == 13_000.0

    def test_load_positions_snapshot_nonexistent(self, tmp_path: Path) -> None:
        result = load_positions_snapshot(tmp_path / "positions.json")
        assert result is None

    def test_load_positions_snapshot_reads_symbols(self, tmp_path: Path) -> None:
        f = tmp_path / "positions.json"
        f.write_text(json.dumps({
            "BTC/USDT": {"notional_usd": 4000.0, "days_held": 3},
        }))
        snap = load_positions_snapshot(f)
        assert snap is not None
        assert "BTC/USDT" in snap.open_symbols
        assert snap.deployed_usd == 4_000.0
