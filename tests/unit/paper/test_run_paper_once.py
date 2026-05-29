"""Unit tests for helper functions in scripts/run_paper_once.py."""
from __future__ import annotations

import importlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

# Import the script as a module so we can call its helpers directly.
_SCRIPT = Path(__file__).parents[3] / "scripts" / "run_paper_once.py"
spec = importlib.util.spec_from_file_location("run_paper_once", _SCRIPT)
assert spec is not None and spec.loader is not None
_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_mod)  # type: ignore[attr-defined]

_determine_decision_statuses = _mod._determine_decision_statuses
_signal_intent = _mod._signal_intent
_DECISION_ACTION_NAMES = _mod._DECISION_ACTION_NAMES
_reset_run_files = _mod._reset_run_files
_write_decision = _mod._write_decision


# ---------------------------------------------------------------------------
# _determine_decision_statuses
# ---------------------------------------------------------------------------


class TestDetermineDecisionStatuses:
    def test_enter(self) -> None:
        alloc_s, alloc_r, ovl_s, ovl_r = _determine_decision_statuses("ENTER", "enter_ok")
        assert alloc_s == "approved"
        assert ovl_s == "approved"
        assert "unknown" not in (alloc_s, alloc_r, ovl_s, ovl_r)

    def test_hold(self) -> None:
        alloc_s, alloc_r, ovl_s, ovl_r = _determine_decision_statuses("HOLD", "hold_funding_ok")
        assert alloc_s == "not_applicable"
        assert ovl_s == "not_applicable"

    def test_exit(self) -> None:
        alloc_s, alloc_r, ovl_s, ovl_r = _determine_decision_statuses("EXIT", "time_stop_21d")
        assert alloc_s == "not_applicable"
        assert ovl_s == "not_applicable"

    def test_no_trade_signal_only(self) -> None:
        alloc_s, alloc_r, ovl_s, ovl_r = _determine_decision_statuses(
            "NO_TRADE", "funding_below_threshold"
        )
        assert alloc_s == "skipped"
        assert ovl_s == "skipped"

    def test_no_trade_allocator_rejected(self) -> None:
        alloc_s, alloc_r, ovl_s, ovl_r = _determine_decision_statuses(
            "NO_TRADE", "allocator:max_pairs_reached"
        )
        assert alloc_s == "rejected"
        assert alloc_r == "max_pairs_reached"
        assert ovl_s == "skipped"

    def test_no_trade_overlay_rejected(self) -> None:
        alloc_s, alloc_r, ovl_s, ovl_r = _determine_decision_statuses(
            "NO_TRADE", "overlay:insufficient_edge"
        )
        assert alloc_s == "approved"
        assert ovl_s == "rejected"
        assert ovl_r == "insufficient_edge"

    def test_halt(self) -> None:
        alloc_s, alloc_r, ovl_s, ovl_r = _determine_decision_statuses(
            "HALT", "overlay:daily_dd_exceeded"
        )
        assert alloc_s == "approved"
        assert ovl_s == "rejected"
        assert ovl_r == "daily_dd_exceeded"

    def test_never_unknown(self) -> None:
        """No action/reason combination should produce 'unknown'."""
        cases = [
            ("ENTER", "signal_ok"),
            ("EXIT", "time_stop_21d"),
            ("HOLD", "hold"),
            ("NO_TRADE", "funding_below_threshold"),
            ("NO_TRADE", "allocator:cash_buffer"),
            ("NO_TRADE", "overlay:basis_too_wide"),
            ("HALT", "overlay:total_dd_exceeded"),
        ]
        for action, reason in cases:
            result = _determine_decision_statuses(action, reason)
            for val in result:
                assert val != "unknown", (
                    f"Got 'unknown' for action={action!r}, reason={reason!r}: {result}"
                )


# ---------------------------------------------------------------------------
# _signal_intent
# ---------------------------------------------------------------------------


class TestSignalIntent:
    def test_enter(self) -> None:
        assert _signal_intent("ENTER", "any") == "enter_signal"

    def test_exit(self) -> None:
        assert _signal_intent("EXIT", "any") == "exit_signal"

    def test_hold(self) -> None:
        assert _signal_intent("HOLD", "any") == "hold_signal"

    def test_halt(self) -> None:
        assert _signal_intent("HALT", "overlay:dd") == "circuit_breaker"

    def test_no_trade_signal_only(self) -> None:
        assert _signal_intent("NO_TRADE", "funding_below_threshold") == "no_entry_signal"

    def test_blocked_by_allocator(self) -> None:
        assert _signal_intent("NO_TRADE", "allocator:max_pairs_reached") == "blocked_by_allocator"

    def test_blocked_by_overlay(self) -> None:
        assert _signal_intent("NO_TRADE", "overlay:insufficient_edge") == "blocked_by_overlay"


# ---------------------------------------------------------------------------
# _DECISION_ACTION_NAMES — no duplicates
# ---------------------------------------------------------------------------


class TestDecisionActionNames:
    def test_no_duplicate(self) -> None:
        assert len(_DECISION_ACTION_NAMES) == len(set(_DECISION_ACTION_NAMES)), (
            f"Duplicate entries in _DECISION_ACTION_NAMES: {_DECISION_ACTION_NAMES}"
        )

    def test_contains_all_actions(self) -> None:
        for action in ("ENTER", "EXIT", "HOLD", "NO_TRADE", "HALT"):
            assert action in _DECISION_ACTION_NAMES

    def test_never_empty_reason(self) -> None:
        """No action/reason combination should produce an empty reason string."""
        cases = [
            ("ENTER", "signal_ok"),
            ("EXIT", "time_stop_21d"),
            ("HOLD", "hold_funding_ok"),
            ("NO_TRADE", "funding_below_threshold"),
            ("NO_TRADE", "allocator:max_pairs_reached"),
            ("NO_TRADE", "allocator:cash_buffer"),
            ("NO_TRADE", "overlay:insufficient_edge"),
            ("NO_TRADE", "overlay:basis_too_wide"),
            ("HALT", "overlay:daily_dd_exceeded"),
            ("HALT", "overlay:total_dd_exceeded"),
        ]
        for action, reason in cases:
            alloc_s, alloc_r, ovl_s, ovl_r = _determine_decision_statuses(action, reason)
            for field_name, val in [
                ("allocator_status", alloc_s),
                ("allocator_reason", alloc_r),
                ("overlay_status", ovl_s),
                ("overlay_reason", ovl_r),
            ]:
                assert val != "", (
                    f"Got empty string for {field_name} with action={action!r}, reason={reason!r}"
                )


# ---------------------------------------------------------------------------
# _reset_run_files
# ---------------------------------------------------------------------------


class TestResetRunFiles:
    def test_removes_jsonl_files(self, tmp_path: Path) -> None:
        """_reset_run_files removes decisions/equity/trades jsonl files."""
        for name in ("decisions.jsonl", "equity.jsonl", "trades.jsonl"):
            (tmp_path / name).write_text('{"line": 1}\n')
        _reset_run_files(tmp_path)
        for name in ("decisions.jsonl", "equity.jsonl", "trades.jsonl"):
            assert not (tmp_path / name).exists(), f"{name} should have been removed"

    def test_preserves_persistent_files(self, tmp_path: Path) -> None:
        """_reset_run_files must NOT touch session.json or positions.json."""
        (tmp_path / "session.json").write_text('{"session_id": "abc"}')
        (tmp_path / "positions.json").write_text('{"BTC/USDT": {}}')
        _reset_run_files(tmp_path)
        assert (tmp_path / "session.json").exists(), "session.json must be preserved"
        assert (tmp_path / "positions.json").exists(), "positions.json must be preserved"

    def test_noop_when_files_absent(self, tmp_path: Path) -> None:
        """_reset_run_files does not raise if run-scoped files are already absent."""
        _reset_run_files(tmp_path)  # should not raise


# ---------------------------------------------------------------------------
# Consecutive runs produce the same decisions.jsonl line count
# ---------------------------------------------------------------------------


class TestConsecutiveRuns:
    def test_two_runs_same_line_count(self, tmp_path: Path, monkeypatch: object) -> None:
        """Two consecutive mock runs must each produce the same number of lines
        in decisions.jsonl — files must not accumulate across runs."""
        assert hasattr(monkeypatch, "setattr")
        monkeypatch.setattr(_mod, "PAPER_DIR", tmp_path)  # type: ignore[attr-defined]
        monkeypatch.setattr(sys, "argv", ["run_paper_once.py", "--mock"])

        _mod.main()  # type: ignore[attr-defined]
        count_first = sum(1 for _ in (tmp_path / "decisions.jsonl").open())

        _mod.main()  # type: ignore[attr-defined]
        count_second = sum(1 for _ in (tmp_path / "decisions.jsonl").open())

        assert count_first > 0, "First run should produce at least one decision line"
        assert count_first == count_second, (
            f"Run 1 produced {count_first} lines, run 2 produced {count_second}. "
            "decisions.jsonl must be reset at the start of each run."
        )


# ---------------------------------------------------------------------------
# hold_days progression coherence
# ---------------------------------------------------------------------------


def _make_snap(symbol: str = "BTC/USDT") -> object:
    """Return a minimal BarSnapshot-like object for _write_decision calls."""
    from src.paper.feed import BarSnapshot

    return BarSnapshot(
        symbol=symbol,
        ts=datetime(2024, 1, 1, tzinfo=UTC),
        spot_price=50_000.0,
        perp_price=50_000.0,
        funding_rate_8h=0.0002,
        funding_zscore_30d=2.0,
    )


class TestHoldDaysProgression:
    def test_write_decision_hold_days_progression(self, tmp_path: Path) -> None:
        """hold_days_after on ENTER day becomes hold_days_before on the HOLD day."""
        decisions_path = tmp_path / "decisions.jsonl"
        snap = _make_snap("BTC/USDT")

        # Day 1: ENTER — position just opened, days_held = 1
        _write_decision(
            decisions_path=decisions_path,
            snap=snap,  # type: ignore[arg-type]
            action="ENTER",
            reason="enter_ok",
            notional_requested=4000.0,
            notional_approved=4000.0,
            expected_edge_bps=85.0,
            position_open_before=False,
            hold_days_before=0,
            current_notional_before=0.0,
            position_open_after=True,
            hold_days_after=1,
            current_notional_after=4000.0,
            cash_after=6000.0,
            equity_after=10000.0,
            deployed_after=4000.0,
        )

        # Day 2: HOLD — hold_days_before should equal previous hold_days_after
        _write_decision(
            decisions_path=decisions_path,
            snap=snap,  # type: ignore[arg-type]
            action="HOLD",
            reason="hold_funding_ok",
            notional_requested=0.0,
            notional_approved=0.0,
            expected_edge_bps=0.0,
            position_open_before=True,
            hold_days_before=1,
            current_notional_before=4000.0,
            position_open_after=True,
            hold_days_after=2,
            current_notional_after=4000.0,
            cash_after=6024.0,
            equity_after=10024.0,
            deployed_after=4000.0,
        )

        records = [json.loads(line) for line in decisions_path.read_text().splitlines()]
        assert len(records) == 2

        day1 = records[0]
        day2 = records[1]

        # Coherence: day2's hold_days_before equals day1's hold_days_after
        assert day2["hold_days_before"] == day1["hold_days_after"], (
            f"hold_days_before on day2 ({day2['hold_days_before']}) should equal "
            f"hold_days_after on day1 ({day1['hold_days_after']})"
        )

        # Reasons are never empty
        for rec in records:
            assert rec["allocator_reason"] != "", f"allocator_reason empty in {rec['action']}"
            assert rec["overlay_reason"] != "", f"overlay_reason empty in {rec['action']}"
