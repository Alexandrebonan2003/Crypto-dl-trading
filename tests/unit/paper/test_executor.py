"""Unit tests for src/paper/executor.py."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.paper.executor import (
    ONE_WAY_COST_BPS,
    PaperExecutor,
    PaperPortfolioSnapshot,
)
from src.paper.inference import Action, InferenceDecision

BASE_TS = datetime(2024, 1, 1, tzinfo=UTC)
SYMBOL = "BTC/USDT"


def _enter_decision(
    symbol: str = SYMBOL,
    notional: float = 4_000.0,
    ts: datetime = BASE_TS,
) -> InferenceDecision:
    return InferenceDecision(
        symbol=symbol,
        ts=ts,
        action=Action.ENTER,
        reason="enter_test",
        notional_usd=notional,
        signal_funding_rate=0.0002,
        signal_zscore=2.0,
    )


def _exit_decision(
    symbol: str = SYMBOL,
    notional: float = 4_000.0,
    ts: datetime | None = None,
    reason: str = "time_stop_21d",
) -> InferenceDecision:
    from datetime import timedelta
    return InferenceDecision(
        symbol=symbol,
        ts=ts or (BASE_TS + timedelta(days=10)),
        action=Action.EXIT,
        reason=reason,
        notional_usd=notional,
        signal_funding_rate=0.0001,
        signal_zscore=0.5,
    )


def _no_trade_decision(symbol: str = SYMBOL) -> InferenceDecision:
    return InferenceDecision(
        symbol=symbol,
        ts=BASE_TS,
        action=Action.NO_TRADE,
        reason="no_signal",
    )


# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------


class TestInitialState:
    def test_initial_equity_equals_cash(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        assert ex.equity == 10_000.0
        assert ex.cash == 10_000.0

    def test_no_open_positions(self) -> None:
        ex = PaperExecutor()
        assert len(ex.positions) == 0

    def test_no_completed_trades(self) -> None:
        ex = PaperExecutor()
        assert len(ex.completed_trades) == 0


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------


class TestEntry:
    def test_entry_deducts_cost_from_cash(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        notional = 4_000.0
        ex.process(_enter_decision(notional=notional))
        expected_cost = notional * ONE_WAY_COST_BPS / 10_000
        # cash = initial - notional - cost (capital reserved + fee)
        assert abs(ex.cash - (10_000.0 - notional - expected_cost)) < 1e-6

    def test_entry_creates_position(self) -> None:
        ex = PaperExecutor()
        ex.process(_enter_decision())
        assert SYMBOL in ex.positions

    def test_entry_notional_tracked(self) -> None:
        ex = PaperExecutor()
        ex.process(_enter_decision(notional=4_000.0))
        assert ex.deployed_usd == 4_000.0

    def test_equity_after_entry(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        notional = 4_000.0
        ex.process(_enter_decision(notional=notional))
        # equity = cash + deployed = (10000 - notional - cost) + notional = 10000 - cost
        cost = notional * ONE_WAY_COST_BPS / 10_000
        expected = 10_000.0 - cost
        assert abs(ex.equity - expected) < 1e-6

    def test_duplicate_entry_ignored(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        ex.process(_enter_decision(notional=4_000.0))
        cash_after_first = ex.cash
        ex.process(_enter_decision(notional=4_000.0))  # duplicate
        assert ex.cash == cash_after_first  # no second cost deducted


# ---------------------------------------------------------------------------
# Funding accrual
# ---------------------------------------------------------------------------


class TestFundingAccrual:
    def test_funding_increases_cash(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        ex.process(_enter_decision(notional=4_000.0))
        cash_before = ex.cash
        dec = InferenceDecision(
            symbol=SYMBOL,
            ts=BASE_TS,
            action=Action.HOLD,
            reason="hold",
            notional_usd=4_000.0,
        )
        ex.process(dec, funding_rate_8h=0.0002)
        assert ex.cash > cash_before  # funding accrued

    def test_zero_funding_no_accrual(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        ex.process(_enter_decision(notional=4_000.0))
        cash_before = ex.cash
        dec = InferenceDecision(
            symbol=SYMBOL,
            ts=BASE_TS,
            action=Action.HOLD,
            reason="hold",
            notional_usd=4_000.0,
        )
        ex.process(dec, funding_rate_8h=0.0)
        assert ex.cash == cash_before


# ---------------------------------------------------------------------------
# Exit
# ---------------------------------------------------------------------------


class TestExit:
    def test_exit_removes_position(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        ex.process(_enter_decision(notional=4_000.0))
        ex.process(_exit_decision(notional=4_000.0))
        assert SYMBOL not in ex.positions

    def test_exit_creates_trade_record(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        ex.process(_enter_decision(notional=4_000.0))
        ex.process(_exit_decision(notional=4_000.0))
        assert len(ex.completed_trades) == 1

    def test_exit_returns_notional_to_cash(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        notional = 4_000.0
        ex.process(_enter_decision(notional=notional))
        ex.process(_exit_decision(notional=notional))
        # Cash should be back near 10000 minus round-trip costs
        round_trip_cost = notional * ONE_WAY_COST_BPS / 10_000 * 2
        assert abs(ex.cash - (10_000.0 - round_trip_cost)) < 1e-6

    def test_exit_nonexistent_position_no_crash(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        ex.process(_exit_decision())  # no prior entry — should not raise

    def test_trade_net_pnl_without_funding(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        notional = 4_000.0
        ex.process(_enter_decision(notional=notional))
        ex.process(_exit_decision(notional=notional))
        trade = ex.completed_trades[0]
        # Net PnL = 0 funding - exit cost (entry cost already deducted)
        exit_cost = notional * ONE_WAY_COST_BPS / 10_000
        assert abs(trade.net_pnl - (-exit_cost)) < 1e-6


# ---------------------------------------------------------------------------
# No-trade / hold pass-through
# ---------------------------------------------------------------------------


class TestPassThrough:
    def test_no_trade_does_not_change_equity(self) -> None:
        ex = PaperExecutor(initial_cash=10_000.0)
        equity_before = ex.equity
        ex.process(_no_trade_decision())
        assert ex.equity == equity_before

    def test_snapshot_returned(self) -> None:
        ex = PaperExecutor()
        snap = ex.process(_no_trade_decision())
        assert isinstance(snap, PaperPortfolioSnapshot)


# ---------------------------------------------------------------------------
# Persistence (temp dir)
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_positions_file_created(self, tmp_path: pytest.TempdirFactory) -> None:  # type: ignore[type-arg]
        ex = PaperExecutor(initial_cash=10_000.0, output_dir=tmp_path)  # type: ignore[arg-type]
        ex.process(_enter_decision(notional=4_000.0))
        assert (tmp_path / "positions.json").exists()  # type: ignore[operator]

    def test_equity_file_created(self, tmp_path: pytest.TempdirFactory) -> None:  # type: ignore[type-arg]
        ex = PaperExecutor(initial_cash=10_000.0, output_dir=tmp_path)  # type: ignore[arg-type]
        ex.process(_no_trade_decision())
        assert (tmp_path / "equity.jsonl").exists()  # type: ignore[operator]

    def test_trades_file_created_on_exit(self, tmp_path: pytest.TempdirFactory) -> None:  # type: ignore[type-arg]
        ex = PaperExecutor(initial_cash=10_000.0, output_dir=tmp_path)  # type: ignore[arg-type]
        ex.process(_enter_decision(notional=4_000.0))
        ex.process(_exit_decision(notional=4_000.0))
        assert (tmp_path / "trades.jsonl").exists()  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Full lifecycle (enter → hold × N → exit)
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_lifecycle_equity_no_double_counting(self) -> None:
        """Full round-trip: enter 4000, hold 20 days at rate=0.0002, exit.

        Expected cash flow:
          entry : cash = 10000 - 4000 - entry_cost = 5993.80
          funding × 20 : cash += 4000 * 0.0002 * 3 * 20 = +48.00 → 6041.80
          exit  : cash += 4000 - exit_cost = +3993.80 → 10035.60
          equity = cash (no open positions) = 10035.60
          net_pnl in trade record = funding_income - exit_cost = 48.00 - 6.20 = 41.80
        """
        from datetime import timedelta

        initial = 10_000.0
        notional = 4_000.0
        rate_8h = 0.0002
        n_hold = 20

        ex = PaperExecutor(initial_cash=initial)
        entry_cost = notional * ONE_WAY_COST_BPS / 10_000
        exit_cost = notional * ONE_WAY_COST_BPS / 10_000

        # ENTER
        enter_ts = BASE_TS
        ex.process(_enter_decision(notional=notional, ts=enter_ts))

        # HOLD × n_hold
        hold_dec = InferenceDecision(
            symbol=SYMBOL,
            ts=enter_ts,
            action=Action.HOLD,
            reason="hold",
            notional_usd=notional,
        )
        expected_funding = notional * rate_8h * 3 * n_hold
        for i in range(n_hold):
            hold_dec = InferenceDecision(
                symbol=SYMBOL,
                ts=enter_ts + timedelta(days=i + 1),
                action=Action.HOLD,
                reason="hold",
                notional_usd=notional,
            )
            ex.process(hold_dec, funding_rate_8h=rate_8h)

        # EXIT
        exit_ts = enter_ts + timedelta(days=n_hold + 1)
        ex.process(_exit_decision(notional=notional, ts=exit_ts))

        assert len(ex.positions) == 0
        assert len(ex.completed_trades) == 1

        expected_final_cash = initial - entry_cost + expected_funding - exit_cost
        assert abs(ex.cash - expected_final_cash) < 1e-4
        assert abs(ex.equity - expected_final_cash) < 1e-4  # equity = cash (no positions)

        trade = ex.completed_trades[0]
        expected_net_pnl = expected_funding - exit_cost
        assert abs(trade.net_pnl - expected_net_pnl) < 1e-4
        assert trade.funding_income > 0


# ---------------------------------------------------------------------------
# persist / accrue_funding / increment_days kwargs
# ---------------------------------------------------------------------------


class TestProcessKwargs:
    def test_persist_false_no_equity_write(self, tmp_path: pytest.TempdirFactory) -> None:  # type: ignore[type-arg]
        """process(..., persist=False) must not write to equity.jsonl."""
        from pathlib import Path
        out = Path(str(tmp_path))  # type: ignore[arg-type]
        ex = PaperExecutor(initial_cash=10_000.0, output_dir=out)
        ex.process(_no_trade_decision(), persist=False)
        equity_path = out / "equity.jsonl"
        # File may not exist OR be empty
        assert not equity_path.exists() or equity_path.read_text().strip() == ""

    def test_persist_true_writes_equity(self, tmp_path: pytest.TempdirFactory) -> None:  # type: ignore[type-arg]
        from pathlib import Path
        out = Path(str(tmp_path))  # type: ignore[arg-type]
        ex = PaperExecutor(initial_cash=10_000.0, output_dir=out)
        ex.process(_no_trade_decision(), persist=True)
        assert (out / "equity.jsonl").exists()
        assert (out / "equity.jsonl").read_text().strip() != ""

    def test_accrue_funding_false_no_double_count(self) -> None:
        """accrue_funding=False: funding must not be added to cash."""
        ex = PaperExecutor(initial_cash=10_000.0)
        ex.process(_enter_decision(notional=4_000.0))
        cash_after_entry = ex.cash
        hold_dec = InferenceDecision(
            symbol=SYMBOL,
            ts=BASE_TS,
            action=Action.HOLD,
            reason="hold",
            notional_usd=4_000.0,
        )
        ex.process(hold_dec, funding_rate_8h=0.0002, accrue_funding=False)
        # Cash must be unchanged (funding suppressed)
        assert ex.cash == cash_after_entry

    def test_increment_days_false_no_increment(self) -> None:
        """increment_days=False: days_held on open positions must not change."""
        ex = PaperExecutor(initial_cash=10_000.0)
        ex.process(_enter_decision(notional=4_000.0))
        days_before = ex.positions[SYMBOL].days_held
        hold_dec = InferenceDecision(
            symbol=SYMBOL,
            ts=BASE_TS,
            action=Action.HOLD,
            reason="hold",
            notional_usd=4_000.0,
        )
        ex.process(hold_dec, funding_rate_8h=0.0002, increment_days=False)
        assert ex.positions[SYMBOL].days_held == days_before

    def test_per_day_pattern_no_double_funding(self) -> None:
        """Simulate 2-symbol day: only last symbol accrues funding/increments days."""
        from datetime import timedelta

        ex = PaperExecutor(initial_cash=10_000.0)
        notional = 4_000.0
        rate = 0.0002

        # Enter both symbols
        ex.process(_enter_decision(symbol="BTC/USDT", notional=notional))
        ex.process(_enter_decision(symbol="ETH/USDT", notional=notional))

        cash_before = ex.cash

        # Day 2: process BTC first (not last of day)
        hold_btc = InferenceDecision(
            symbol="BTC/USDT",
            ts=BASE_TS + timedelta(days=1),
            action=Action.HOLD,
            reason="hold",
            notional_usd=notional,
        )
        ex.process(hold_btc, funding_rate_8h=rate, persist=False,
                   accrue_funding=False, increment_days=False)

        # Day 2: process ETH last (is_last_of_day=True)
        hold_eth = InferenceDecision(
            symbol="ETH/USDT",
            ts=BASE_TS + timedelta(days=1),
            action=Action.HOLD,
            reason="hold",
            notional_usd=notional,
        )
        ex.process(hold_eth, funding_rate_8h=rate, persist=False,
                   accrue_funding=True, increment_days=True)

        # Total funding for day = BTC_notional * rate * 3 + ETH_notional * rate * 3
        # because accrue_funding accrues for ALL open positions on that call
        expected_daily = (notional * rate * 3) + (notional * rate * 3)
        actual_daily = ex.cash - cash_before
        assert abs(actual_daily - expected_daily) < 1e-6, (
            f"Expected {expected_daily:.4f}, got {actual_daily:.4f}"
        )
