"""Unit tests for src/monitoring/dashboard.py data-loading functions."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from src.monitoring.dashboard import (
    compute_portfolio_summary,
    load_equity_history,
    load_open_positions,
    load_paper_session,
    load_trades,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _write_equity(path: Path, n_bars: int = 10, start: float = 10_000.0) -> None:
    equity = start
    rows = []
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


def _write_trades(path: Path, n: int = 3) -> None:
    trades = [
        {
            "symbol": "BTC/USDT",
            "entry_ts": "2024-01-01T00:00:00+00:00",
            "exit_ts": "2024-01-22T00:00:00+00:00",
            "hold_days": 21,
            "notional_usd": 4000.0,
            "funding_income": 48.0,
            "entry_cost": 6.2,
            "exit_cost": 6.2,
            "net_pnl": 35.6,
            "exit_reason": "time_stop_21d",
        }
    ] * n
    path.write_text("\n".join(json.dumps(t) for t in trades))


def _write_positions(path: Path) -> None:
    data = {
        "BTC/USDT": {
            "symbol": "BTC/USDT",
            "entry_ts": "2024-02-01T00:00:00+00:00",
            "notional_usd": 4000.0,
            "days_held": 5,
            "funding_collected": 12.0,
            "entry_cost": 6.2,
        }
    }
    path.write_text(json.dumps(data))


# ---------------------------------------------------------------------------
# load_equity_history
# ---------------------------------------------------------------------------


def test_load_equity_history_missing_file(tmp_path: Path) -> None:
    df = load_equity_history(tmp_path / "no_file.jsonl")
    assert isinstance(df, pl.DataFrame)
    assert df.is_empty()


def test_load_equity_history_correct_columns(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity(f, n_bars=5)
    df = load_equity_history(f)
    assert "equity" in df.columns
    assert "daily_funding" in df.columns
    assert len(df) == 5


def test_load_equity_history_empty_file(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    f.write_text("")
    df = load_equity_history(f)
    assert df.is_empty()


# ---------------------------------------------------------------------------
# load_trades
# ---------------------------------------------------------------------------


def test_load_trades_missing_file(tmp_path: Path) -> None:
    df = load_trades(tmp_path / "no_file.jsonl")
    assert isinstance(df, pl.DataFrame)
    assert df.is_empty()


def test_load_trades_correct_count(tmp_path: Path) -> None:
    f = tmp_path / "trades.jsonl"
    _write_trades(f, n=3)
    df = load_trades(f)
    assert len(df) == 3
    assert "net_pnl" in df.columns


# ---------------------------------------------------------------------------
# load_open_positions
# ---------------------------------------------------------------------------


def test_load_open_positions_missing_file(tmp_path: Path) -> None:
    positions = load_open_positions(tmp_path / "no_file.json")
    assert positions == []


def test_load_open_positions_returns_list(tmp_path: Path) -> None:
    f = tmp_path / "positions.json"
    _write_positions(f)
    positions = load_open_positions(f)
    assert len(positions) == 1
    assert positions[0]["symbol"] == "BTC/USDT"


def test_load_open_positions_empty_dict(tmp_path: Path) -> None:
    f = tmp_path / "positions.json"
    f.write_text("{}")
    positions = load_open_positions(f)
    assert positions == []


# ---------------------------------------------------------------------------
# compute_portfolio_summary
# ---------------------------------------------------------------------------


def test_summary_total_return_positive(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity(f, n_bars=20)
    equity_df = load_equity_history(f)
    trades_df = pl.DataFrame()
    summary = compute_portfolio_summary(equity_df, [], trades_df)
    assert summary.total_return_pct > 0
    assert summary.n_bars == 20


def test_summary_max_drawdown_non_negative(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity(f, n_bars=20)
    equity_df = load_equity_history(f)
    summary = compute_portfolio_summary(equity_df, [], pl.DataFrame())
    assert summary.max_drawdown_pct >= 0.0


def test_summary_empty_equity_returns_zero(tmp_path: Path) -> None:
    summary = compute_portfolio_summary(pl.DataFrame(), [], pl.DataFrame())
    assert summary.start_equity == 0.0
    assert summary.n_bars == 0


def test_summary_n_open_positions(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity(f, n_bars=5)
    equity_df = load_equity_history(f)
    positions = [{"symbol": "BTC/USDT"}, {"symbol": "ETH/USDT"}]
    summary = compute_portfolio_summary(equity_df, positions, pl.DataFrame())
    assert summary.n_open_positions == 2


def test_summary_n_completed_trades(tmp_path: Path) -> None:
    equity_path = tmp_path / "equity.jsonl"
    trades_path = tmp_path / "trades.jsonl"
    _write_equity(equity_path, n_bars=5)
    _write_trades(trades_path, n=4)
    equity_df = load_equity_history(equity_path)
    trades_df = load_trades(trades_path)
    summary = compute_portfolio_summary(equity_df, [], trades_df)
    assert summary.n_completed_trades == 4


def test_summary_sharpe_non_zero_with_trend(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity(f, n_bars=50)
    equity_df = load_equity_history(f)
    summary = compute_portfolio_summary(equity_df, [], pl.DataFrame())
    assert summary.sharpe_annualized > 0


# ---------------------------------------------------------------------------
# load_paper_session
# ---------------------------------------------------------------------------


def test_load_paper_session_complete(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl", n_bars=10)
    _write_trades(tmp_path / "trades.jsonl", n=2)
    _write_positions(tmp_path / "positions.json")
    session = load_paper_session(tmp_path)
    assert not session.equity_df.is_empty()
    assert not session.trades_df.is_empty()
    assert len(session.positions) == 1
    assert session.summary.n_completed_trades == 2
    assert session.drift is not None


def test_load_paper_session_missing_files(tmp_path: Path) -> None:
    session = load_paper_session(tmp_path)
    assert session.equity_df.is_empty()
    assert session.trades_df.is_empty()
    assert session.positions == []


# ---------------------------------------------------------------------------
# New V2-P7.1 fields: sharpe_reliability, invariants
# ---------------------------------------------------------------------------


def test_sharpe_reliability_unreliable_for_short_session(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity(f, n_bars=10)  # < 30 bars → UNRELIABLE
    equity_df = load_equity_history(f)
    summary = compute_portfolio_summary(equity_df, [], pl.DataFrame())
    assert summary.sharpe_reliability == "UNRELIABLE"


def test_sharpe_reliability_low_for_medium_session(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity(f, n_bars=50)  # 30 ≤ n < 100 → LOW
    equity_df = load_equity_history(f)
    summary = compute_portfolio_summary(equity_df, [], pl.DataFrame())
    assert summary.sharpe_reliability == "LOW"


def test_sharpe_reliability_ok_for_long_session(tmp_path: Path) -> None:
    f = tmp_path / "equity.jsonl"
    _write_equity(f, n_bars=120)  # ≥ 100 → OK
    equity_df = load_equity_history(f)
    summary = compute_portfolio_summary(equity_df, [], pl.DataFrame())
    assert summary.sharpe_reliability == "OK"


def test_load_paper_session_includes_invariants(tmp_path: Path) -> None:
    _write_equity(tmp_path / "equity.jsonl", n_bars=5)
    session = load_paper_session(tmp_path)
    assert session.invariants is not None
    assert len(session.invariants.checks) == 4
