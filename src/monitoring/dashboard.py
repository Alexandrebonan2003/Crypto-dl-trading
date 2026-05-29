"""Dashboard data-loading utilities for the V2-P7 monitoring layer.

This module contains **pure data functions** with no Streamlit dependency.
The Streamlit UI lives in ``scripts/run_dashboard.py`` and imports from here.

Functions return plain Python structures (dicts, lists, floats) or Polars
DataFrames so they can be unit-tested without a running Streamlit server.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from src.monitoring.drift import DriftReport, run_drift_checks
from src.monitoring.invariants import InvariantReport, run_invariant_checks
from src.monitoring.session import SessionMetadata, load_session

# ---------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------


def load_equity_history(equity_jsonl: Path) -> pl.DataFrame:
    """Load the full equity history from ``equity.jsonl``.

    Args:
        equity_jsonl: Path to the equity log file.

    Returns:
        Polars DataFrame with columns: ``ts``, ``cash``, ``deployed_usd``,
        ``equity``, ``n_open``, ``daily_funding``.  Empty DataFrame if file
        does not exist.
    """
    if not equity_jsonl.exists():
        return pl.DataFrame(
            schema={
                "ts": pl.Utf8,
                "cash": pl.Float64,
                "deployed_usd": pl.Float64,
                "equity": pl.Float64,
                "n_open": pl.Int64,
                "daily_funding": pl.Float64,
            }
        )
    rows: list[dict] = []
    with open(equity_jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return pl.DataFrame(
            schema={
                "ts": pl.Utf8,
                "cash": pl.Float64,
                "deployed_usd": pl.Float64,
                "equity": pl.Float64,
                "n_open": pl.Int64,
                "daily_funding": pl.Float64,
            }
        )
    return pl.DataFrame(rows).with_columns(
        pl.col("daily_funding").cast(pl.Float64).fill_null(0.0),
        pl.col("n_open").cast(pl.Int64).fill_null(0),
    )


def load_trades(trades_jsonl: Path) -> pl.DataFrame:
    """Load completed trades from ``trades.jsonl``.

    Args:
        trades_jsonl: Path to the trades log file.

    Returns:
        Polars DataFrame with one row per completed round-trip trade.
        Empty DataFrame if file does not exist or has no trades.
    """
    if not trades_jsonl.exists():
        return pl.DataFrame()
    rows: list[dict] = []
    with open(trades_jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows)


def load_open_positions(positions_json: Path) -> list[dict]:
    """Load currently open positions from ``positions.json``.

    Args:
        positions_json: Path to the positions file.

    Returns:
        List of position dicts, one per open symbol.  Empty list if file
        does not exist or no positions are open.
    """
    if not positions_json.exists():
        return []
    data = json.loads(positions_json.read_text())
    return list(data.values())


# ---------------------------------------------------------------------------
# Derived metrics
# ---------------------------------------------------------------------------


@dataclass
class PortfolioSummary:
    """Key portfolio metrics derived from the equity history.

    Args:
        start_equity: Equity at the first bar.
        latest_equity: Equity at the most recent bar.
        total_return_pct: Cumulative return since start.
        peak_equity: Maximum equity observed.
        current_drawdown_pct: Drawdown from peak to latest equity.
        max_drawdown_pct: Maximum drawdown observed over the full history.
        n_bars: Total number of daily bars.
        n_open_positions: Number of currently open positions.
        total_funding_usd: Cumulative funding income collected.
        n_completed_trades: Number of round-trip trades completed.
    """

    start_equity: float = 0.0
    latest_equity: float = 0.0
    total_return_pct: float = 0.0
    peak_equity: float = 0.0
    current_drawdown_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    n_bars: int = 0
    n_open_positions: int = 0
    total_funding_usd: float = 0.0
    n_completed_trades: int = 0
    sharpe_annualized: float = 0.0
    sharpe_reliability: str = "UNKNOWN"


def compute_portfolio_summary(
    equity_df: pl.DataFrame,
    positions: list[dict],
    trades_df: pl.DataFrame,
) -> PortfolioSummary:
    """Compute portfolio summary metrics.

    Args:
        equity_df: DataFrame from :func:`load_equity_history`.
        positions: List from :func:`load_open_positions`.
        trades_df: DataFrame from :func:`load_trades`.

    Returns:
        :class:`PortfolioSummary` with derived metrics.
    """
    if equity_df.is_empty():
        return PortfolioSummary()

    equities = equity_df["equity"].to_numpy()
    start_equity = float(equities[0])
    latest_equity = float(equities[-1])
    peak_equity = float(equities.max())

    total_return_pct = (latest_equity - start_equity) / max(start_equity, 1.0)
    current_drawdown_pct = (peak_equity - latest_equity) / max(peak_equity, 1.0)

    # Running maximum for max drawdown calculation
    running_max = np.maximum.accumulate(equities)
    drawdowns = (running_max - equities) / np.maximum(running_max, 1.0)
    max_drawdown_pct = float(drawdowns.max())

    # Annualised Sharpe on daily returns
    n_bars = len(equities)
    if n_bars > 1:
        daily_rets = np.diff(np.log(np.maximum(equities, 1e-9)))
        std = float(daily_rets.std())
        sharpe = float(daily_rets.mean() / std * (365 ** 0.5)) if std > 0 else 0.0
    else:
        sharpe = 0.0

    # Sharpe reliability based on sample size
    if n_bars < 30:
        sharpe_reliability = "UNRELIABLE"
    elif n_bars < 100:
        sharpe_reliability = "LOW"
    else:
        sharpe_reliability = "OK"

    total_funding = float(
        equity_df["daily_funding"].sum()
        if "daily_funding" in equity_df.columns
        else 0.0
    )

    return PortfolioSummary(
        start_equity=start_equity,
        latest_equity=latest_equity,
        total_return_pct=total_return_pct,
        peak_equity=peak_equity,
        current_drawdown_pct=current_drawdown_pct,
        max_drawdown_pct=max_drawdown_pct,
        n_bars=n_bars,
        n_open_positions=len(positions),
        total_funding_usd=total_funding,
        n_completed_trades=len(trades_df) if not trades_df.is_empty() else 0,
        sharpe_annualized=sharpe,
        sharpe_reliability=sharpe_reliability,
    )


# ---------------------------------------------------------------------------
# Session loader (convenience)
# ---------------------------------------------------------------------------


@dataclass
class PaperSession:
    """All data for the current paper trading session.

    Args:
        equity_df: Full equity history.
        trades_df: Completed trades.
        positions: Open positions.
        summary: Derived portfolio metrics.
        drift: Latest drift check report.
        invariants: Latest accounting invariant check report.
        session: Session metadata from session.json (``None`` if absent).
    """

    equity_df: pl.DataFrame
    trades_df: pl.DataFrame
    positions: list[dict] = field(default_factory=list)
    summary: PortfolioSummary = field(default_factory=PortfolioSummary)
    drift: DriftReport | None = None
    invariants: InvariantReport | None = None
    session: SessionMetadata | None = None


def load_paper_session(paper_dir: Path) -> PaperSession:
    """Load all paper trading data from a directory.

    Args:
        paper_dir: Directory containing ``equity.jsonl``, ``trades.jsonl``,
            and ``positions.json``.

    Returns:
        :class:`PaperSession` with loaded data and computed metrics.
    """
    equity_df = load_equity_history(paper_dir / "equity.jsonl")
    trades_df = load_trades(paper_dir / "trades.jsonl")
    positions = load_open_positions(paper_dir / "positions.json")
    summary = compute_portfolio_summary(equity_df, positions, trades_df)

    # Drift checks require sufficient history; silently returns passing report otherwise
    drift = run_drift_checks(paper_dir)

    # Accounting invariants are always run (they skip gracefully with no data)
    invariants = run_invariant_checks(paper_dir)

    session_meta = load_session(paper_dir)

    return PaperSession(
        equity_df=equity_df,
        trades_df=trades_df,
        positions=positions,
        summary=summary,
        drift=drift,
        invariants=invariants,
        session=session_meta,
    )
