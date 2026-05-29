"""V2-P7 Paper Trading Dashboard — Streamlit entry point.

Run with:
    streamlit run scripts/run_dashboard.py

The dashboard reads from ``data/paper/`` (equity.jsonl, trades.jsonl,
positions.json).  It refreshes automatically when those files are updated.

No live API calls are made.  All data is loaded from local files.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config.paths import PATHS
from src.monitoring.dashboard import load_paper_session
from src.monitoring.status import generate_monitoring_status

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="V2-P7 Paper Trading Monitor",
    page_icon="📈",
    layout="wide",
)

PAPER_DIR = PATHS.DATA_PROCESSED.parent / "paper"

_STATUS_ICONS = {
    "OK": "✅",
    "WARN": "⚠️",
    "ALERT": "🚨",
    "FAIL": "❌",
    "SKIPPED": "⏸",
    "UNRELIABLE": "⚠️",
    "LOW": "⚠️",
    "DISABLED": "⏸",
    "ENABLED": "✅",
    "UNKNOWN": "❓",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pct(v: float) -> str:
    return f"{v:+.2%}"


def _usd(v: float) -> str:
    return f"${v:,.2f}"


def _icon(value: str) -> str:
    return _STATUS_ICONS.get(value, "❓")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

st.title("📈 V2-P7 — Paper Trading Monitor")
st.caption(f"Data directory: `{PAPER_DIR}`")

if not PAPER_DIR.exists() or not (PAPER_DIR / "equity.jsonl").exists():
    st.warning(
        "No paper trading data found.  "
        "Run `uv run python scripts/run_paper_once.py --mock` to generate demo data."
    )
    st.stop()

with st.spinner("Loading session data…"):
    session = load_paper_session(PAPER_DIR)
    monitoring = generate_monitoring_status(PAPER_DIR)

summary = session.summary

# ---------------------------------------------------------------------------
# Global monitoring status banner
# ---------------------------------------------------------------------------

global_icon = _icon(monitoring.global_status)
if monitoring.global_status in ("ALERT", "FAIL"):
    st.error(f"{global_icon} **Global Status: {monitoring.global_status}** — Check accounting invariants or drift below.")
elif monitoring.global_status == "WARN":
    st.warning(f"{global_icon} **Global Status: {monitoring.global_status}** — Minor issues detected, review details below.")
elif monitoring.global_status == "OK":
    st.success(f"{global_icon} **Global Status: {monitoring.global_status}** — All monitoring checks pass.")
else:
    st.info(f"{global_icon} **Global Status: {monitoring.global_status}** — Insufficient data for full assessment.")

# ---------------------------------------------------------------------------
# Overview KPIs
# ---------------------------------------------------------------------------

st.header("Overview")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Latest Equity", _usd(summary.latest_equity))
col2.metric("Total Return", _pct(summary.total_return_pct))

sharpe_label = f"{summary.sharpe_annualized:.2f}"
sharpe_delta = None
if summary.sharpe_reliability == "UNRELIABLE":
    sharpe_delta = "⚠️ UNRELIABLE (<30 bars)"
elif summary.sharpe_reliability == "LOW":
    sharpe_delta = "⚠️ LOW (<100 bars)"
col3.metric("Sharpe (ann.)", sharpe_label, delta=sharpe_delta)

col4.metric("Max Drawdown", _pct(-summary.max_drawdown_pct))
col5.metric("Completed Trades", str(summary.n_completed_trades))

# ---------------------------------------------------------------------------
# Equity curve
# ---------------------------------------------------------------------------

st.subheader("Equity Curve")
if not session.equity_df.is_empty():
    ts_vals = session.equity_df["ts"].to_list()
    eq_vals = session.equity_df["equity"].to_list()
    funding_vals = session.equity_df["daily_funding"].to_list()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts_vals, y=eq_vals, mode="lines", name="Equity",
                             line=dict(color="#2196F3", width=2)))
    fig.add_hline(y=summary.start_equity, line_dash="dash",
                  line_color="gray", annotation_text="Start")
    fig.update_layout(
        height=350, margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Date", yaxis_title="Equity (USD)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Daily funding bar chart
    st.subheader("Daily Funding Accrual")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=ts_vals, y=funding_vals, name="Daily Funding (USD)",
                          marker_color="#4CAF50"))
    fig2.update_layout(
        height=220, margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Date", yaxis_title="Funding (USD)",
    )
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No equity data available yet.")

# ---------------------------------------------------------------------------
# Accounting invariants
# ---------------------------------------------------------------------------

acc_icon = _icon(monitoring.accounting_status)
st.subheader(f"Accounting Invariants  {acc_icon} {monitoring.accounting_status}")
if monitoring.accounting_reasons:
    inv_rows = []
    for reason in monitoring.accounting_reasons:
        # Parse "name: [STATUS] detail"
        parts = reason.split(": ", 1)
        name = parts[0] if len(parts) > 1 else reason
        rest = parts[1] if len(parts) > 1 else ""
        status_end = rest.find("]")
        status = rest[1:status_end] if rest.startswith("[") and status_end > 0 else "?"
        detail = rest[status_end + 2:] if status_end > 0 else rest
        inv_rows.append({
            "Check": name,
            "Status": f"{_icon(status)} {status}",
            "Detail": detail,
        })
    st.dataframe(pd.DataFrame(inv_rows), use_container_width=True, hide_index=True)
else:
    st.info("No invariant data available.")

# ---------------------------------------------------------------------------
# Open positions
# ---------------------------------------------------------------------------

st.subheader(f"Open Positions ({summary.n_open_positions})")
if session.positions:
    import polars as pl
    pos_df = pl.DataFrame(session.positions)
    st.dataframe(pos_df.to_pandas(), use_container_width=True)
else:
    st.info("No open positions.")

# ---------------------------------------------------------------------------
# Completed trades
# ---------------------------------------------------------------------------

st.subheader("Completed Trades")
if not session.trades_df.is_empty():
    trades_pd = session.trades_df.to_pandas()
    st.dataframe(trades_pd, use_container_width=True)
    col_a, col_b, col_c = st.columns(3)
    if "net_pnl" in session.trades_df.columns:
        net_pnl_total = float(session.trades_df["net_pnl"].sum())
        win_rate = float(
            (session.trades_df["net_pnl"] > 0).sum() / len(session.trades_df)
        )
        col_a.metric("Total Net PnL", _usd(net_pnl_total))
        col_b.metric("Win Rate", f"{win_rate:.0%}")
        if "funding_income" in session.trades_df.columns:
            total_funding = float(session.trades_df["funding_income"].sum())
            col_c.metric("Total Funding Income", _usd(total_funding))
else:
    st.info("No completed trades yet.")

# ---------------------------------------------------------------------------
# Drift detection — portfolio + market separated
# ---------------------------------------------------------------------------

port_icon = _icon(monitoring.portfolio_drift_status)
st.subheader(f"Portfolio Drift  {port_icon} {monitoring.portfolio_drift_status}")
if monitoring.portfolio_drift_reasons:
    drift_rows = []
    for reason in monitoring.portfolio_drift_reasons:
        parts = reason.split(": ", 1)
        metric = parts[0] if len(parts) > 1 else reason
        rest = parts[1] if len(parts) > 1 else ""
        status_end = rest.find("]")
        status = rest[1:status_end] if rest.startswith("[") and status_end > 0 else "?"
        detail = rest[status_end + 2:] if status_end > 0 else rest
        drift_rows.append({
            "Metric": metric,
            "Status": f"{_icon(status)} {status}",
            "Detail": detail,
        })
    st.dataframe(pd.DataFrame(drift_rows), use_container_width=True, hide_index=True)
else:
    st.info("Portfolio drift not available.")

mkt_icon = _icon(monitoring.market_drift_status)
st.subheader(f"Market / Input Drift  {mkt_icon} {monitoring.market_drift_status}")
if monitoring.market_drift_reasons:
    mkt_rows = []
    for reason in monitoring.market_drift_reasons:
        parts = reason.split(": ", 1)
        metric = parts[0] if len(parts) > 1 else reason
        rest = parts[1] if len(parts) > 1 else ""
        status_end = rest.find("]")
        status = rest[1:status_end] if rest.startswith("[") and status_end > 0 else "?"
        detail = rest[status_end + 2:] if status_end > 0 else rest
        mkt_rows.append({
            "Metric": metric,
            "Status": f"{_icon(status)} {status}",
            "Detail": detail,
        })
    st.dataframe(pd.DataFrame(mkt_rows), use_container_width=True, hide_index=True)
else:
    st.info("Market drift not available.")

# ---------------------------------------------------------------------------
# System info
# ---------------------------------------------------------------------------

with st.expander("System Info"):
    st.write(f"**Paper data directory:** `{PAPER_DIR}`")
    st.write(f"**Equity bars loaded:** {summary.n_bars}")
    st.write(f"**Sharpe reliability:** {_icon(summary.sharpe_reliability)} {summary.sharpe_reliability}")
    st.write(f"**Total funding collected:** {_usd(summary.total_funding_usd)}")
    st.write(f"**Peak equity:** {_usd(summary.peak_equity)}")
    st.write(f"**Current drawdown:** {_pct(-summary.current_drawdown_pct)}")
    st.write(f"**Alerting:** {_icon(monitoring.alerting_status)} {monitoring.alerting_status}")
    st.caption(
        "Refresh the page or enable auto-refresh to see the latest data."
    )
