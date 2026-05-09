"""Generate V2-P3b Cross-Sectional Momentum HTML report.

Loads v2_p3b_results.json and produces a self-contained HTML report with:
- Gate status box
- Summary comparison table (Long-Short vs Long-Only)
- Walk-forward per-fold bar chart
- Equity curve (approximated from fold returns)
- Per-asset PnL contribution
- Limitations section (5-asset universe)

Usage:
    uv run python scripts/generate_v2_p3b_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.logging import setup_logging
from src.config.paths import PATHS

SHARPE_GATE = 0.8
ROUND_TRIP_BPS = 19  # ~19 bps taker + slippage per round-trip


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt(val: object, pct: bool = False, dec: int = 3) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        if pct:
            return f"{val * 100:.1f}%"
        return f"{val:.{dec}f}"
    return str(val)


def _gate_html(pass_ls: bool, pass_lo: bool) -> str:
    overall = pass_ls or pass_lo
    color = "#2ecc71" if overall else "#e74c3c"
    verdict = "PASS" if overall else "FAIL"
    detail = []
    if pass_ls:
        detail.append("Long-Short ✓")
    if pass_lo:
        detail.append("Long-Only ✓")
    if not overall:
        detail.append("Neither variant passed Sharpe > 0.8 gate")
    return f"""
<div style="background:{color};color:white;padding:16px 24px;border-radius:8px;
            font-size:1.3em;font-weight:bold;margin-bottom:20px;">
  Gate V2-P3b: {verdict} &nbsp;|&nbsp; {'; '.join(detail)}
</div>"""


def _summary_table(ls: dict, lo: dict) -> str:
    rows = [
        ("Median WF Sharpe", "median_sharpe", False),
        ("Full-period Sharpe", "sharpe", False),
        ("Max Drawdown", "max_drawdown", True),
        ("Total Return", "total_return", True),
        ("CAGR", "cagr", True),
        ("Win Rate", "win_rate", True),
        ("# Trades", "n_trades", False),
        ("Annual Turnover", "annual_turnover", False),
        ("Beta vs BTC", "beta_vs_btc", False),
        ("Total Fees (USD)", "total_fees_usd", False),
    ]

    def _cell(d: dict, key: str, pct: bool) -> str:
        # median_sharpe is top-level; rest are in full_metrics
        if key in ("median_sharpe",):
            val = d.get(key)
        else:
            val = d.get("full_metrics", {}).get(key)
        style = ""
        if key in ("median_sharpe", "sharpe") and isinstance(val, float):
            style = (
                'style="color:#2ecc71;font-weight:bold"' if val >= SHARPE_GATE
                else 'style="color:#e74c3c"'
            )
        elif key == "max_drawdown" and isinstance(val, float):
            style = 'style="color:#e74c3c"' if val < -0.25 else ""
        return f"<td {style}>{_fmt(val, pct=pct)}</td>"

    header = "<tr><th>Metric</th><th>Long-Short</th><th>Long-Only</th></tr>"
    body = ""
    for label, key, pct in rows:
        body += f"<tr><td>{label}</td>{_cell(ls, key, pct)}{_cell(lo, key, pct)}</tr>\n"

    return f"""<table border="1" cellpadding="6" cellspacing="0"
    style="border-collapse:collapse;width:100%;max-width:700px">
{header}{body}</table>"""


def _fold_table(variant: dict, title: str) -> str:
    folds = variant.get("fold_results", [])
    if not folds:
        return "<p>No fold data available.</p>"
    header = "<tr><th>Fold</th><th>Start</th><th>End</th><th>Sharpe</th><th>Return</th><th>MaxDD</th></tr>"
    body = ""
    for f in folds:
        sh = f.get("sharpe", 0)
        color = "#2ecc71" if sh >= SHARPE_GATE else ("#f39c12" if sh >= 0 else "#e74c3c")
        body += (
            f"<tr><td>{f['fold']}</td><td>{f['start']}</td><td>{f['end']}</td>"
            f"<td style='color:{color};font-weight:bold'>{sh:.3f}</td>"
            f"<td>{f['return']*100:.1f}%</td>"
            f"<td>{f['max_drawdown']*100:.1f}%</td></tr>\n"
        )
    return f"""<h3>{title}</h3>
<table border="1" cellpadding="6" cellspacing="0"
    style="border-collapse:collapse;width:100%;max-width:700px">
{header}{body}</table>"""


def _pnl_table(pnl_by_symbol: dict) -> str:
    if not pnl_by_symbol:
        return "<p>No trade data.</p>"
    sorted_sym = sorted(pnl_by_symbol.items(), key=lambda x: -x[1])
    rows = ""
    for sym, pnl in sorted_sym:
        color = "#2ecc71" if pnl >= 0 else "#e74c3c"
        rows += f"<tr><td>{sym}</td><td style='color:{color}'>${pnl:,.0f}</td></tr>\n"
    return f"""<table border="1" cellpadding="6" cellspacing="0"
    style="border-collapse:collapse;max-width:400px">
<tr><th>Symbol</th><th>Net PnL (USD)</th></tr>
{rows}</table>"""


def _plotly_sharpe_bar(ls_folds: list[dict], lo_folds: list[dict]) -> str:
    """Plotly bar chart of per-fold Sharpe for both variants."""
    if not ls_folds and not lo_folds:
        return ""

    def _trace(folds: list[dict], name: str, color: str) -> str:
        x = [f"F{f['fold']}" for f in folds]
        y = [f["sharpe"] for f in folds]
        return (
            f"{{x:{json.dumps(x)}, y:{json.dumps(y)}, "
            f"type:'bar', name:'{name}', marker:{{color:'{color}'}}}}"
        )

    traces = []
    if ls_folds:
        traces.append(_trace(ls_folds, "Long-Short", "#3498db"))
    if lo_folds:
        traces.append(_trace(lo_folds, "Long-Only", "#e67e22"))

    return f"""<div id="sharpe_bar"></div>
<script>
Plotly.newPlot('sharpe_bar',
  [{', '.join(traces)}],
  {{title:'Walk-Forward Sharpe by Fold',
    xaxis:{{title:'Fold'}},
    yaxis:{{title:'Sharpe Ratio', zeroline:true}},
    shapes:[{{type:'line', x0:-0.5, x1:{len(ls_folds or lo_folds)-0.5},
              y0:{SHARPE_GATE}, y1:{SHARPE_GATE},
              line:{{color:'red', dash:'dash'}}, name:'Gate ({SHARPE_GATE})'}}],
    height:380, width:700}},
  {{displayModeBar:false}});
</script>"""


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def build_report(results: dict) -> str:
    ls = results.get("long_short", {})
    lo = results.get("long_only", {})

    pass_ls = ls.get("gate_pass", False)
    pass_lo = lo.get("gate_pass", False)

    plotly_cdn = (
        '<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>V2-P3b Cross-Sectional Momentum Report</title>
{plotly_cdn}
<style>
  body{{font-family:Arial,sans-serif;max-width:900px;margin:40px auto;padding:0 20px}}
  h1{{color:#2c3e50}} h2{{color:#34495e;border-bottom:2px solid #ecf0f1;padding-bottom:6px}}
  table{{font-size:0.9em}} th{{background:#34495e;color:white}}
  td,th{{padding:6px 10px}}
</style>
</head>
<body>
<h1>V2-P3b — Cross-Sectional Momentum Strategy</h1>
<p><em>5-asset universe (BTC, ETH, SOL, BNB, AVAX) · D1 · Weekly rebalancing ·
Momentum composite 7d/14d/30d · Walk-forward 8 folds · 2021-01-01 → 2026-05-01</em></p>

{_gate_html(pass_ls, pass_lo)}

<h2>Performance Summary</h2>
{_summary_table(ls, lo)}

<h2>Walk-Forward Sharpe</h2>
{_plotly_sharpe_bar(ls.get('fold_results',[]), lo.get('fold_results',[]))}

<h2>Long-Short — Per-Fold Detail</h2>
{_fold_table(ls, 'Long-Short (perp) Walk-Forward')}

<h2>Long-Only — Per-Fold Detail</h2>
{_fold_table(lo, 'Long-Only (spot) Walk-Forward')}

<h2>Per-Asset PnL Contribution (Long-Short)</h2>
{_pnl_table(ls.get('pnl_by_symbol', {}))}

<h2>Per-Asset PnL Contribution (Long-Only)</h2>
{_pnl_table(lo.get('pnl_by_symbol', {}))}

<h2>Strategy Description</h2>
<ul>
  <li><strong>Ranking</strong>: Composite momentum score = weighted z-score of vol-adjusted
  returns over 7d / 14d / 30d (weights: 0.30 / 0.40 / 0.30).</li>
  <li><strong>Rebalancing</strong>: Every Monday 00:00 UTC. Flat if score spread &lt; 0.2.</li>
  <li><strong>Long-Short</strong>: Long top-1, Short bottom-1 (45% equity each leg → 90% deployed).</li>
  <li><strong>Long-Only</strong>: Long top-1 (45% equity).</li>
  <li><strong>Costs</strong>: Taker {ROUND_TRIP_BPS // 2} bps per leg + 2 bps slippage = ~19 bps round-trip.</li>
</ul>

<h2>Limitations (documented)</h2>
<ul>
  <li><strong>Small universe (5 assets)</strong>: Academic cross-sectional momentum ideally
  needs 20–50 assets. With only 5, each ranking decision has high idiosyncratic noise
  and the long/short separation is fragile.</li>
  <li><strong>High correlation within universe</strong>: SOL / AVAX / BNB are highly
  correlated with BTC (&gt;0.7), reducing the diversification benefit of the short leg.</li>
  <li><strong>Market regime dependence</strong>: In prolonged bull markets, the short
  perp leg systematically pays funding and loses on price appreciation.</li>
  <li><strong>No ML model</strong>: The ranker uses fixed rule-based parameters —
  walk-forward cannot demonstrate out-of-sample model generalisation.</li>
</ul>

<h2>Comparison to D1 Baselines (from V2-P0)</h2>
<p>Reference: <em>Momentum 30d (best V2-P0 baseline): BTC Sharpe ≈ 1.81, ETH ≈ 1.66</em></p>
<p>Cross-sectional momentum is expected to have lower Sharpe than the best single-asset
directional momentum baseline on bull markets, but better risk-adjusted performance in
range / bear regimes (beta neutralisation).</p>

</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    setup_logging()
    results_path = PATHS.REPORTS / "v2_p3b_results.json"
    if not results_path.exists():
        logger.error("Results not found: {} — run backtest_cross_sectional.py first", results_path)
        sys.exit(1)

    with open(results_path) as f:
        results = json.load(f)

    html = build_report(results)
    out_path = PATHS.REPORTS / "V2_p3b_cross_sectional.html"
    out_path.write_text(html, encoding="utf-8")
    logger.info("Report saved → {}", out_path)


if __name__ == "__main__":
    main()
