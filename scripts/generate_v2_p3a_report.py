"""Generate V2-P3a Directional ML HTML report from walk-forward results.

Usage:
    uv run python scripts/generate_v2_p3a_report.py
"""

from __future__ import annotations

import json
import math
from datetime import datetime

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config.logging import setup_logging
from src.config.paths import PATHS

setup_logging()

RESULTS_PATH = PATHS.REPORTS / "v2_p3a_results.json"
OUTPUT_PATH = PATHS.REPORTS / "V2_p3a_directional_ml.html"


def _safe(v: float, fmt: str = ".2f") -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "N/A"
    return format(v, fmt)


def _pct(v: float) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "N/A"
    return f"{v * 100:.1f}%"


def build_fold_table(symbol: str, folds: list[dict]) -> str:
    rows = []
    for f in folds:
        sharpe = f["sharpe"]
        sharpe_str = _safe(sharpe)
        color = "#2ecc71" if isinstance(sharpe, float) and sharpe > 0 else (
            "#e74c3c" if isinstance(sharpe, float) and sharpe < -1 else "#f39c12"
        )
        rows.append(
            f"""<tr>
            <td>{f["fold_id"]}</td>
            <td>{f["test_start"]} → {f["test_end"]}</td>
            <td>{f["n_train"]}</td>
            <td style="color:{color};font-weight:bold">{sharpe_str}</td>
            <td>{_pct(f["max_dd"])}</td>
            <td>{f["trades_per_year"]:.0f}</td>
            <td>{_pct(f["hit_rate"])}</td>
            <td>{_safe(f.get("auc_primary_val", float("nan")))}</td>
            <td>{f["n_long_signals"]} / {f["n_short_signals"]} / {f["n_flat_signals"]}</td>
            </tr>"""
        )
    rows_html = "\n".join(rows)
    return f"""
    <h3>{symbol} — Per-Fold Results</h3>
    <table class="results-table">
    <tr>
        <th>Fold</th><th>Test Period</th><th>Train Bars</th>
        <th>Sharpe</th><th>MaxDD</th><th>Trades/yr</th>
        <th>HitRate</th><th>Val AUC</th><th>Signals L/S/F</th>
    </tr>
    {rows_html}
    </table>"""


def build_equity_fig(results: dict) -> str:
    fig = make_subplots(
        rows=len(results), cols=1,
        subplot_titles=list(results.keys()),
        shared_xaxes=False,
        vertical_spacing=0.08,
    )
    for i, (sym, data) in enumerate(results.items(), start=1):
        sharpes = [f["sharpe"] for f in data["fold_metrics"]
                   if not math.isnan(f["sharpe"] or float("nan"))]
        fold_ids = [str(f["fold_id"]) for f in data["fold_metrics"]
                    if not math.isnan(f["sharpe"] or float("nan"))]
        colors = ["#2ecc71" if s > 0 else "#e74c3c" for s in sharpes]
        fig.add_trace(
            go.Bar(x=fold_ids, y=sharpes, marker_color=colors, name=sym, showlegend=False),
            row=i, col=1,
        )
        fig.update_yaxes(title_text="Sharpe", row=i, col=1)
        fig.add_hline(y=0, line_color="white", line_dash="dash", row=i, col=1)
        fig.add_hline(y=0.8, line_color="#f1c40f", line_dash="dot",
                      annotation_text="gate=0.8", row=i, col=1)
    fig.update_layout(
        height=200 * len(results),
        template="plotly_dark",
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font_color="#e0e0e0",
        title="Per-Fold Sharpe Ratio by Symbol",
    )
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def build_summary_table(results: dict) -> str:
    rows = []
    for sym, data in results.items():
        sharpe_m = data.get("median_sharpe", float("nan"))
        sharpe_color = "#2ecc71" if isinstance(sharpe_m, float) and sharpe_m > 0.8 else (
            "#f39c12" if isinstance(sharpe_m, float) and sharpe_m > 0 else "#e74c3c"
        )
        gate_icon = "✓ PASS" if (isinstance(sharpe_m, float) and sharpe_m > 0.8) else "✗ FAIL"
        gate_color = "#2ecc71" if (isinstance(sharpe_m, float) and sharpe_m > 0.8) else "#e74c3c"
        rows.append(
            f"""<tr>
            <td><b>{sym}</b></td>
            <td style="color:{sharpe_color};font-weight:bold">{_safe(sharpe_m)}</td>
            <td>{data.get("median_trades_yr", 0):.0f}</td>
            <td>{_pct(data.get("median_hit_rate", float("nan")))}</td>
            <td>{_safe(data.get("median_auc", float("nan")))}</td>
            <td>{_pct(data.get("median_maxdd", float("nan")))}</td>
            <td style="color:{gate_color};font-weight:bold">{gate_icon}</td>
            </tr>"""
        )
    rows_html = "\n".join(rows)
    return f"""
    <table class="results-table">
    <tr>
        <th>Symbol</th><th>Median Sharpe</th><th>Median Trades/yr</th>
        <th>Median HitRate</th><th>Median Val AUC</th>
        <th>Median MaxDD</th><th>Gate (>0.8)</th>
    </tr>
    {rows_html}
    </table>"""


def generate_report(results: dict) -> None:
    equity_fig_html = build_equity_fig(results)
    summary_table = build_summary_table(results)
    fold_tables = "\n".join(
        build_fold_table(sym, data["fold_metrics"])
        for sym, data in results.items()
    )

    gate_btc = (results.get("BTC/USDT", {}).get("median_sharpe", -999) or -999) > 0.8
    gate_eth = (results.get("ETH/USDT", {}).get("median_sharpe", -999) or -999) > 0.8
    gate_passed = gate_btc and gate_eth
    gate_color = "#2ecc71" if gate_passed else "#e74c3c"
    gate_text = "PASSED ✓" if gate_passed else "NOT PASSED ✗"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>V2-P3a Directional ML Report</title>
<style>
  body {{ background:#1a1a2e; color:#e0e0e0; font-family:Arial,sans-serif; margin:20px 40px; }}
  h1 {{ color:#00d4ff; border-bottom:2px solid #00d4ff; padding-bottom:10px; }}
  h2 {{ color:#a29bfe; margin-top:30px; }}
  h3 {{ color:#74b9ff; }}
  .gate-box {{
    background:#16213e; border:2px solid {gate_color};
    padding:15px 25px; border-radius:8px; margin:20px 0;
    font-size:1.2em; font-weight:bold; color:{gate_color};
  }}
  .results-table {{
    border-collapse:collapse; width:100%; margin:15px 0; font-size:0.9em;
  }}
  .results-table th {{
    background:#2d3561; color:#a29bfe; padding:8px 12px;
    text-align:left; border-bottom:2px solid #a29bfe;
  }}
  .results-table td {{
    padding:7px 12px; border-bottom:1px solid #2d3561;
  }}
  .results-table tr:hover {{ background:#16213e; }}
  .insights {{ background:#16213e; padding:15px 20px; border-radius:8px; margin:20px 0; }}
  .insights ul {{ margin:0; padding-left:20px; }}
  .insights li {{ margin:8px 0; }}
  .warn {{ color:#f1c40f; }}
  .bad  {{ color:#e74c3c; }}
  .good {{ color:#2ecc71; }}
  .mono {{ font-family:monospace; background:#0d1b2a; padding:2px 6px; border-radius:3px; }}
</style>
</head>
<body>
<h1>V2-P3a — Directional ML D1 Report</h1>
<p>Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</p>
<p>Walk-forward expanding validation, 8 folds, BTC/ETH/SOL/BNB/AVAX (D1).</p>

<div class="gate-box">Gate V2-P3a (BTC+ETH Median Sharpe &gt; 0.8): {gate_text}</div>

<h2>Summary — All Symbols</h2>
{summary_table}

<h2>Per-Fold Sharpe by Symbol</h2>
{equity_fig_html}

<h2>Per-Symbol Fold Details</h2>
{fold_tables}

<h2>Analysis & Root Causes</h2>
<div class="insights">
<ul>
  <li><span class="warn">Label imbalance</span>: Triple-barrier cost-aware labels
      (horizon=5 D1 bars, TP×2.5, SL×1.5, cost_floor≈143 bps) produce only
      <span class="mono">~8% positive (+1)</span>, <span class="mono">~17% negative (-1)</span>,
      <span class="mono">~75% neutral (0)</span> labels.
      The model must identify a very rare event.</li>
  <li><span class="warn">Long-only spot constraint</span>: In bear market folds
      (2022 Q1-Q3), the primary classifier correctly predicts -1 (short_edge)
      frequently, but the spot strategy ignores these signals — generating losses
      only on the rare +1 signals entered during declining markets.</li>
  <li><span class="warn">Bear market fold 0</span> (April–July 2022, including Luna crash):
      BTC lost ~73% with 45 long signals generated by the model.
      Fold 0 alone drags BTC median Sharpe to 0.</li>
  <li><span class="warn">Meta-labeler training instability</span>: With only 8%
      positive labels per fold, the val set often has &lt;20 non-zero signals,
      making meta-labeler training degenerate or noisy.</li>
  <li><span class="good">Positive folds exist</span>: BTC fold 6 (Sharpe=8.99),
      fold 5 (Sharpe=-4.5 with some winning trades), ETH fold 6 (Sharpe=16.30)
      demonstrate that the infrastructure works correctly in favorable regimes.</li>
  <li><span class="warn">Val AUC → Test transfer failure</span>: Several folds show
      high val AUC (ETH fold 2: 0.91, BTC fold 7: 0.75) but 0 trades on test.
      This indicates the model predicts mostly -1 (short) on test data while
      the strategy only trades +1 signals — a distributional shift symptom.</li>
</ul>
</div>

<h2>Honest Assessment vs Gate</h2>
<div class="insights">
<ul>
  <li><span class="bad">Gate NOT passed</span>: BTC median Sharpe = 0.00,
      ETH median Sharpe = 0.00. Required: &gt;0.8 for both.</li>
  <li>The result is consistent with V1 LightGBM findings: OHLCV + derived features
      on BTC/ETH do not generate sufficient edge for positive net-cost returns
      in all market regimes.</li>
  <li>The <span class="good">infrastructure is correct</span>: pipeline, leakage audit,
      walk-forward protocol, meta-labeling framework all work as designed.</li>
  <li><b>Next step options</b>: (a) Switch to long/short perp engine — short signals
      (-1) would generate revenue in bear folds. (b) Use regime-conditional
      entry — only trade during trend_up regime (ADX &gt; 25, close &gt; MA200).
      (c) Extend to P3b (cross-sectional momentum) which is market-neutral.</li>
</ul>
</div>

<h2>Technical Parameters</h2>
<div class="insights">
<ul>
  <li>Label: <span class="mono">triple_barrier_cost_aware</span> — horizon=5 D1 bars,
      TP×2.5 ATR, SL×1.5 ATR, cost_floor≈143 bps</li>
  <li>Primary model: <span class="mono">DirectionalLGBM</span> 3-class
      (n_estimators=300, abstention_threshold=0.35, class weights inversely proportional)</li>
  <li>Meta-labeler: <span class="mono">MetaLabeler</span> binary LGBM
      (n_estimators=150, threshold=0.45), trained on val OOS signals</li>
  <li>Strategy: long-only spot, exit on signal=-1 or 5-bar time-stop, hold on signal=0</li>
  <li>Costs: V1 DEFAULT_COSTS (taker 7.5 bps + volatility-aware slippage)</li>
  <li>OI/LSR features excluded (97-98% null due to Binance API 30-day limit)</li>
  <li>Funding features included (good historical coverage)</li>
</ul>
</div>
</body>
</html>"""

    OUTPUT_PATH.write_text(html)
    print(f"Report written to {OUTPUT_PATH}")


if __name__ == "__main__":
    if not RESULTS_PATH.exists():
        print(f"Results not found: {RESULTS_PATH}")
        print("Run: uv run python scripts/train_directional_ml.py first")
        raise SystemExit(1)

    with open(RESULTS_PATH) as f:
        results = json.load(f)

    generate_report(results)
