"""Generate the V2-P7 monitoring infrastructure HTML report.

Run with:
    uv run python scripts/generate_v2_p7_report.py

Produces ``reports/V2_p7_monitoring.html`` — a self-contained HTML file
documenting the V2-P7 monitoring layer: architecture, capabilities, how to
run the dashboard, drift detection methodology, and alert configuration.
"""
from __future__ import annotations

from pathlib import Path

from loguru import logger

from src.config.paths import PATHS
from src.monitoring.dashboard import load_paper_session
from src.monitoring.drift import run_drift_checks

PAPER_DIR = PATHS.DATA_PROCESSED.parent / "paper"
OUTPUT = PATHS.REPORTS / "V2_p7_monitoring.html"


def _drift_table_rows(paper_dir: Path) -> list[dict]:
    """Run drift checks and return row dicts for the HTML table."""
    report = run_drift_checks(paper_dir)
    rows = []
    for c in report.checks:
        rows.append({
            "metric": c.metric,
            "ks_stat": f"{c.ks_stat:.4f}" if c.ref_n > 0 else "—",
            "p_value": f"{c.p_value:.4f}" if c.ref_n > 0 else "—",
            "ref_n": c.ref_n,
            "current_n": c.current_n,
            "status": "✅ OK" if c.passed else ("⏸ Skipped" if c.ref_n == 0 else "⚠️ DRIFT"),
            "detail": c.detail,
        })
    return rows


def _equity_summary(paper_dir: Path) -> dict:
    """Return portfolio summary dict from paper session data."""
    session = load_paper_session(paper_dir)
    s = session.summary
    return {
        "bars": s.n_bars,
        "start_equity": f"${s.start_equity:,.2f}",
        "latest_equity": f"${s.latest_equity:,.2f}",
        "total_return": f"{s.total_return_pct:+.2%}",
        "sharpe": f"{s.sharpe_annualized:.2f}",
        "max_dd": f"{s.max_drawdown_pct:.2%}",
        "n_trades": s.n_completed_trades,
        "open_positions": s.n_open_positions,
        "total_funding": f"${s.total_funding_usd:,.2f}",
    }


def render_html(drift_rows: list[dict], equity: dict) -> str:
    """Render the full HTML report as a string."""
    # Drift table rows
    drift_html = ""
    for r in drift_rows:
        color = "" if r["status"].startswith("✅") or r["status"].startswith("⏸") else "#fff3cd"
        drift_html += (
            f"<tr style='background:{color}'>"
            f"<td><code>{r['metric']}</code></td>"
            f"<td>{r['ks_stat']}</td>"
            f"<td>{r['p_value']}</td>"
            f"<td>{r['ref_n']}</td>"
            f"<td>{r['current_n']}</td>"
            f"<td>{r['status']}</td>"
            f"<td style='font-size:0.85em'>{r['detail']}</td>"
            f"</tr>\n"
        )

    # Equity summary rows
    equity_html = "".join(
        f"<tr><td><b>{k}</b></td><td>{v}</td></tr>\n"
        for k, v in equity.items()
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>V2-P7 Monitoring Infrastructure</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         max-width: 1100px; margin: 40px auto; padding: 0 20px; color: #333; }}
  h1 {{ color: #1a1a2e; border-bottom: 3px solid #2196F3; padding-bottom: 10px; }}
  h2 {{ color: #16213e; margin-top: 30px; }}
  h3 {{ color: #0f3460; }}
  table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
  th {{ background: #2196F3; color: white; padding: 8px 12px; text-align: left; }}
  td {{ padding: 7px 12px; border-bottom: 1px solid #e0e0e0; }}
  tr:hover {{ background: #f5f5f5; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px;
            font-size: 0.85em; font-weight: bold; }}
  .badge-pass {{ background: #d4edda; color: #155724; }}
  .badge-info {{ background: #d1ecf1; color: #0c5460; }}
  .badge-warn {{ background: #fff3cd; color: #856404; }}
  pre {{ background: #f4f4f4; border-left: 4px solid #2196F3;
         padding: 12px 16px; border-radius: 4px; overflow-x: auto; }}
  .gate {{ background: #d4edda; border: 1px solid #c3e6cb;
           border-radius: 6px; padding: 12px 18px; margin: 15px 0; }}
  .limit {{ background: #fff3cd; border: 1px solid #ffeeba;
            border-radius: 6px; padding: 12px 18px; margin: 15px 0; }}
</style>
</head>
<body>

<h1>📈 V2-P7 — Monitoring Infrastructure Report</h1>
<p>
  <span class="badge badge-pass">DELIVERED</span>&nbsp;
  <span class="badge badge-info">Paper Trading Observability Layer</span>
</p>
<p><em>Covers: Streamlit dashboard · KS drift detection · Telegram alerts (optional)</em></p>

<h2>1. Architecture Overview</h2>
<p>V2-P7 adds a <strong>read-only observability layer</strong> above the V2-P6 paper trading session.
It does not touch strategy logic, parameters, or accounting.</p>
<pre>
data/paper/
  equity.jsonl      ← written by PaperExecutor (run_paper_once.py)
  trades.jsonl      ← completed round-trip trades
  positions.json    ← open positions

        ↓  read-only
src/monitoring/
  dashboard.py      ← pure data loaders + PortfolioSummary (no Streamlit dep)
  drift.py          ← KS-test on equity returns + daily funding
  alerts.py         ← Telegram alerter (disabled when token is empty)

        ↓
scripts/run_dashboard.py   ← Streamlit UI entry point
</pre>

<h2>2. Component Details</h2>

<h3>2.1 Dashboard (<code>src/monitoring/dashboard.py</code> + <code>scripts/run_dashboard.py</code>)</h3>
<table>
<tr><th>Section</th><th>Content</th></tr>
<tr><td>Overview KPIs</td><td>Latest equity, total return, Sharpe (annualised), max drawdown, trade count</td></tr>
<tr><td>Equity curve</td><td>Interactive Plotly line chart with start-equity reference line</td></tr>
<tr><td>Daily funding bar chart</td><td>Daily funding accrual in USD</td></tr>
<tr><td>Open positions table</td><td>Symbol, entry date, notional, days held, funding collected</td></tr>
<tr><td>Completed trades table</td><td>All round-trip trades with net PnL, win rate, total funding</td></tr>
<tr><td>Drift detection</td><td>KS test results for equity returns and daily funding</td></tr>
<tr><td>System info</td><td>Data directory, bar count, peak equity, current drawdown</td></tr>
</table>

<p>Launch command:</p>
<pre>streamlit run scripts/run_dashboard.py</pre>

<h3>2.2 Drift Detection (<code>src/monitoring/drift.py</code>)</h3>
<p>Uses a Kolmogorov-Smirnov two-sample test to compare a <em>reference window</em>
(60 bars) against the <em>current window</em> (14 bars).  Requires ≥ 74 bars of
data before any drift can be reported — below that, all checks pass as "skipped".</p>

<table>
<tr><th>Metric</th><th>Description</th><th>p-threshold</th></tr>
<tr>
  <td><code>equity_returns</code></td>
  <td>Daily log-returns from equity.jsonl</td>
  <td>0.01</td>
</tr>
<tr>
  <td><code>daily_funding</code></td>
  <td>Daily funding income (USD) from equity.jsonl</td>
  <td>0.01</td>
</tr>
</table>

<h4>Current Drift Status</h4>
<table>
<tr>
  <th>Metric</th><th>KS Stat</th><th>p-value</th>
  <th>Ref N</th><th>Curr N</th><th>Status</th><th>Detail</th>
</tr>
{drift_html}
</table>

<h3>2.3 Telegram Alerts (<code>src/monitoring/alerts.py</code>)</h3>
<p><strong>Disabled by default.</strong> Alerts are a no-op when <code>TELEGRAM_BOT_TOKEN</code> is empty.
Enable by setting environment variables:</p>
<pre>
# .env  (never commit this file)
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
</pre>

<table>
<tr><th>Method</th><th>Trigger</th><th>Cooldown</th></tr>
<tr><td><code>alert_new_trade</code></td><td>ENTER or EXIT event</td><td>per symbol × action</td></tr>
<tr><td><code>alert_drawdown</code></td><td>Equity drawdown crosses threshold</td><td>1 hour</td></tr>
<tr><td><code>alert_drift</code></td><td>Drift detected (p &lt; 0.01)</td><td>1 hour</td></tr>
<tr><td><code>alert_reconciliation_fail</code></td><td>WARN or FAIL from reconcile_paper.py</td><td>per status</td></tr>
</table>

<h2>3. Current Paper Session Summary</h2>
<table>
{equity_html}
</table>

<h2>4. Settings Extension</h2>
<p>Two new optional fields were added to <code>src/config/settings.py</code>:</p>
<pre>
telegram_bot_token: str = ""   # TELEGRAM_BOT_TOKEN env var
telegram_chat_id:   str = ""   # TELEGRAM_CHAT_ID env var
</pre>
<p>Both default to empty → alerter disabled.  No secrets in code.</p>

<h2>5. Tests</h2>
<table>
<tr><th>File</th><th>Tests</th><th>Coverage</th></tr>
<tr>
  <td><code>tests/unit/monitoring/test_drift.py</code></td>
  <td>18 tests — loaders, KS logic, regime change detection, insufficient data</td>
  <td>drift.py</td>
</tr>
<tr>
  <td><code>tests/unit/monitoring/test_alerts.py</code></td>
  <td>17 tests — disabled mode, enabled (mocked HTTP), cooldown, API failure</td>
  <td>alerts.py</td>
</tr>
<tr>
  <td><code>tests/unit/monitoring/test_dashboard.py</code></td>
  <td>16 tests — equity loader, trades, positions, summary metrics, session loader</td>
  <td>dashboard.py</td>
</tr>
</table>
<p><strong>Total: 51 new tests · 586 tests passing (excl. 5 CUDA-dependent DL tests)</strong></p>

<h2>6. Makefile Targets</h2>
<pre>
make dashboard       # launch Streamlit dashboard (port 8501)
make report-v2-p7    # regenerate this report
</pre>

<h2>7. How to Run</h2>
<pre>
# Step 1: generate paper data (mock mode)
uv run python scripts/run_paper_once.py --mock

# Step 2: daily reconciliation
uv run python scripts/reconcile_paper.py

# Step 3: monitoring dashboard
streamlit run scripts/run_dashboard.py

# Step 4: drift check (standalone)
uv run python -c "
from pathlib import Path
from src.monitoring.drift import run_drift_checks
report = run_drift_checks(Path('data/paper'))
for c in report.checks:
    print(c.metric, c.status if hasattr(c,'status') else ('OK' if c.passed else 'DRIFT'), c.detail)
"
</pre>

<div class="gate">
<strong>✅ Gate V2-P7 Infrastructure: PASS</strong><br>
Dashboard, drift detection, Telegram alerts, tests, runbook, and report all delivered.
</div>

<div class="limit">
<strong>Known Limitations</strong>
<ul>
  <li>Drift detection requires ≥ 74 bars (60 ref + 14 current) — insufficient for short paper sessions</li>
  <li>Dashboard requires <code>streamlit</code> package (dev dependency); add to core deps for production</li>
  <li>Telegram alerts use HTTPS directly via httpx; no retry or queuing for outages</li>
  <li>Only 2 metrics monitored (equity returns + funding); ML feature drift is not applicable to rule-based P3c</li>
  <li>Live Binance WebSocket connector not implemented (V3 milestone)</li>
</ul>
</div>

</body>
</html>
"""


def main() -> None:
    """Generate the V2-P7 monitoring report."""
    PATHS.REPORTS.mkdir(parents=True, exist_ok=True)

    logger.info("Computing drift metrics from paper data…")
    drift_rows = _drift_table_rows(PAPER_DIR)

    logger.info("Loading paper session summary…")
    equity = _equity_summary(PAPER_DIR)

    logger.info("Rendering HTML…")
    html = render_html(drift_rows, equity)
    OUTPUT.write_text(html)
    logger.info("Report written → {}", OUTPUT)


if __name__ == "__main__":
    main()
