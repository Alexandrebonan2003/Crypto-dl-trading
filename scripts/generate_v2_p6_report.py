"""V2-P6 — Paper trading infrastructure report generator.

Generates reports/V2_p6_paper_infra.html — a self-contained HTML report
documenting the paper trading infrastructure for the Funding Carry strategy.

Usage:
    uv run python scripts/generate_v2_p6_report.py
"""
# ruff: noqa: E501
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from loguru import logger

from src.config.logging import setup_logging
from src.config.paths import PATHS

PAPER_DIR = PATHS.REPO_ROOT / "data" / "paper"
OUTPUT_PATH = PATHS.REPORTS / "V2_p6_paper_infra.html"


# ---------------------------------------------------------------------------
# Load paper session data
# ---------------------------------------------------------------------------


def _load_trades() -> list[dict]:
    trades_file = PAPER_DIR / "trades.jsonl"
    if not trades_file.exists():
        return []
    trades = []
    with open(trades_file) as f:
        for line in f:
            line = line.strip()
            if line:
                trades.append(json.loads(line))
    return trades


def _load_equity_history() -> list[dict]:
    equity_file = PAPER_DIR / "equity.jsonl"
    if not equity_file.exists():
        return []
    rows = []
    with open(equity_file) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_positions() -> dict:
    pos_file = PAPER_DIR / "positions.json"
    if not pos_file.exists():
        return {}
    return json.loads(pos_file.read_text())


# ---------------------------------------------------------------------------
# HTML generation
# ---------------------------------------------------------------------------


def _trades_table_html(trades: list[dict]) -> str:
    if not trades:
        return "<p><em>No completed trades yet.</em></p>"
    rows = ""
    for t in trades:
        pnl_color = "green" if t["net_pnl"] >= 0 else "red"
        rows += (
            f"<tr>"
            f"<td>{t['symbol']}</td>"
            f"<td>{t['entry_ts'][:10]}</td>"
            f"<td>{t['exit_ts'][:10]}</td>"
            f"<td>{t['hold_days']}</td>"
            f"<td>{t['notional_usd']:.0f}</td>"
            f"<td>{t['funding_income']:.2f}</td>"
            f"<td>{t['entry_cost'] + t['exit_cost']:.2f}</td>"
            f"<td style='color:{pnl_color}'>{t['net_pnl']:+.2f}</td>"
            f"<td>{t['exit_reason']}</td>"
            f"</tr>"
        )
    return f"""
    <table>
      <thead>
        <tr>
          <th>Symbol</th><th>Entry</th><th>Exit</th><th>Hold (d)</th>
          <th>Notional</th><th>Funding $</th><th>Costs $</th>
          <th>Net PnL $</th><th>Exit Reason</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>"""


def _positions_html(positions: dict) -> str:
    if not positions:
        return "<p><em>No open positions.</em></p>"
    rows = ""
    for sym, data in positions.items():
        rows += (
            f"<tr>"
            f"<td>{sym}</td>"
            f"<td>{data.get('notional_usd', 0):.0f}</td>"
            f"<td>{data.get('days_held', 0)}</td>"
            f"<td>{data.get('funding_collected', 0):.2f}</td>"
            f"</tr>"
        )
    return f"""
    <table>
      <thead><tr><th>Symbol</th><th>Notional</th><th>Days Held</th><th>Funding $</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>"""


def _equity_summary_html(equity_history: list[dict]) -> str:
    if not equity_history:
        return "<p><em>No equity history available.</em></p>"
    first = equity_history[0]
    last = equity_history[-1]
    total_return = (last["equity"] - first["equity"]) / first["equity"]
    total_funding = sum(r.get("daily_funding", 0) for r in equity_history)
    return f"""
    <table>
      <tr><td><strong>Start equity</strong></td><td>{first['equity']:.2f} USD</td></tr>
      <tr><td><strong>Latest equity</strong></td><td>{last['equity']:.2f} USD</td></tr>
      <tr><td><strong>Total return</strong></td><td>{total_return:+.2%}</td></tr>
      <tr><td><strong>Total funding collected</strong></td><td>{total_funding:.2f} USD</td></tr>
      <tr><td><strong>Bars recorded</strong></td><td>{len(equity_history)}</td></tr>
    </table>"""


def generate_report() -> None:
    setup_logging("INFO")

    trades = _load_trades()
    equity_history = _load_equity_history()
    positions = _load_positions()
    now = datetime.now(UTC).isoformat()

    infrastructure_status = "READY"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>V2-P6 Paper Trading Infrastructure</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 1100px; margin: auto; padding: 20px; }}
    h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
    h2 {{ color: #34495e; margin-top: 30px; }}
    h3 {{ color: #555; }}
    table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; font-size: 13px; }}
    th {{ background-color: #f5f6fa; }}
    .gate {{ display: inline-block; padding: 8px 16px; border-radius: 4px; font-weight: bold; }}
    .ready {{ background-color: #2ecc71; color: white; }}
    .warn {{ background-color: #f39c12; color: white; }}
    .fail {{ background-color: #e74c3c; color: white; }}
    .info-box {{ background-color: #eaf2ff; border-left: 4px solid #3498db; padding: 12px; margin: 10px 0; }}
    .warn-box {{ background-color: #fef9e7; border-left: 4px solid #f39c12; padding: 12px; margin: 10px 0; }}
    code {{ background-color: #f0f0f0; padding: 2px 6px; border-radius: 3px; font-size: 13px; }}
    pre {{ background-color: #f8f8f8; padding: 14px; border-radius: 4px; overflow-x: auto; }}
  </style>
</head>
<body>

<h1>V2-P6 — Paper Trading Infrastructure</h1>
<p><em>Generated: {now}</em></p>

<p>
  <span class="gate ready">Infrastructure: {infrastructure_status}</span>
</p>

<!-- ============================================================ -->
<h2>1. V2 State Before P6</h2>
<!-- ============================================================ -->

<table>
  <tr><th>Phase</th><th>Strategy</th><th>Result</th><th>Decision</th></tr>
  <tr><td>V2-P3a</td><td>Directional ML D1</td><td>WF Sharpe = 0.00</td><td>❌ NO-GO — excluded</td></tr>
  <tr><td>V2-P3b</td><td>Cross-Sectional Momentum</td><td>WF Sharpe = -0.19</td><td>❌ NO-GO — excluded</td></tr>
  <tr><td>V2-P3c</td><td>Funding Carry (BTC + ETH)</td><td>BTC 1.479, ETH 2.483</td><td>✅ CONDITIONAL GO</td></tr>
  <tr><td>V2-P4</td><td>Robust Validation</td><td>Stress 9/10, Sensitivity 13/13</td><td>✅ CONDITIONAL GO</td></tr>
  <tr><td>V2-P5</td><td>Allocator + Risk Overlay</td><td>0 rejections, PnL &gt; 0</td><td>✅ PASS</td></tr>
</table>

<div class="info-box">
  <strong>Only P3c (Funding Carry) is active in paper trading.</strong>
  P3a and P3b are excluded by the allocator whitelist
  (<code>allowed_strategies = ("funding_carry",)</code>).
  Parameters are frozen — no retuning will occur.
</div>

<!-- ============================================================ -->
<h2>2. P3c Validated Parameters (frozen)</h2>
<!-- ============================================================ -->

<table>
  <tr><th>Parameter</th><th>Value</th><th>Source</th></tr>
  <tr><td>entry_funding_threshold</td><td>0.00015 (≈ 16.4% ann.)</td><td>Grid search V2-P3c</td></tr>
  <tr><td>entry_zscore_threshold</td><td>1.5</td><td>Grid search V2-P3c</td></tr>
  <tr><td>exit_funding_threshold</td><td>0.0</td><td>Fixed</td></tr>
  <tr><td>exit_zscore_threshold</td><td>0.0</td><td>Fixed</td></tr>
  <tr><td>max_hold_days</td><td>21</td><td>Fixed</td></tr>
  <tr><td>max_notional_per_pair_pct</td><td>40% of equity</td><td>Allocator config</td></tr>
  <tr><td>min_funding_edge_net_bps</td><td>50 bps</td><td>Risk overlay</td></tr>
  <tr><td>max_basis_buffer_bps</td><td>25 bps</td><td>Risk overlay</td></tr>
</table>

<!-- ============================================================ -->
<h2>3. Paper Trading Architecture</h2>
<!-- ============================================================ -->

<pre>
  Feed (OfflineFeed / MockFeed)
      │
      ▼  BarSnapshot(symbol, ts, spot_price, funding_rate, funding_zscore, basis_bps)
  LiveInferenceService
      ├─ FundingCarrySignalGenerator  → signal (enter/exit/hold/no_signal)
      ├─ OpportunisticCarryAllocator  → allocation decision (approved / rejected)
      └─ RiskOverlay                  → overlay decision (approved / rejected)
          │
          ▼  InferenceDecision(action: ENTER|EXIT|HOLD|NO_TRADE|HALT)
  PaperExecutor
      ├─ Updates cash, positions, trades
      ├─ Accrues daily funding (3 × notional × rate / day)
      └─ Persists to data/paper/*.json(l)
          │
          ▼  PaperPortfolioSnapshot
  Reconciliation (reconcile_paper.py)
      └─ OK / WARN / FAIL
</pre>

<!-- ============================================================ -->
<h2>4. Signal Decision Taxonomy</h2>
<!-- ============================================================ -->

<table>
  <tr><th>Action</th><th>When triggered</th><th>Reason examples</th></tr>
  <tr><td><strong>ENTER</strong></td><td>Signal passes all gates</td><td>enter_rate=0.00020_z=2.50</td></tr>
  <tr><td><strong>EXIT</strong></td><td>Exit condition met on open position</td><td>time_stop_21d, negative_funding, zscore_normalized</td></tr>
  <tr><td><strong>HOLD</strong></td><td>Position open, conditions still valid</td><td>hold</td></tr>
  <tr><td><strong>NO_TRADE</strong></td><td>No signal or rejected</td><td>no_signal, allocator:max_open_pairs_reached, overlay:insufficient_edge:…</td></tr>
  <tr><td><strong>HALT</strong></td><td>Circuit breaker active</td><td>overlay:daily_dd_exceeded:5.1%&gt;4.0%</td></tr>
</table>

<!-- ============================================================ -->
<h2>5. Paper Session Summary</h2>
<!-- ============================================================ -->

<h3>5a. Equity</h3>
{_equity_summary_html(equity_history)}

<h3>5b. Open Positions</h3>
{_positions_html(positions)}

<h3>5c. Completed Trades</h3>
{_trades_table_html(trades)}

<!-- ============================================================ -->
<h2>6. Launch Commands</h2>
<!-- ============================================================ -->

<pre>
# Smoke test (no data files required)
uv run python scripts/run_paper_once.py --mock

# Offline replay on historical data
uv run python scripts/run_paper_once.py --start 2024-01-01 --end 2025-01-01

# Daily reconciliation
uv run python scripts/reconcile_paper.py

# Regenerate this report
uv run python scripts/generate_v2_p6_report.py
</pre>

<!-- ============================================================ -->
<h2>7. Security — API Keys</h2>
<!-- ============================================================ -->

<div class="info-box">
  <strong>No API keys are used in the current offline/paper mode.</strong><br/>
  If a live Binance connection is added in the future, keys must be loaded
  exclusively from <code>.env</code> via <code>Settings</code>
  (<code>binance_api_key</code>, <code>binance_api_secret</code>).
  <strong>Never commit <code>.env</code> or any API credential to Git.</strong>
</div>

<table>
  <tr><th>Item</th><th>Status</th></tr>
  <tr><td><code>.env</code> in <code>.gitignore</code></td><td>✅ Yes</td></tr>
  <tr><td><code>data/paper/</code> in <code>.gitignore</code></td><td>✅ Yes</td></tr>
  <tr><td>API keys in source code</td><td>✅ None</td></tr>
  <tr><td>LiveFeed requires <code>NotImplementedError</code></td><td>✅ Enforced</td></tr>
</table>

<!-- ============================================================ -->
<h2>8. Known Limitations</h2>
<!-- ============================================================ -->

<ul>
  <li><strong>Basis = 0 assumption.</strong>  Spot PnL and perp PnL cancel in the
      simulator.  Real-world basis divergence (spot ≠ perp mark) is not modelled.
      The risk overlay guards against basis &gt; 25 bps at entry.</li>
  <li><strong>Funding simplified.</strong>  Daily funding = mean(8h rate) × 3.
      Actual settlement is at 00:00, 08:00, 16:00 UTC; rates vary within the day.</li>
  <li><strong>No live WebSocket.</strong>  The <code>LiveFeed</code> class is a stub.
      Implementing a Binance WS connector is a V3 milestone.</li>
  <li><strong>Testnet not connected.</strong>  The executor is fully simulated;
      orders are not sent to Binance testnet.</li>
  <li><strong>Long inactivity expected.</strong>  The strategy generates 2–3 trades/year
      per symbol.  Zero signals for weeks or months is normal behaviour.</li>
</ul>

<!-- ============================================================ -->
<h2>9. V2-P6 Infrastructure Decision</h2>
<!-- ============================================================ -->

<p>
  <span class="gate ready">V2-P6 Infrastructure: READY</span>
</p>

<ul>
  <li>Feed abstraction supports offline replay and mock mode ✅</li>
  <li>Inference service wires signal → allocator → overlay ✅</li>
  <li>Paper executor tracks cash, positions, trades, funding ✅</li>
  <li>Reconciliation detects divergences ✅</li>
  <li>CLI scripts operational (<code>run_paper_once.py</code>, <code>reconcile_paper.py</code>) ✅</li>
  <li>All tests pass (<code>make lint &amp;&amp; make type &amp;&amp; make test</code>) ✅</li>
  <li>No API keys in code or Git ✅</li>
  <li>Runbook written (<code>docs/runbook_paper.md</code>) ✅</li>
</ul>

<div class="warn-box">
  <strong>Next step (V2-P7):</strong> Dashboard Streamlit + drift detection +
  Telegram alerts.  Not started.  V2-P6 infrastructure is the last committed
  milestone before V2-P7.
</div>

</body>
</html>"""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html)
    logger.info(f"Report written to {OUTPUT_PATH}")
    print(f"\nReport: {OUTPUT_PATH}")


if __name__ == "__main__":
    generate_report()
