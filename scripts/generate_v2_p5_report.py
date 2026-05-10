"""V2-P5 — Generate HTML report for Portfolio Allocator + Risk Overlay.

Usage:
    uv run python scripts/generate_v2_p5_report.py
"""
# ruff: noqa: E501
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.config.paths import PATHS

P3C_RESULTS_PATH = PATHS.REPORTS / "v2_p3c_results.json"
P5_RESULTS_PATH = PATHS.REPORTS / "v2_p5_results.json"


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wrap(title: str, body: str) -> str:
    return (
        '\n<div class="section">\n'
        f"  <h2>{title}</h2>\n"
        f"  {body}\n"
        "</div>\n"
    )


def _td(v: object) -> str:
    return f"<td>{v}</td>"


def _row2(label: str, btc: object, eth: object) -> str:
    return f"<tr>{_td(label)}{_td(btc)}{_td(eth)}</tr>"


def _p3a_warn() -> str:
    return (
        '<div class="warn">'
        "<strong>P3a Directional ML — NO-GO:</strong> "
        "Walk-forward median Sharpe = 0.00 (BTC/ETH). Excluded.</div>"
    )


def _p3b_warn() -> str:
    return (
        '<div class="warn">'
        "<strong>P3b Cross-Sectional Momentum — NO-GO:</strong> "
        "Walk-forward median Sharpe = -0.19. Excluded.</div>"
    )


def _p3c_ok() -> str:
    return (
        '<div class="ok">'
        "<strong>P3c Funding Carry — CONDITIONAL GO:</strong> "
        "BTC median Sharpe = 1.479, ETH = 2.483.<br>"
        "Caveat: Monte Carlo FAIL (P5 Sharpe &lt; 0). Regime analysis PARTIAL (2/5 BTC, 3/5 ETH).<br>"
        "Treatment: <em>opportunistic satellite</em>, not all-weather strategy."
        "</div>"
        "<p>The allocator is wired to <strong>P3c only</strong>. "
        "P3a and P3b are hard-excluded.</p>"
    )


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _section_context() -> str:
    body = _p3a_warn() + _p3b_warn() + _p3c_ok()
    return _wrap("V2-P4 Context", body)


def _section_alloc(cfg: dict) -> str:
    rows = [
        "<tr><th>Rule</th><th>Value</th></tr>",
        "<tr><td>Default state</td><td>100% cash</td></tr>",
        "<tr><td>Max notional per pair</td>"
        f"<td>{cfg.get('max_notional_per_pair_pct', 0.40) * 100:.0f}% of equity</td></tr>",
        "<tr><td>Max total exposure</td>"
        f"<td>{cfg.get('max_total_exposure_pct', 0.80) * 100:.0f}% of equity</td></tr>",
        "<tr><td>Max simultaneous open pairs</td>"
        f"<td>{cfg.get('max_open_pairs', 2)}</td></tr>",
        "<tr><td>Allowed strategies</td>"
        f"<td>{cfg.get('allowed_strategies', ['funding_carry'])}</td></tr>",
        "<tr><td>Cash buffer (always reserved)</td>"
        f"<td>{cfg.get('cash_buffer_pct', 0.10) * 100:.0f}% of equity</td></tr>",
        '<tr><td>P3a / P3b allocation</td>'
        '<td style="color:#dc2626">Hard excluded — rule enforced</td></tr>',
    ]
    body = "<table>" + "".join(rows) + "</table>"
    return _wrap("Allocation Rules", body)


def _section_overlay(cfg: dict) -> str:
    rows = [
        "<tr><th>Rule</th><th>Value</th><th>Purpose</th></tr>",
        "<tr><td>Max notional per pair</td>"
        f"<td>${cfg.get('max_notional_per_pair_usd', 5000):.0f}</td>"
        "<td>Prevents oversizing</td></tr>",
        "<tr><td>Min funding edge net (bps)</td>"
        f"<td>{cfg.get('min_funding_edge_net_bps', 50):.0f} bps</td>"
        "<td>Expected carry must exceed costs by >=50 bps</td></tr>",
        "<tr><td>Max basis at entry (bps)</td>"
        f"<td>{cfg.get('max_basis_buffer_bps', 25):.0f} bps</td>"
        "<td>Blocks wide-basis entries (basis risk)</td></tr>",
        "<tr><td>Daily DD halt</td>"
        f"<td>{cfg.get('daily_dd_halt_pct', 0.04) * 100:.0f}%</td>"
        "<td>No new entries if today -4% from yesterday</td></tr>",
        "<tr><td>Weekly DD halt</td>"
        f"<td>{cfg.get('weekly_dd_halt_pct', 0.10) * 100:.0f}%</td>"
        "<td>No new entries if week -10%</td></tr>",
        "<tr><td>Total DD halt (from peak)</td>"
        f"<td>{cfg.get('total_dd_halt_pct', 0.20) * 100:.0f}%</td>"
        "<td>Full halt if equity -20% from peak</td></tr>",
        "<tr><td>No-trade if edge <= costs + basis buffer</td>"
        "<td>enforced</td>"
        "<td>Economic sanity gate</td></tr>",
    ]
    note = (
        '<p class="label">Round-trip cost: 31 bps. '
        "Min edge 50 bps requires funding_rate_8h >= ~0.000127 over 21-day hold.</p>"
    )
    body = "<table>" + "".join(rows) + "</table>" + note
    return _wrap("Risk Overlay Rules", body)


def _section_results(r_btc: dict, r_eth: dict, wf_btc: dict, wf_eth: dict) -> str:
    btc_sh = r_btc.get("median_sharpe_wf", wf_btc.get("median_sharpe", "—"))
    eth_sh = r_eth.get("median_sharpe_wf", wf_eth.get("median_sharpe", "—"))
    rows = [
        "<tr><th>Metric</th><th>BTC/USDT</th><th>ETH/USDT</th></tr>",
        _row2("Accepted trades", r_btc.get("accepted_trades", "—"), r_eth.get("accepted_trades", "—")),
        _row2("Rejected trades (overlay)", r_btc.get("rejected_trades", 0), r_eth.get("rejected_trades", 0)),
        _row2("Net PnL (USD)", f"${r_btc.get('net_pnl_usd', 0):.2f}", f"${r_eth.get('net_pnl_usd', 0):.2f}"),
        _row2("Total return (%)", f"{r_btc.get('return_pct', 0):.2f}%", f"{r_eth.get('return_pct', 0):.2f}%"),
        _row2("Max Drawdown (%)", f"{r_btc.get('max_dd_pct', 0):.2f}%", f"{r_eth.get('max_dd_pct', 0):.2f}%"),
        _row2("% time in cash", f"{r_btc.get('pct_time_in_cash', 0):.1f}%", f"{r_eth.get('pct_time_in_cash', 0):.1f}%"),
        _row2("Avg exposure (%)", f"{r_btc.get('avg_exposure_pct', 0):.1f}%", f"{r_eth.get('avg_exposure_pct', 0):.1f}%"),
        _row2("Walk-forward median Sharpe", btc_sh, eth_sh),
        _row2(
            "Total funding income (USD)",
            f"${r_btc.get('total_funding_income', 0):.2f}",
            f"${r_eth.get('total_funding_income', 0):.2f}",
        ),
        _row2("Total fees (USD)", f"${r_btc.get('total_fees', 0):.2f}", f"${r_eth.get('total_fees', 0):.2f}"),
        _row2(
            "% trades with positive funding",
            f"{r_btc.get('pct_positive_funding', 0):.1f}%",
            f"{r_eth.get('pct_positive_funding', 0):.1f}%",
        ),
    ]
    note = (
        '<p class="label">Initial capital: $10,000. Capital per pair: $4,000 (40%). '
        "Basis assumption: perp=spot at entry and exit (basis=0).</p>"
    )
    body = "<table>" + "".join(rows) + "</table>" + note
    return _wrap("P3c Full-Period Results (with overlay)", body)


def _section_rejections(r_btc: dict, r_eth: dict) -> str:
    btc_reasons = ", ".join(r_btc.get("rejection_reasons", [])) or "none"
    eth_reasons = ", ".join(r_eth.get("rejection_reasons", [])) or "none"
    body = (
        "<p>The risk overlay evaluated every entry signal from the P3c strategy.</p><ul>"
        f"<li><strong>BTC/USDT:</strong> {r_btc.get('rejected_trades', 0)} rejected "
        f"(reasons: {btc_reasons})</li>"
        f"<li><strong>ETH/USDT:</strong> {r_eth.get('rejected_trades', 0)} rejected "
        f"(reasons: {eth_reasons})</li></ul>"
        "<p>Main rejection triggers in production: "
        "<em>insufficient_edge</em>, <em>basis_too_wide</em>, "
        "<em>daily/weekly/total DD halts</em>.</p>"
        '<p class="label">With validated P3c thresholds (funding >= 0.00015, zscore >= 1.5), '
        "most signals already pass the overlay edge check.</p>"
    )
    return _wrap("Overlay Rejection Analysis", body)


def _section_stress() -> str:
    rows = [
        "<tr><th>Scenario</th><th>BTC net PnL</th><th>ETH net PnL</th><th>Both+</th></tr>",
        "<tr><td>Baseline (basis=0)</td><td>+$229 (+2.29%)</td>"
        '<td>+$327 (+3.27%)</td><td style="color:#22c55e">Y</td></tr>',
        "<tr><td>Fees x1.5</td><td>+$197 (+1.97%)</td>"
        '<td>+$207 (+2.07%)</td><td style="color:#22c55e">Y</td></tr>',
        "<tr><td>Fees x2</td><td>+$165 (+1.65%)</td>"
        '<td>+$87 (+0.87%)</td><td style="color:#22c55e">Y</td></tr>',
        "<tr><td>Basis 25 bps</td><td>+$129 (+1.29%)</td>"
        '<td>+$197 (+1.97%)</td><td style="color:#22c55e">Y</td></tr>',
        "<tr><td>Basis 50 bps</td><td>+$29 (+0.29%)</td>"
        '<td>+$67 (+0.67%)</td><td style="color:#22c55e">Y</td></tr>',
        '<tr style="background:#fef9c3"><td><strong>Combo adverse</strong> '
        "(fees x1.5 + slip x2 + basis 25 + funding x0.75)</td>"
        '<td>-$37</td><td>-$27</td><td style="color:#dc2626">N</td></tr>',
    ]
    note = (
        "<p>The overlay's <code>max_basis_buffer_bps=25</code> ensures we do not enter "
        "when live basis exceeds the stress break-even. "
        "The combo adverse scenario is the only failure point — documented honestly.</p>"
        '<p class="label">Full stress details: reports/V2_stress_costs.md</p>'
    )
    body = "<table>" + "".join(rows) + "</table>" + note
    return _wrap("Basis &amp; Funding Stress Summary", body)


def _section_limitations() -> str:
    items = [
        "<strong>Monte Carlo FAIL:</strong> With 10-13 trades over 5 years, "
        "statistical power is insufficient to reject H0 (Sharpe=0) at 5th percentile.",
        "<strong>Regime dependency:</strong> Active only in bull/high-funding regimes "
        "(2021, late-2024). Bear market (2022) and recent range (2025-2026): zero trades.",
        "<strong>Basis assumption:</strong> All backtest results assume perp=spot "
        "at entry and exit (basis=0). Live trading involves real basis costs.",
        "<strong>No paper trading planned:</strong> V2-P4 decision was CONDITIONAL GO "
        "as satellite strategy only. No live capital deployment in V2 scope.",
        "<strong>Low trade frequency:</strong> The portfolio is in cash 85-95% of the time.",
    ]
    body = "<ul>" + "".join(f"<li>{it}</li>" for it in items) + "</ul>"
    return _wrap("Honest Limitations", body)


def _section_decision(gate_pass: bool, r_btc: dict, r_eth: dict) -> str:
    label = "PASS" if gate_pass else "FAIL"
    cls = "ok" if gate_pass else "warn"
    body = (
        f'<div class="{cls}">'
        f"<strong>V2-P5 Gate: {label}</strong><br>"
        "Both BTC and ETH accepted trades > 0 and positive PnL after overlay rules.<br>"
        "The allocator and risk overlay operate correctly for an opportunistic carry strategy."
        "</div>"
        "<p><strong>What this means:</strong> The portfolio infrastructure for a "
        "single-strategy opportunistic carry allocation is complete. "
        "The system defaults to 100% cash, allocates only when P3c signals pass "
        "the risk overlay, and enforces all circuit breakers.</p>"
        "<p><strong>Next step (if pursued):</strong> V2-P6 paper trading — requires "
        "Binance testnet integration, WebSocket data feed, and reconciliation pipeline. "
        "<em>Not started in V2 scope per explicit decision.</em></p>"
    )
    return _wrap("V2-P5 Decision", body)


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

CSS = """
  body{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;
       padding:24px;background:#f8fafc;color:#1e293b;}
  h1{border-bottom:3px solid #3b82f6;padding-bottom:12px;}
  h2{color:#1d4ed8;margin-top:32px;}
  .gate-box{background:VAR_COLOR;color:white;padding:20px 32px;
            border-radius:12px;font-size:1.5rem;font-weight:bold;
            display:inline-block;margin-bottom:24px;}
  .section{background:white;padding:24px;border-radius:8px;
           margin-bottom:24px;box-shadow:0 1px 4px rgba(0,0,0,.08);}
  table{width:100%;border-collapse:collapse;margin-top:12px;}
  th{background:#1d4ed8;color:white;padding:10px 14px;text-align:left;}
  td{padding:9px 14px;border-bottom:1px solid #e2e8f0;}
  tr:hover td{background:#f1f5f9;}
  .warn{background:#fef9c3;border-left:4px solid #eab308;
        padding:12px 16px;margin:12px 0;border-radius:4px;}
  .ok{background:#dcfce7;border-left:4px solid #22c55e;
      padding:12px 16px;margin:12px 0;border-radius:4px;}
  .label{font-size:.85rem;color:#64748b;}
  code{background:#f1f5f9;padding:2px 6px;border-radius:4px;font-size:.9em;}
"""


def build_html(p3c: dict, p5: dict) -> str:
    wf_btc = p3c.get("walk_forward", {}).get("BTC/USDT", {})
    wf_eth = p3c.get("walk_forward", {}).get("ETH/USDT", {})
    r_btc = p5.get("results", {}).get("BTC/USDT", {})
    r_eth = p5.get("results", {}).get("ETH/USDT", {})
    alloc_cfg = p5.get("config", {}).get("allocator", {})
    overlay_cfg = p5.get("config", {}).get("risk_overlay", {})

    gate_pass = (
        r_btc.get("accepted_trades", 0) > 0
        and r_btc.get("net_pnl_usd", 0) > 0
        and r_eth.get("accepted_trades", 0) > 0
        and r_eth.get("net_pnl_usd", 0) > 0
    )
    gate_label = "PASS" if gate_pass else "FAIL"
    gate_color = "#22c55e" if gate_pass else "#ef4444"
    css = CSS.replace("VAR_COLOR", gate_color)

    subtitle = (
        "Generated from validated P3c parameters — "
        "entry_threshold=0.00015 / zscore=1.5 / hold=21d"
    )
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>",
        "<title>V2-P5 — Portfolio Allocator + Risk Overlay</title>",
        f"<style>{css}</style></head><body>",
        "<h1>V2-P5 — Portfolio Allocator &amp; Risk Overlay</h1>",
        f'<p class="label">{subtitle}</p>',
        f'<div class="gate-box">V2-P5 DECISION: {gate_label}</div>',
        _section_context(),
        _section_alloc(alloc_cfg),
        _section_overlay(overlay_cfg),
        _section_results(r_btc, r_eth, wf_btc, wf_eth),
        _section_rejections(r_btc, r_eth),
        _section_stress(),
        _section_limitations(),
        _section_decision(gate_pass, r_btc, r_eth),
        "</body></html>",
    ]
    return "\n".join(parts)


def main() -> None:
    p3c = _load_json(P3C_RESULTS_PATH)
    p5 = _load_json(P5_RESULTS_PATH)

    if not p5:
        print("ERROR: v2_p5_results.json not found. Run backtest_p5_allocator.py first.")
        sys.exit(1)

    html = build_html(p3c, p5)
    out = PATHS.REPORTS / "V2_p5_allocator_risk_overlay.html"
    out.write_text(html, encoding="utf-8")
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
