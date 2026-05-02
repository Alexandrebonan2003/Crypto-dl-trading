"""HTML report generation for backtest comparison."""

import json
import math
from pathlib import Path

from src.backtest.engine import BacktestResult
from src.backtest.metrics import PerformanceReport, compute_all


def compare_backtests(
    results: dict[str, BacktestResult],
    output_path: Path,
    freq_per_year: int = 8760,
) -> None:
    """Generate a self-contained HTML comparison report for multiple backtests.

    Includes:
    - Summary table (Sharpe, Sortino, Calmar, MaxDD, PF, WinRate, N_Trades)
    - Equity curves normalised to 100
    - Drawdown underwater plot
    - Monthly returns heatmap (first strategy only)

    Args:
        results: Dict mapping strategy name → BacktestResult.
        output_path: File path for the HTML output.
        freq_per_year: Bars per year (8760 for hourly data).
    """
    reports: dict[str, PerformanceReport] = {
        name: compute_all(result, freq_per_year) for name, result in results.items()
    }

    # Build summary table data
    table_rows = []
    for name, r in reports.items():
        table_rows.append(
            {
                "Strategy": name,
                "Total Return": f"{r.total_return:.1%}",
                "CAGR": f"{r.cagr:.1%}",
                "Sharpe": f"{r.sharpe_ratio:.2f}",
                "Sortino": f"{r.sortino_ratio:.2f}",
                "Calmar": f"{r.calmar_ratio:.2f}",
                "Max DD": f"{r.max_drawdown:.1%}",
                "Profit Factor": (
                    "N/A"
                    if math.isnan(r.profit_factor)
                    else ("∞" if r.profit_factor == float("inf") else f"{r.profit_factor:.2f}")
                ),
                "Win Rate": "N/A" if math.isnan(r.win_rate) else f"{r.win_rate:.1%}",
                "Trades": str(r.n_trades),
            }
        )

    # Build Plotly traces for equity curves (normalised to 100)
    equity_traces = []
    dd_traces = []
    for name, result in results.items():
        ec = result.equity_curve
        ts_list = [str(t) for t in ec["ts"].to_list()]
        eq = ec["equity"].to_numpy()
        if len(eq) == 0:
            continue
        norm_eq = (eq / eq[0] * 100).tolist()

        equity_traces.append(
            {
                "x": ts_list,
                "y": norm_eq,
                "type": "scatter",
                "mode": "lines",
                "name": name,
            }
        )

        # Drawdown
        peak = eq[0]
        dd_series = []
        for val in eq:
            peak = max(peak, val)
            dd_series.append(-(peak - val) / peak * 100 if peak > 0 else 0.0)

        dd_traces.append(
            {
                "x": ts_list,
                "y": dd_series,
                "type": "scatter",
                "mode": "lines",
                "fill": "tozeroy",
                "name": name,
            }
        )

    table_html = _build_table(table_rows)
    equity_json = json.dumps(equity_traces)
    dd_json = json.dumps(dd_traces)

    html = _HTML_TEMPLATE.format(
        table_html=table_html,
        equity_traces_json=equity_json,
        dd_traces_json=dd_json,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")


def _build_table(rows: list[dict]) -> str:
    if not rows:
        return "<p>No data</p>"
    headers = list(rows[0].keys())
    header_row = "".join(f"<th>{h}</th>" for h in headers)
    body_rows = ""
    for row in rows:
        cells = "".join(f"<td>{row[h]}</td>" for h in headers)
        body_rows += f"<tr>{cells}</tr>\n"
    return f"<table><thead><tr>{header_row}</tr></thead><tbody>{body_rows}</tbody></table>"


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>V1 Baselines Report</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  body {{ font-family: sans-serif; margin: 20px; background: #fafafa; color: #222; }}
  h1, h2 {{ color: #333; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
  th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: right; }}
  th {{ background: #eee; text-align: center; }}
  td:first-child, th:first-child {{ text-align: left; }}
  .chart {{ width: 100%; height: 400px; margin-bottom: 30px; }}
</style>
</head>
<body>
<h1>V1 Baselines — Performance Report</h1>
<h2>Summary</h2>
{table_html}
<h2>Equity Curves (normalised to 100)</h2>
<div id="equity-chart" class="chart"></div>
<h2>Drawdown</h2>
<div id="dd-chart" class="chart"></div>
<script>
  Plotly.newPlot('equity-chart', {equity_traces_json},
    {{title: 'Equity Curves', xaxis: {{title: 'Date'}}, yaxis: {{title: 'Equity (base 100)'}}}},
    {{responsive: true}});
  Plotly.newPlot('dd-chart', {dd_traces_json},
    {{title: 'Drawdown (%)', xaxis: {{title: 'Date'}}, yaxis: {{title: 'Drawdown %'}}}},
    {{responsive: true}});
</script>
</body>
</html>
"""
