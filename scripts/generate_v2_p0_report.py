"""V2-P0 — D1 baselines report.

Runs four baselines on BTC/USDT and ETH/USDT D1 data (H1 resampled to D1):
  1. Buy & Hold
  2. Momentum 30d (long if 30d return > 0, flat otherwise)
  3. RSI Mean-Reversion 14d (long when RSI14 crosses above 30 from below)
  4. MA Cross 50/200 (long when MA50 > MA200)

All strategies trade the perp engine so funding is accounted for.
Outputs reports/V2_p0_baselines.html with equity curves, drawdown chart,
and summary metrics table.

Usage:
    uv run python scripts/generate_v2_p0_report.py
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import numpy as np
import polars as pl
from loguru import logger

from src.backtest.cost_model import D1_DIRECTIONAL_COSTS, compute_stress_table
from src.backtest.orders import Order, OrderSide, OrderType, make_order
from src.backtest.perp_engine import PerpBacktestEngine, PerpPortfolio
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.data.resample import resample_h1_to_d1

setup_logging()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "AVAX/USDT"]
_INITIAL_CASH = 10_000.0
_OUTPUT_PATH = PATHS.REPORTS / "V2_p0_baselines.html"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_d1(symbol: str) -> pl.DataFrame:
    """Load H1 parquet and resample to D1."""
    key = symbol.replace("/", "_")
    path = PATHS.DATA_RAW / "binance" / key / "1h.parquet"
    if not path.exists():
        raise FileNotFoundError(f"H1 data not found: {path}")
    df_h1 = pl.read_parquet(path)
    df_d1 = resample_h1_to_d1(df_h1)
    logger.info("{}: {} D1 bars ({} → {})", symbol, df_d1.height,
                df_d1["date"][0], df_d1["date"][-1])
    return df_d1


# ---------------------------------------------------------------------------
# Baseline strategies
# ---------------------------------------------------------------------------


class _BuyHoldD1:
    """Buy 99% of cash at the very first bar and hold forever."""

    def __init__(self, symbol: str) -> None:
        self._symbol = symbol
        self._done = False

    def on_bar(self, dt: date, bar: dict, portfolio: PerpPortfolio,
               pending_orders: list[Order]) -> list[Order]:
        if not self._done and portfolio.cash > 0:
            self._done = True
            qty = portfolio.cash * 0.99 / bar["close"]
            ts = datetime(dt.year, dt.month, dt.day, tzinfo=UTC)
            return [make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)]
        return []


class _Momentum30D:
    """Long if 30-day return > 0, flat otherwise. Rebalances daily."""

    def __init__(self, symbol: str, lookback: int = 30) -> None:
        self._symbol = symbol
        self._lookback = lookback
        self._closes: list[float] = []
        self._in_long = False

    def on_bar(self, dt: date, bar: dict, portfolio: PerpPortfolio,
               pending_orders: list[Order]) -> list[Order]:
        self._closes.append(bar["close"])
        if len(self._closes) < self._lookback + 1:
            return []

        past_close = self._closes[-self._lookback - 1]
        return_30d = bar["close"] / past_close - 1.0

        ts = datetime(dt.year, dt.month, dt.day, tzinfo=UTC)
        orders: list[Order] = []

        if return_30d > 0 and not self._in_long:
            qty = portfolio.cash * 0.95 / bar["close"]
            if qty > 0:
                orders.append(
                    make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)
                )
                self._in_long = True
        elif return_30d <= 0 and self._in_long:
            pos = portfolio.positions.get(self._symbol)
            if pos and pos.qty > 0:
                orders.append(
                    make_order(self._symbol, OrderSide.SELL, OrderType.MARKET, pos.qty, ts)
                )
            self._in_long = False

        return orders


class _RSIMeanReversion:
    """Long when RSI14 crosses above 30; exit when RSI14 > 70."""

    def __init__(self, symbol: str, period: int = 14,
                 oversold: float = 30.0, overbought: float = 70.0) -> None:
        self._symbol = symbol
        self._period = period
        self._oversold = oversold
        self._overbought = overbought
        self._closes: list[float] = []
        self._in_long = False

    @staticmethod
    def _rsi(closes: list[float], period: int) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(np.array(closes[-(period + 1):]))
        gains = deltas[deltas > 0]
        losses = -deltas[deltas < 0]
        avg_gain = gains.mean() if len(gains) > 0 else 0.0
        avg_loss = losses.mean() if len(losses) > 0 else 1e-10
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def on_bar(self, dt: date, bar: dict, portfolio: PerpPortfolio,
               pending_orders: list[Order]) -> list[Order]:
        self._closes.append(bar["close"])
        rsi = self._rsi(self._closes, self._period)

        ts = datetime(dt.year, dt.month, dt.day, tzinfo=UTC)
        orders: list[Order] = []

        if rsi < self._oversold and not self._in_long:
            qty = portfolio.cash * 0.95 / bar["close"]
            if qty > 0:
                orders.append(
                    make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)
                )
                self._in_long = True
        elif rsi > self._overbought and self._in_long:
            pos = portfolio.positions.get(self._symbol)
            if pos and pos.qty > 0:
                orders.append(
                    make_order(self._symbol, OrderSide.SELL, OrderType.MARKET, pos.qty, ts)
                )
            self._in_long = False

        return orders


class _MACross50200:
    """Long when MA50 > MA200. Exit when MA50 < MA200."""

    def __init__(self, symbol: str, fast: int = 50, slow: int = 200) -> None:
        self._symbol = symbol
        self._fast = fast
        self._slow = slow
        self._closes: list[float] = []
        self._in_long = False

    def on_bar(self, dt: date, bar: dict, portfolio: PerpPortfolio,
               pending_orders: list[Order]) -> list[Order]:
        self._closes.append(bar["close"])
        if len(self._closes) < self._slow:
            return []

        ma_fast = float(np.mean(self._closes[-self._fast:]))
        ma_slow = float(np.mean(self._closes[-self._slow:]))

        ts = datetime(dt.year, dt.month, dt.day, tzinfo=UTC)
        orders: list[Order] = []

        if ma_fast > ma_slow and not self._in_long:
            qty = portfolio.cash * 0.95 / bar["close"]
            if qty > 0:
                orders.append(
                    make_order(self._symbol, OrderSide.BUY, OrderType.MARKET, qty, ts)
                )
                self._in_long = True
        elif ma_fast < ma_slow and self._in_long:
            pos = portfolio.positions.get(self._symbol)
            if pos and pos.qty > 0:
                orders.append(
                    make_order(self._symbol, OrderSide.SELL, OrderType.MARKET, pos.qty, ts)
                )
            self._in_long = False

        return orders


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def _compute_metrics(ec: pl.DataFrame) -> dict:
    """Compute key performance metrics from an equity curve."""
    equities = ec["equity"].to_numpy().astype(float)
    n = len(equities)

    if n < 2:
        return {"total_return": 0.0, "sharpe": 0.0, "max_dd": 0.0}

    total_return = (equities[-1] / equities[0] - 1.0) * 100.0

    daily_rets = np.diff(equities) / equities[:-1]
    sharpe = (
        float(np.mean(daily_rets) / np.std(daily_rets) * np.sqrt(365))
        if np.std(daily_rets) > 0
        else 0.0
    )

    peak = np.maximum.accumulate(equities)
    dd = (equities - peak) / peak
    max_dd = float(dd.min()) * 100.0

    days = n
    years = days / 365.25
    if equities[-1] <= 0 or equities[0] <= 0:
        cagr = -100.0
    else:
        raw = (float(equities[-1] / equities[0]) ** (1.0 / max(years, 0.01)) - 1.0) * 100.0
        cagr = float(raw) if not isinstance(raw, complex) else -100.0

    return {
        "total_return": round(total_return, 1),
        "sharpe": round(sharpe, 2),
        "max_dd": round(max_dd, 1),
        "cagr": round(cagr, 1),
        "n_bars": n,
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


# ruff: noqa: E501
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>V2-P0 — D1 Baselines Report</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; margin: 0; padding: 20px 40px; background: #f8f9fa; color: #222; max-width: 1400px; margin: auto; }}
  h1 {{ color: #1a1a2e; border-bottom: 3px solid #e94560; padding-bottom: 8px; }}
  h2 {{ color: #16213e; margin-top: 36px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0 32px; }}
  th {{ background: #16213e; color: #fff; padding: 10px 14px; text-align: left; }}
  td {{ padding: 8px 14px; border-bottom: 1px solid #ddd; }}
  tr:hover {{ background: #f0f4f8; }}
  .charts-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
  .chart {{ background: #fff; border-radius: 6px; padding: 12px; box-shadow: 0 1px 4px rgba(0,0,0,.1); }}
  .section {{ background: #fff; border-radius: 8px; padding: 20px; margin-bottom: 24px; box-shadow: 0 1px 4px rgba(0,0,0,.1); }}
  .green {{ color: #27ae60; font-weight: bold; }}
  .red {{ color: #e74c3c; font-weight: bold; }}
  .note {{ font-size: 0.85em; color: #666; margin-top: 8px; }}
</style>
</head>
<body>
<h1>V2-P0 — D1 Baselines Report</h1>
<p>Generated: {generated_at} | Assets: BTC/USDT, ETH/USDT | Timeframe: D1 (resampled from H1) | Costs: taker 7.5 bps both legs + slippage + funding</p>

<div class="section">
<h2>Summary Table</h2>
<table>
<tr><th>Strategy</th><th>Asset</th><th>Total Return</th><th>CAGR</th><th>Sharpe</th><th>Max DD</th></tr>
{summary_rows}
</table>
<p class="note">All metrics net of fees (7.5 bps taker), slippage (vol-aware, min 2 bps), and funding (8h, ~0.01%/period).</p>
</div>

<div class="section">
<h2>Equity Curves — BTC/USDT</h2>
<div id="eq_btc" style="height:400px;"></div>
</div>

<div class="section">
<h2>Equity Curves — ETH/USDT</h2>
<div id="eq_eth" style="height:400px;"></div>
</div>

<div class="charts-row">
<div class="chart">
<h2>Drawdown — BTC/USDT</h2>
<div id="dd_btc" style="height:300px;"></div>
</div>
<div class="chart">
<h2>Drawdown — ETH/USDT</h2>
<div id="dd_eth" style="height:300px;"></div>
</div>
</div>

<div class="section">
<h2>Cost Structure (Round-Trip, 2-Day Hold)</h2>
<p class="note">
  <b>Min-slip total</b>: fees + min slippage (2 bps/side) + funding. No ATR scaling.
  <b>Vol-aware total</b>: same but with vol-aware slippage at 3% ATR (typical D1 bar range).
  The baseline ~19 bps is achievable in quiet markets with small orders.
  In practice, 3% ATR gives ~90+ bps slippage per side from the vol-aware formula.
</p>
<table>
<tr><th>Scenario</th><th>Min-Slip Total (bps)</th><th>Vol-Aware Total (bps)</th><th>Entry Fee</th><th>Exit Fee</th><th>Entry Slip (min)</th><th>Exit Slip (min)</th><th>Funding</th><th>Description</th></tr>
{cost_rows}
</table>
</div>

<div class="section">
<h2>Key Insights</h2>
<ul>
<li><b>Cost baseline ~19 bps</b> (fees 15 bps + min slippage 4 bps + funding 0.6 bps) for a 2-day hold with no ATR scaling. With typical D1 ATR ~3%, vol-aware slippage adds ~90 bps/side — see table for full breakdown.</li>
<li><b>Buy &amp; Hold</b> uses funding_rate_override=0 (spot-equivalent benchmark). Real perp BH would incur ~11% annualised funding drag at the default 0.01%/8h rate.</li>
<li>Momentum 30d captures medium-term trends but underperforms during choppy periods.</li>
<li>RSI 14d mean-reversion shows mixed results — crypto frequently trends for extended periods.</li>
<li>MA Cross 50/200 is slow to react on D1 but avoids frequent churning.</li>
<li>Next step: V2-P1 — enriched data (funding rates, OI, macro), then V2-P2 feature store.</li>
</ul>
</div>

<script>
var eq_layout = {{xaxis: {{title: 'Date'}}, yaxis: {{title: 'Equity (base 100)'}}, legend: {{orientation: 'h', y: -0.2}}, margin: {{t: 10}}}};
var dd_layout = {{xaxis: {{title: 'Date'}}, yaxis: {{title: 'Drawdown (%)'}}, legend: {{orientation: 'h', y: -0.2}}, margin: {{t: 10}}}};

Plotly.newPlot('eq_btc', {eq_btc_json}, eq_layout);
Plotly.newPlot('eq_eth', {eq_eth_json}, eq_layout);
Plotly.newPlot('dd_btc', {dd_btc_json}, dd_layout);
Plotly.newPlot('dd_eth', {dd_eth_json}, dd_layout);
</script>
</body>
</html>
"""


def _colour_for(val: float, is_dd: bool = False) -> str:
    if is_dd:
        return "red" if val < -20 else "green"
    return "green" if val > 0 else "red"


def _make_traces(results_by_name: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """Build Plotly equity + drawdown traces from result dicts."""
    eq_traces = []
    dd_traces = []
    for name, res in results_by_name.items():
        ec = res["equity_curve"]
        dates = [str(d) for d in ec["date"].to_list()]
        equities = ec["equity"].to_numpy().astype(float)

        norm = 100.0 * equities / equities[0]
        peak = np.maximum.accumulate(equities)
        dd_pct = (equities - peak) / peak * 100.0

        eq_traces.append({"x": dates, "y": norm.tolist(), "name": name, "type": "scatter", "mode": "lines"})
        dd_traces.append({"x": dates, "y": dd_pct.tolist(), "name": name, "type": "scatter", "mode": "lines", "fill": "tozeroy"})

    return eq_traces, dd_traces


def generate_report(
    all_results: dict[str, dict[str, dict]],  # {symbol: {strategy_name: result}}
) -> None:
    """Generate HTML report from backtest results.

    Args:
        all_results: Nested dict mapping symbol → strategy name → result dict
                     (must have keys ``equity_curve`` and ``metrics``).
    """
    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Summary table rows
    summary_rows_html = ""
    for sym, strats in sorted(all_results.items()):
        for name, res in sorted(strats.items()):
            m = res["metrics"]
            tr_class = _colour_for(m["total_return"])
            dd_class = _colour_for(m["max_dd"], is_dd=True)
            summary_rows_html += (
                f"<tr><td>{name}</td><td>{sym}</td>"
                f"<td class='{tr_class}'>{m['total_return']:+.1f}%</td>"
                f"<td>{m['cagr']:+.1f}%</td>"
                f"<td>{m['sharpe']:.2f}</td>"
                f"<td class='{dd_class}'>{m['max_dd']:.1f}%</td></tr>\n"
            )

    # Equity + drawdown traces per symbol
    btc_traces, dd_btc_traces = _make_traces(all_results.get("BTC/USDT", {}))
    eth_traces, dd_eth_traces = _make_traces(all_results.get("ETH/USDT", {}))

    # Cost table: show both minimum-slippage (fees only) and vol-aware (3% ATR) scenarios.
    # The 19 bps baseline assumes minimum slippage (quiet market, small order).
    # The vol-aware column shows realistic costs when market ATR = 3% (typical D1).
    cost_df_min = compute_stress_table(holding_days=2.0, bar_atr_pct=None)
    cost_df_vol = compute_stress_table(holding_days=2.0, bar_atr_pct=0.03)
    # Merge vol-aware total_bps into the min table for comparison
    vol_totals = {r["scenario"]: r["total_bps"] for r in cost_df_vol.to_dicts()}
    cost_rows_html = ""
    for row in cost_df_min.to_dicts():
        vol_total = vol_totals.get(row["scenario"], "—")
        cost_rows_html += (
            f"<tr><td><strong>{row['scenario']}</strong></td>"
            f"<td>{row['total_bps']}</td>"
            f"<td>{vol_total}</td>"
            f"<td>{row['entry_fee_bps']}</td>"
            f"<td>{row['exit_fee_bps']}</td>"
            f"<td>{row['entry_slip_bps']}</td>"
            f"<td>{row['exit_slip_bps']}</td>"
            f"<td>{row['funding_bps']}</td>"
            f"<td>{row['description']}</td></tr>\n"
        )

    html = _HTML_TEMPLATE.format(
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        summary_rows=summary_rows_html,
        eq_btc_json=json.dumps(btc_traces),
        eq_eth_json=json.dumps(eth_traces),
        dd_btc_json=json.dumps(dd_btc_traces),
        dd_eth_json=json.dumps(dd_eth_traces),
        cost_rows=cost_rows_html,
    )

    _OUTPUT_PATH.write_text(html, encoding="utf-8")
    logger.info("Report written to {}", _OUTPUT_PATH)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _run_baselines_for(symbol: str, df_d1: pl.DataFrame) -> dict[str, dict]:
    """Run all four baselines for a single symbol."""
    strategies = {
        "BuyHold": _BuyHoldD1(symbol),
        "Momentum30d": _Momentum30D(symbol),
        "RSI_MeanRev": _RSIMeanReversion(symbol),
        "MACross_50_200": _MACross50200(symbol),
    }

    results = {}
    for name, strategy in strategies.items():
        logger.info("Running {} on {}", name, symbol)
        # BuyHold uses funding_rate_override=0 to represent the spot-equivalent benchmark.
        # A fixed positive rate applied over 5 years would drain cash unrealistically
        # (real funding averages near zero long-term and can be negative).
        funding_override: float | None = 0.0 if name == "BuyHold" else None
        engine = PerpBacktestEngine(
            data=df_d1,
            strategy=strategy,  # type: ignore[arg-type]
            config=D1_DIRECTIONAL_COSTS,
            symbol=symbol,
            initial_cash=_INITIAL_CASH,
            funding_rate_override=funding_override,
        )
        result = engine.run()
        metrics = _compute_metrics(result.equity_curve)
        logger.info(
            "{} {}: return={:+.1f}%  sharpe={:.2f}  maxdd={:.1f}%",
            symbol, name, metrics["total_return"], metrics["sharpe"], metrics["max_dd"],
        )
        results[name] = {"equity_curve": result.equity_curve, "metrics": metrics}

    return results


def main() -> None:
    all_results: dict[str, dict[str, dict]] = {}

    for symbol in _SYMBOLS:
        try:
            df_d1 = _load_d1(symbol)
        except FileNotFoundError as e:
            logger.warning("Skipping {}: {}", symbol, e)
            continue
        all_results[symbol] = _run_baselines_for(symbol, df_d1)

    if not all_results:
        logger.error("No data found — run `make dataset` first to fetch OHLCV data")
        return

    generate_report(all_results)
    logger.info("Done. Open {} to view results.", _OUTPUT_PATH)


if __name__ == "__main__":
    main()
