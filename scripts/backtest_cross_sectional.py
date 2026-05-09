"""Walk-forward backtest for the V2-P3b Cross-Sectional Momentum strategy.

Runs a multi-asset perp portfolio (long top-1, short bottom-1) on D1 data for
5 assets (BTC/ETH/SOL/BNB/AVAX) over 2021-01-01 → 2026-05-01.

Two variants are evaluated side-by-side:
  * long_short : long top-1 asset, short bottom-1 asset (perp)
  * long_only  : long top-1 asset, no short leg

Walk-forward: 8 test periods (~6 months each) — since there are no learnable
parameters, walk-forward is purely out-of-sample split of the equity curve.

Outputs:
  * JSON results → reports/v2_p3b_results.json
  * Console summary table
  * MLflow run (experiment V2_p3b)

Usage:
    uv run python scripts/backtest_cross_sectional.py
    uv run python scripts/backtest_cross_sectional.py --symbols BTC/USDT ETH/USDT SOL/USDT
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.cost_model import D1_DIRECTIONAL_COSTS
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.strategies.cross_sectional.ranker import MomentumRanker, MomentumRankerConfig
from src.strategies.cross_sectional.strategy import (
    CrossSectionalConfig,
    CrossSectionalMomentumStrategy,
)
from src.strategies.cross_sectional.universe import LiquidityFilter
from src.tracking.mlflow_utils import mlflow_run, log_dict_as_params

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "AVAX/USDT"]
INITIAL_CASH = 10_000.0
N_FOLDS = 8
TAKER_BPS = D1_DIRECTIONAL_COSTS.taker_fee_bps      # 7.5 bps per leg
SLIPPAGE_BPS = D1_DIRECTIONAL_COSTS.slippage_bps_min  # 2.0 bps per leg
ROUND_TRIP_BPS = 2 * (TAKER_BPS + SLIPPAGE_BPS)       # ~19 bps
SHARPE_GATE = 0.8


# ---------------------------------------------------------------------------
# Multi-asset portfolio simulation
# ---------------------------------------------------------------------------

@dataclass
class _Position:
    qty: float        # positive = long, negative = short
    avg_entry: float


class MultiAssetPortfolio:
    """Simple multi-asset margin portfolio for perp simulation.

    Uses margin accounting: cash is only reduced by fees, not by notional.
    Equity = cash + sum(qty_i * (price_i - avg_entry_i)).

    Args:
        initial_cash: Starting capital.
        taker_bps: Taker fee in bps (applied both sides).
        slippage_bps: Slippage per fill in bps.
    """

    def __init__(
        self,
        initial_cash: float,
        taker_bps: float = 7.5,
        slippage_bps: float = 2.0,
    ) -> None:
        self._cash = initial_cash
        self._taker_bps = taker_bps
        self._slippage_bps = slippage_bps
        self._positions: dict[str, _Position] = {}
        self._equity_rows: list[dict] = []
        self._trades: list[dict] = []
        self._total_fees: float = 0.0
        self._total_notional_traded: float = 0.0

    def _cost(self, notional: float) -> float:
        return (self._taker_bps + self._slippage_bps) / 10_000.0 * notional

    def _unrealized_pnl(self, prices: dict[str, float]) -> float:
        return sum(
            pos.qty * (prices.get(sym, pos.avg_entry) - pos.avg_entry)
            for sym, pos in self._positions.items()
        )

    def equity(self, prices: dict[str, float]) -> float:
        """Portfolio equity at current prices."""
        return self._cash + self._unrealized_pnl(prices)

    def close_position(self, symbol: str, price: float) -> None:
        """Close an existing position at price, pay exit costs."""
        pos = self._positions.pop(symbol, None)
        if pos is None or pos.qty == 0.0:
            return
        notional = abs(pos.qty) * price
        cost = self._cost(notional)
        pnl = pos.qty * (price - pos.avg_entry) - cost
        self._cash += pos.qty * (price - pos.avg_entry)
        self._cash -= cost
        self._total_fees += cost
        self._total_notional_traded += notional
        self._trades.append(
            {
                "symbol": symbol,
                "direction": "long" if pos.qty > 0 else "short",
                "qty": abs(pos.qty),
                "entry_price": pos.avg_entry,
                "exit_price": price,
                "pnl_net": pnl,
            }
        )

    def open_position(
        self,
        symbol: str,
        price: float,
        notional: float,
        direction: str,
    ) -> None:
        """Open a new position. direction = 'long' or 'short'."""
        if notional <= 0 or price <= 0:
            return
        cost = self._cost(notional)
        self._cash -= cost
        self._total_fees += cost
        self._total_notional_traded += notional
        qty = notional / price
        if direction == "short":
            qty = -qty
        self._positions[symbol] = _Position(qty=qty, avg_entry=price)

    def record_equity(self, dt: date, prices: dict[str, float]) -> None:
        eq = self.equity(prices)
        self._equity_rows.append({"date": dt, "equity": eq, "cash": self._cash})

    @property
    def trades(self) -> list[dict]:
        return list(self._trades)

    @property
    def total_fees(self) -> float:
        return self._total_fees

    @property
    def total_notional_traded(self) -> float:
        return self._total_notional_traded

    def equity_df(self) -> pl.DataFrame:
        return pl.DataFrame(self._equity_rows)


# ---------------------------------------------------------------------------
# Backtest runner
# ---------------------------------------------------------------------------

def run_backtest(
    strategy: CrossSectionalMomentumStrategy,
    df_assets: dict[str, pl.DataFrame],
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict:
    """Run the cross-sectional backtest.

    Args:
        strategy: CrossSectionalMomentumStrategy instance.
        df_assets: Symbol → D1 DataFrame with 'date' and 'close' columns.
        start_date: First date to include (default: first common date).
        end_date: Last date to include (default: last common date).

    Returns:
        Dictionary with equity_curve, trades, metrics.
    """
    # Build common date grid
    all_dates: list[date] = sorted(
        set(d for df in df_assets.values() for d in df["date"].to_list())
    )
    if start_date:
        all_dates = [d for d in all_dates if d >= start_date]
    if end_date:
        all_dates = [d for d in all_dates if d <= end_date]
    if not all_dates:
        return {"equity_curve": pl.DataFrame(), "trades": [], "metrics": {}}

    portfolio = MultiAssetPortfolio(
        initial_cash=INITIAL_CASH,
        taker_bps=TAKER_BPS,
        slippage_bps=SLIPPAGE_BPS,
    )

    # Pre-index prices for fast lookup
    price_idx: dict[str, dict[date, float]] = {}
    for sym, df in df_assets.items():
        price_idx[sym] = dict(zip(df["date"].to_list(), df["close"].to_list()))

    # Track current target positions (sym -> side)
    current_targets: dict[str, str] = {}  # sym -> 'long'/'short'

    for dt in all_dates:
        prices = {sym: price_idx[sym][dt] for sym in df_assets if dt in price_idx[sym]}

        signals = strategy.generate_signals(df_assets, dt)

        if signals:  # rebalancing day
            new_targets: dict[str, str] = {}
            flat_set: set[str] = set()

            for sig in signals:
                if sig.side in ("long", "short"):
                    new_targets[sig.symbol] = sig.side
                elif sig.side == "flat":
                    flat_set.add(sig.symbol)

            # Close positions that are no longer needed or changed direction
            for sym in list(portfolio._positions.keys()):
                cur_dir = "long" if portfolio._positions[sym].qty > 0 else "short"
                desired = new_targets.get(sym)
                if desired is None or desired != cur_dir:
                    if sym in prices:
                        portfolio.close_position(sym, prices[sym])

            # Open new positions
            eq = portfolio.equity(prices)
            frac = strategy._config.position_fraction

            n_long = len([s for s in signals if s.side == "long"])
            n_short = len([s for s in signals if s.side == "short"])

            for sig in signals:
                if sig.side == "long" and sig.symbol not in portfolio._positions:
                    if sig.symbol in prices and n_long > 0:
                        notional = eq * frac / n_long
                        portfolio.open_position(sig.symbol, prices[sig.symbol], notional, "long")

                elif sig.side == "short" and sig.symbol not in portfolio._positions:
                    if sig.symbol in prices and n_short > 0:
                        notional = eq * frac / n_short
                        portfolio.open_position(sig.symbol, prices[sig.symbol], notional, "short")

            current_targets = new_targets

        portfolio.record_equity(dt, prices)

    ec = portfolio.equity_df()
    trades = portfolio.trades

    # Compute metrics
    metrics = _compute_metrics(ec, trades, df_assets, portfolio)
    return {"equity_curve": ec, "trades": trades, "metrics": metrics}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _sharpe(returns: np.ndarray, freq_per_year: int = 252) -> float:
    if len(returns) < 2 or np.std(returns) < 1e-10:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(freq_per_year))


def _max_drawdown(equity: np.ndarray) -> float:
    if len(equity) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / np.maximum(peak, 1e-9)
    return float(np.min(dd))


def _cagr(equity: np.ndarray, n_days: int) -> float:
    if n_days < 1 or equity[0] <= 0:
        return 0.0
    return float((equity[-1] / equity[0]) ** (365.0 / n_days) - 1.0)


def _beta_vs_btc(
    equity_curve: pl.DataFrame,
    df_btc: pl.DataFrame,
) -> float:
    """Compute strategy beta vs BTC using daily log-returns."""
    ec = equity_curve.sort("date")
    btc = df_btc.sort("date").filter(
        (pl.col("date") >= ec["date"].min()) & (pl.col("date") <= ec["date"].max())
    )
    # Align on common dates
    joined = ec.join(
        btc.select(["date", pl.col("close").alias("btc_close")]),
        on="date",
        how="inner",
    ).sort("date")
    if len(joined) < 10:
        return float("nan")
    strat_ret = np.diff(np.log(joined["equity"].to_numpy()))
    btc_ret = np.diff(np.log(joined["btc_close"].to_numpy()))
    var_btc = float(np.var(btc_ret))
    if var_btc < 1e-12:
        return float("nan")
    cov = float(np.cov(strat_ret, btc_ret)[0, 1])
    return cov / var_btc


def _compute_metrics(
    ec: pl.DataFrame,
    trades: list[dict],
    df_assets: dict[str, pl.DataFrame],
    portfolio: MultiAssetPortfolio,
) -> dict:
    if len(ec) < 2:
        return {}
    equity = ec["equity"].to_numpy()
    n_days = (ec["date"].max() - ec["date"].min()).days  # type: ignore[operator]
    daily_ret = np.diff(np.log(np.maximum(equity, 1e-6)))

    n_trades = len(trades)
    wins = sum(1 for t in trades if t.get("pnl_net", 0) > 0)
    win_rate = wins / n_trades if n_trades > 0 else float("nan")

    # Per-asset contribution
    pnl_by_sym: dict[str, float] = {}
    for t in trades:
        sym = t["symbol"]
        pnl_by_sym[sym] = pnl_by_sym.get(sym, 0.0) + t.get("pnl_net", 0.0)

    # Annual turnover ratio
    avg_equity = float(np.mean(equity))
    if n_days > 0 and avg_equity > 0:
        annual_turnover = portfolio.total_notional_traded / avg_equity * (365.0 / n_days)
    else:
        annual_turnover = float("nan")

    # Beta vs BTC
    btc_df = df_assets.get("BTC/USDT", pl.DataFrame())
    beta = _beta_vs_btc(ec, btc_df) if len(btc_df) > 0 else float("nan")

    return {
        "total_return": float(equity[-1] / equity[0] - 1.0),
        "cagr": _cagr(equity, n_days),
        "sharpe": _sharpe(daily_ret),
        "max_drawdown": _max_drawdown(equity),
        "n_trades": n_trades,
        "win_rate": win_rate,
        "annual_turnover": annual_turnover,
        "total_fees_usd": portfolio.total_fees,
        "beta_vs_btc": beta,
        "pnl_by_symbol": pnl_by_sym,
    }


# ---------------------------------------------------------------------------
# Walk-forward split (8 equal test periods over the full date range)
# ---------------------------------------------------------------------------

def _wf_test_periods(all_dates: list[date], n_folds: int = 8) -> list[tuple[date, date]]:
    """Split date range into n_folds equal test windows."""
    n = len(all_dates)
    fold_size = n // n_folds
    periods = []
    for i in range(n_folds):
        start = all_dates[i * fold_size]
        end = all_dates[min((i + 1) * fold_size - 1, n - 1)]
        periods.append((start, end))
    return periods


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_assets(symbols: list[str]) -> dict[str, pl.DataFrame]:
    """Load V2 feature store for all symbols."""
    assets = {}
    for sym in symbols:
        key = sym.replace("/", "_")
        path = PATHS.DATA_PROCESSED / "feature_store" / f"symbol={key}" / "features_v2.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Feature store not found: {path}")
        df = pl.read_parquet(path).sort("date")
        assets[sym] = df
        logger.info("Loaded {} — {} bars", sym, len(df))
    return assets


def _build_strategy(long_only: bool = False) -> CrossSectionalMomentumStrategy:
    cfg = CrossSectionalConfig(
        n_long=1,
        n_short=0 if long_only else 1,
        long_only=long_only,
        rebalance_weekday=0,
        min_dispersion=0.2,
        position_fraction=0.45,
    )
    ranker_cfg = MomentumRankerConfig(
        horizons_d=[7, 14, 30],
        horizon_weights=[0.3, 0.4, 0.3],
        vol_adjust=True,
        vol_window_d=30,
    )
    ranker = MomentumRanker(ranker_cfg)
    flt = LiquidityFilter(min_volume_usd_30d=50_000_000.0, min_history_days=90)
    return CrossSectionalMomentumStrategy(cfg, ranker, flt)


def main() -> None:
    import argparse

    setup_logging()
    parser = argparse.ArgumentParser(description="V2-P3b Cross-Sectional Momentum backtest")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS)
    args = parser.parse_args()

    symbols = args.symbols
    logger.info("V2-P3b Cross-Sectional Momentum — symbols={}", symbols)

    df_assets = load_assets(symbols)

    all_dates = sorted(set(d for df in df_assets.values() for d in df["date"].to_list()))
    test_periods = _wf_test_periods(all_dates, N_FOLDS)

    results_out: dict = {"long_short": {}, "long_only": {}}

    for variant, lo_flag in [("long_short", False), ("long_only", True)]:
        strat = _build_strategy(long_only=lo_flag)
        label = "Long-Short" if not lo_flag else "Long-Only"

        # Full-period backtest
        full = run_backtest(strat, df_assets)
        m = full["metrics"]
        logger.info(
            "{} full period — Sharpe={:.3f}  MaxDD={:.1%}  Return={:.1%}  "
            "Trades={}  Turnover={:.1f}x  Beta={:.3f}",
            label,
            m.get("sharpe", 0),
            m.get("max_drawdown", 0),
            m.get("total_return", 0),
            m.get("n_trades", 0),
            m.get("annual_turnover", 0),
            m.get("beta_vs_btc", 0),
        )

        # Walk-forward per-fold metrics (on equity sub-curve)
        fold_sharpes: list[float] = []
        fold_results: list[dict] = []
        ec_full = full["equity_curve"]

        for fold_i, (t_start, t_end) in enumerate(test_periods):
            ec_fold = ec_full.filter(
                (pl.col("date") >= t_start) & (pl.col("date") <= t_end)
            )
            if len(ec_fold) < 5:
                continue
            eq = ec_fold["equity"].to_numpy()
            daily_ret = np.diff(np.log(np.maximum(eq, 1e-6)))
            fold_sh = _sharpe(daily_ret)
            fold_sharpes.append(fold_sh)
            fold_results.append({
                "fold": fold_i,
                "start": str(t_start),
                "end": str(t_end),
                "sharpe": round(fold_sh, 3),
                "return": round(float(eq[-1] / eq[0] - 1.0), 4),
                "max_drawdown": round(_max_drawdown(eq), 4),
                "n_days": len(ec_fold),
            })

        median_sharpe = float(np.median(fold_sharpes)) if fold_sharpes else 0.0
        gate_ok = median_sharpe >= SHARPE_GATE

        logger.info(
            "{} walk-forward — Median Sharpe={:.3f}  Gate {}",
            label,
            median_sharpe,
            "✓ PASS" if gate_ok else "✗ FAIL",
        )
        for fr in fold_results:
            logger.info(
                "  Fold {:d} [{} → {}] Sharpe={:.3f}  Return={:.1%}  MaxDD={:.1%}",
                fr["fold"],
                fr["start"],
                fr["end"],
                fr["sharpe"],
                fr["return"],
                fr["max_drawdown"],
            )

        results_out[variant] = {
            "full_metrics": {k: (v if not isinstance(v, float) or not __import__('math').isnan(v) else None)
                             for k, v in m.items()
                             if k != "pnl_by_symbol"},
            "pnl_by_symbol": m.get("pnl_by_symbol", {}),
            "fold_results": fold_results,
            "median_sharpe": round(median_sharpe, 3),
            "gate_pass": gate_ok,
        }

    # Save results JSON
    out_path = PATHS.REPORTS / "v2_p3b_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results_out, f, indent=2, default=str)
    logger.info("Results saved → {}", out_path)

    # Print summary
    print("\n" + "=" * 70)
    print("V2-P3b GATE SUMMARY")
    print("=" * 70)
    for variant in ("long_short", "long_only"):
        r = results_out[variant]
        m = r["full_metrics"]
        label = "Long-Short (perp)" if variant == "long_short" else "Long-Only (spot)"
        gate_str = "✓ PASS" if r["gate_pass"] else "✗ FAIL"
        print(f"\n{label}:")
        print(f"  Median WF Sharpe : {r['median_sharpe']:.3f}  {gate_str}")
        print(f"  Full Sharpe      : {m.get('sharpe', 0):.3f}")
        print(f"  Max Drawdown     : {m.get('max_drawdown', 0):.1%}")
        print(f"  Total Return     : {m.get('total_return', 0):.1%}")
        print(f"  Trades           : {m.get('n_trades', 0)}")
        print(f"  Annual Turnover  : {m.get('annual_turnover', 0):.1f}×")
        print(f"  Beta vs BTC      : {m.get('beta_vs_btc', 0):.3f}")
        pnl = r["pnl_by_symbol"]
        pnl_parts = [f"{k.split('/')[0]}={v:.0f}$" for k, v in sorted(pnl.items(), key=lambda x: -abs(x[1]))]
        print(f"  PnL by asset     : {', '.join(pnl_parts)}")

    # MLflow logging
    try:
        with mlflow_run("V2_p3b", run_name="cross_sectional_walkforward") as _run:
            for variant in ("long_short", "long_only"):
                r = results_out[variant]
                m = r["full_metrics"]
                prefix = f"{variant}."
                log_dict_as_params(
                    {"variant": variant, "n_folds": N_FOLDS,
                     "round_trip_bps": ROUND_TRIP_BPS,
                     "median_sharpe": r["median_sharpe"],
                     "gate_pass": str(r["gate_pass"])},
                    prefix=prefix,
                )
    except Exception as exc:
        logger.warning("MLflow logging failed: {}", exc)


if __name__ == "__main__":
    main()
