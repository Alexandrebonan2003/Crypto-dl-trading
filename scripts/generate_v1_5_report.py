"""Generate V1.5 HTML report: calibration, threshold tuning, vol sizing, funding.

Usage:
    uv run python scripts/generate_v1_5_report.py

Sections:
  1. Probability calibration (LGBM isotonic)
  2. Decision threshold tuning on validation set
  3. Volatility-targeted sizing vs fixed sizing (DL strategy)
  4. Funding rate features: LGBM OHLCV-only vs OHLCV+funding
"""
# ruff: noqa: E501  — HTML template strings are inherently long

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from src.backtest.engine import BacktestEngine
from src.backtest.metrics import compute_all
from src.backtest.slippage import VolatilityAwareSlippage
from src.backtest.threshold_search import search_thresholds
from src.config.constants import DEFAULT_SEED, HORIZON_24H
from src.config.costs import DEFAULT_COSTS
from src.config.logging import setup_logging
from src.config.paths import PATHS
from src.features.funding import compute_funding_features
from src.labels.direction import label_direction
from src.models.baselines.dl_strategy import DLDirectionStrategy
from src.models.baselines.lgbm_baseline import LGBMDirectionBaseline
from src.models.calibration import IsotonicCalibrator, reliability_table
from src.risk.vol_sizing import VolSizedDLStrategy
from src.validation.splits import simple_chronological_split, split_dataframe

setup_logging()

np.random.seed(DEFAULT_SEED)

SYMBOL = "BTC/USDT"
SYM_KEY = "BTC_USDT"
INITIAL_CASH = 10_000.0
WINDOW_SIZE = 48


# ── Helpers ─────────────────────────────────────────────────────────────────

def _load_feature_store() -> pl.DataFrame:
    parquet = PATHS.DATA_PROCESSED / "feature_store" / f"symbol={SYM_KEY}" / "features.parquet"
    if not parquet.exists():
        raise FileNotFoundError(f"Feature store not found: {parquet}. Run 'make features' first.")
    df = pl.read_parquet(parquet)
    df = label_direction(df, horizon_bars=HORIZON_24H, threshold_up=0.0)
    valid_col = f"label_is_valid_h{HORIZON_24H}"
    label_col = f"label_dir_h{HORIZON_24H}"
    df = df.filter(pl.col(valid_col)).with_columns(
        pl.when(pl.col(label_col) == 1).then(1).otherwise(0).cast(pl.Int64).alias("label_binary")
    )
    return df


def _get_feature_cols(df: pl.DataFrame) -> list[str]:
    exclude = frozenset({
        "ts", "symbol", "schema_version", "open", "high", "low", "close", "volume"
    })
    label_pfxs = ("label_", "fwd_")
    num_types = {pl.Float64, pl.Float32, pl.Int8, pl.Int16, pl.Int32, pl.Int64}
    return [
        c for c in df.columns
        if c not in exclude
        and not any(c.startswith(p) for p in label_pfxs)
        and df.schema[c] in num_types
    ]


def _run_backtest(strategy, df_ohlcv: pl.DataFrame) -> dict:
    engine = BacktestEngine(
        data=df_ohlcv,
        strategy=strategy,
        costs=DEFAULT_COSTS,
        slippage_model=VolatilityAwareSlippage(),
        initial_cash=INITIAL_CASH,
    )
    result = engine.run()
    m = compute_all(result)
    return {
        "total_return": m.total_return,
        "sharpe": m.sharpe_ratio,
        "max_dd": m.max_drawdown,
        "n_trades": m.n_trades,
        "calmar": m.calmar_ratio,
    }


def _load_raw_ohlcv() -> pl.DataFrame:
    raw_path = PATHS.DATA_RAW / "binance" / SYM_KEY / "1h.parquet"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw OHLCV not found: {raw_path}. Run 'make dataset' first.")
    return pl.read_parquet(raw_path)


# ── Section 1: LGBM Calibration ──────────────────────────────────────────────

def run_calibration_section(
    df_train: pl.DataFrame,
    df_val: pl.DataFrame,
    df_test: pl.DataFrame,
    feature_cols: list[str],
) -> dict:
    """Train LGBM, get val & test probabilities, apply isotonic calibration."""
    lgbm = LGBMDirectionBaseline(SYMBOL, horizon_bars=HORIZON_24H)
    lgbm.fit(df_train, label_col="label_binary")

    val_probs_raw = lgbm.predict_proba(df_val).to_numpy()
    test_probs_raw = lgbm.predict_proba(df_test).to_numpy()
    val_labels = df_val["label_binary"].to_numpy()
    test_labels = df_test["label_binary"].to_numpy()

    calibrator = IsotonicCalibrator()
    calibrator.fit(val_probs_raw, val_labels)
    cal_metrics = calibrator.calibrate_and_evaluate(test_probs_raw, test_labels)

    test_probs_cal = calibrator.transform(test_probs_raw)

    # Reliability diagram data (uncalibrated vs calibrated)
    rel_before = reliability_table(test_probs_raw, test_labels)
    rel_after = reliability_table(test_probs_cal, test_labels)

    return {
        "brier_before": cal_metrics.brier_before,
        "brier_after": cal_metrics.brier_after,
        "ece_before": cal_metrics.ece_before,
        "ece_after": cal_metrics.ece_after,
        "n_test": cal_metrics.n_samples,
        "rel_before": rel_before,
        "rel_after": rel_after,
        "val_probs": val_probs_raw,
        "val_labels": val_labels,
        "test_probs_raw": test_probs_raw,
        "test_probs_cal": test_probs_cal,
        "test_labels": test_labels,
        "lgbm": lgbm,
        "calibrator": calibrator,
    }


# ── Section 2: Threshold tuning ──────────────────────────────────────────────

def run_threshold_section(
    lgbm: LGBMDirectionBaseline,
    df_val: pl.DataFrame,
    df_test: pl.DataFrame,
    df_ohlcv_val: pl.DataFrame,
    df_ohlcv_test: pl.DataFrame,
) -> dict:
    """Grid search on val, apply best threshold to test."""
    val_probs = lgbm.predict_proba(df_val).to_numpy().tolist()
    val_ts = df_val["ts"].to_list()
    val_preds_df = pl.DataFrame({"ts": val_ts, "prob_up": val_probs})

    def make_strat(tl: float, ts: float) -> DLDirectionStrategy:
        return DLDirectionStrategy(
            val_preds_df, SYMBOL, threshold_long=tl, threshold_short=ts
        )

    val_results = search_thresholds(make_strat, df_ohlcv_val)
    best_tl = val_results[0].threshold_long
    best_ts = val_results[0].threshold_short

    # Apply best threshold to test
    test_probs = lgbm.predict_proba(df_test).to_numpy().tolist()
    test_ts = df_test["ts"].to_list()
    test_preds_df = pl.DataFrame({"ts": test_ts, "prob_up": test_probs})

    strat_default = DLDirectionStrategy(
        test_preds_df, SYMBOL, threshold_long=0.55, threshold_short=0.45
    )
    strat_best = DLDirectionStrategy(
        test_preds_df, SYMBOL, threshold_long=best_tl, threshold_short=best_ts
    )

    metrics_default = _run_backtest(strat_default, df_ohlcv_test)
    metrics_best = _run_backtest(strat_best, df_ohlcv_test)

    return {
        "val_results": val_results,
        "best_tl": best_tl,
        "best_ts": best_ts,
        "metrics_default": metrics_default,
        "metrics_best": metrics_best,
    }


# ── Section 3: Vol sizing ────────────────────────────────────────────────────

def run_vol_sizing_section(df_test: pl.DataFrame, df_ohlcv_test: pl.DataFrame) -> dict:
    """Compare fixed sizing vs vol-targeted sizing on saved DL predictions."""
    pred_path = PATHS.DATA_PROCESSED / "models" / "lstm" / f"{SYM_KEY}_predictions.parquet"
    meta_path = PATHS.DATA_PROCESSED / "models" / "lstm" / f"{SYM_KEY}_meta.json"

    if not pred_path.exists():
        return {  # noqa: E501
            "available": False,
            "reason": "No saved LSTM predictions found. Run make train-lstm first.",
        }

    predictions = pl.read_parquet(pred_path)
    with open(meta_path) as f:
        meta = json.load(f)

    # Filter OHLCV to test period
    test_start = datetime.fromisoformat(meta["test_start"])
    test_end = datetime.fromisoformat(meta["test_end"])
    df_ohlcv_dl_test = df_ohlcv_test.filter(
        (pl.col("ts").dt.date() >= test_start.date())
        & (pl.col("ts").dt.date() <= test_end.date())
    )

    # Vol data from feature store test split
    vol_data = df_test.select(["ts", "realized_vol_std_24h"]).filter(
        (pl.col("ts").dt.date() >= test_start.date())
        & (pl.col("ts").dt.date() <= test_end.date())
    )

    strat_fixed = DLDirectionStrategy(
        predictions, SYMBOL, threshold_long=0.55, threshold_short=0.45, position_pct=0.95
    )
    strat_vol = VolSizedDLStrategy(
        predictions,
        vol_data,
        SYMBOL,
        target_vol_annual=0.15,
        max_position_pct=0.95,
        threshold_long=0.55,
        threshold_short=0.45,
    )

    metrics_fixed = _run_backtest(strat_fixed, df_ohlcv_dl_test)
    metrics_vol = _run_backtest(strat_vol, df_ohlcv_dl_test)

    avg_vol_pct: float = vol_data["realized_vol_std_24h"].drop_nulls().mean() or 0.0  # type: ignore[assignment]

    return {
        "available": True,
        "model": "LSTM",
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
        "test_auc": meta.get("test_auc", 0.0),
        "metrics_fixed": metrics_fixed,
        "metrics_vol": metrics_vol,
        "avg_realized_vol": avg_vol_pct,
    }


# ── Section 4: Funding features ──────────────────────────────────────────────

def run_funding_section(
    df_train: pl.DataFrame,
    df_val: pl.DataFrame,
    df_test: pl.DataFrame,
    df_ohlcv_train: pl.DataFrame,
    df_ohlcv_val: pl.DataFrame,
    df_ohlcv_test: pl.DataFrame,
    feature_cols: list[str],
) -> dict:
    """Compare LGBM OHLCV-only vs OHLCV+funding on test set."""
    funding_path = PATHS.DATA_PROCESSED / "funding" / f"{SYM_KEY}_funding.parquet"
    if not funding_path.exists():
        return {
            "available": False,
            "reason": "Funding data not found. Run 'make fetch-funding' first.",
        }

    df_funding = pl.read_parquet(funding_path)

    # Add funding features to each split
    def add_funding(df: pl.DataFrame) -> pl.DataFrame:
        df_joined = compute_funding_features(df, df_funding)
        return df_joined

    df_train_f = add_funding(df_train)
    df_test_f = add_funding(df_test)

    funding_feature_cols = ["funding_rate", "funding_zscore_30d", "funding_cumulative_7d"]

    # LGBM baseline (already trained, no funding)
    lgbm_base = LGBMDirectionBaseline(SYMBOL, horizon_bars=HORIZON_24H)
    lgbm_base.fit(df_train, label_col="label_binary")

    # LGBM with funding
    lgbm_fund = LGBMDirectionBaseline(SYMBOL, horizon_bars=HORIZON_24H)
    lgbm_fund.fit(df_train_f, label_col="label_binary")

    # AUC comparison
    from sklearn.metrics import roc_auc_score

    base_probs = lgbm_base.predict_proba(df_test).to_numpy()
    fund_probs = lgbm_fund.predict_proba(df_test_f).to_numpy()
    test_labels = df_test["label_binary"].to_numpy()

    auc_base = float(roc_auc_score(test_labels, base_probs))
    auc_fund = float(roc_auc_score(test_labels, fund_probs))

    # Backtest comparison
    def _make_lgbm_strat(model: LGBMDirectionBaseline, df: pl.DataFrame) -> DLDirectionStrategy:
        probs = model.predict_proba(df).to_numpy().tolist()
        ts_list = df["ts"].to_list()
        return DLDirectionStrategy(
            pl.DataFrame({"ts": ts_list, "prob_up": probs}),
            SYMBOL,
            threshold_long=0.55,
            threshold_short=0.45,
        )

    strat_base = _make_lgbm_strat(lgbm_base, df_test)
    strat_fund = _make_lgbm_strat(lgbm_fund, df_test_f)

    metrics_base = _run_backtest(strat_base, df_ohlcv_test)
    metrics_fund = _run_backtest(strat_fund, df_ohlcv_test)

    fund_mean: float = df_funding["funding_rate"].mean() or 0.0  # type: ignore[assignment]
    fund_std: float = df_funding["funding_rate"].std() or 0.0  # type: ignore[assignment]
    funding_stats = {
        "mean": fund_mean,
        "std": fund_std,
        "n_rows": len(df_funding),
    }

    return {
        "available": True,
        "auc_base": auc_base,
        "auc_fund": auc_fund,
        "metrics_base": metrics_base,
        "metrics_fund": metrics_fund,
        "funding_stats": funding_stats,
        "n_funding_features": len(funding_feature_cols),
    }


# ── HTML builder ─────────────────────────────────────────────────────────────

def _pct(x: float) -> str:
    return f"{x:.1%}"


def _f4(x: float) -> str:
    return f"{x:.4f}"


def _row(*vals: str) -> str:
    cells = "".join(f"<td>{v}</td>" for v in vals)
    return f"<tr>{cells}</tr>"


def build_html(cal: dict, thr: dict, vol: dict, fund: dict) -> str:
    # ── Section 1: Calibration
    cal_rows = _row(
        "LGBM (uncalibrated)",
        _f4(cal["brier_before"]),
        _f4(cal["ece_before"]),
    ) + _row(
        "LGBM (isotonic calibrated)",
        _f4(cal["brier_after"]),
        _f4(cal["ece_after"]),
    )

    # Reliability diagram data for Plotly
    rb = cal["rel_before"]
    ra = cal["rel_after"]
    rel_js = f"""
    var rb_x = {[r['mean_confidence'] for r in rb]};
    var rb_y = {[r['fraction_positive'] for r in rb]};
    var ra_x = {[r['mean_confidence'] for r in ra]};
    var ra_y = {[r['fraction_positive'] for r in ra]};
    """

    brier_delta = cal["brier_after"] - cal["brier_before"]
    brier_note = (
        f"Δ Brier = {brier_delta:+.4f} "
        f"({'improved' if brier_delta < 0 else 'worsened / unchanged'})"
    )

    # ── Section 2: Threshold tuning
    val_res = thr["val_results"]
    thr_rows = "".join(
        _row(
            f"{r.threshold_long:.2f}/{r.threshold_short:.2f}",
            f"{r.sharpe:.3f}",
            _pct(r.max_dd),
            str(r.n_trades),
            _pct(r.total_return),
        )
        for r in val_res
    )
    thr_compare_rows = (
        _row(
            "Default (0.55/0.45)",
            f"{thr['metrics_default']['sharpe']:.3f}",
            _pct(thr["metrics_default"]["max_dd"]),
            str(thr["metrics_default"]["n_trades"]),
            _pct(thr["metrics_default"]["total_return"]),
        )
        + _row(
            f"Best val ({thr['best_tl']:.2f}/{thr['best_ts']:.2f})",
            f"{thr['metrics_best']['sharpe']:.3f}",
            _pct(thr["metrics_best"]["max_dd"]),
            str(thr["metrics_best"]["n_trades"]),
            _pct(thr["metrics_best"]["total_return"]),
        )
    )

    # ── Section 3: Vol sizing
    if vol.get("available"):
        vol_rows = (
            _row(
                "LSTM Fixed (95%)",
                f"{vol['metrics_fixed']['sharpe']:.3f}",
                _pct(vol["metrics_fixed"]["max_dd"]),
                str(vol["metrics_fixed"]["n_trades"]),
                _pct(vol["metrics_fixed"]["total_return"]),
            )
            + _row(
                "LSTM Vol-sized (15% target)",
                f"{vol['metrics_vol']['sharpe']:.3f}",
                _pct(vol["metrics_vol"]["max_dd"]),
                str(vol["metrics_vol"]["n_trades"]),
                _pct(vol["metrics_vol"]["total_return"]),
            )
        )
        vol_note = (
            f"Average realized annual vol (24h): {vol['avg_realized_vol']:.1%}. "
            f"LSTM test AUC: {vol['test_auc']:.4f}."
        )
        dd_delta = vol["metrics_vol"]["max_dd"] - vol["metrics_fixed"]["max_dd"]
        vol_summary = (
            f"MaxDD delta: {dd_delta:+.1%} "
            f"({'reduced' if dd_delta < 0 else 'increased or unchanged'})"
        )
    else:
        vol_rows = _row("N/A", vol.get("reason", ""), "", "", "")
        vol_note = vol.get("reason", "")
        vol_summary = ""

    # ── Section 4: Funding
    if fund.get("available"):
        fund_rows = (
            _row(
                "LGBM OHLCV-only",
                _f4(fund["auc_base"]),
                f"{fund['metrics_base']['sharpe']:.3f}",
                _pct(fund["metrics_base"]["max_dd"]),
                str(fund["metrics_base"]["n_trades"]),
            )
            + _row(
                f"LGBM OHLCV+Funding ({fund['n_funding_features']} features)",
                _f4(fund["auc_fund"]),
                f"{fund['metrics_fund']['sharpe']:.3f}",
                _pct(fund["metrics_fund"]["max_dd"]),
                str(fund["metrics_fund"]["n_trades"]),
            )
        )
        auc_delta = fund["auc_fund"] - fund["auc_base"]
        fund_note = (
            f"Funding AUC delta: {auc_delta:+.4f}. "
            f"Mean funding rate: {fund['funding_stats']['mean']:.5f} "
            f"(std {fund['funding_stats']['std']:.5f}), "
            f"{fund['funding_stats']['n_rows']} observations."
        )
    else:
        fund_rows = _row("N/A", fund.get("reason", ""), "", "", "")
        fund_note = fund.get("reason", "")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>V1.5 Report — Calibration, Thresholds, Vol Sizing, Funding</title>
<script src="https://cdn.plot.ly/plotly-2.26.0.min.js"></script>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 40px auto; padding: 0 20px; background:#f8f9fa; }}
  h1 {{ color: #1a1a2e; border-bottom: 3px solid #4a90d9; padding-bottom: 8px; }}
  h2 {{ color: #16213e; margin-top: 40px; }}
  h3 {{ color: #0f3460; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 0.9em; }}
  th {{ background: #4a90d9; color: white; padding: 8px 12px; text-align: left; }}
  td {{ padding: 7px 12px; border-bottom: 1px solid #dee2e6; }}
  tr:nth-child(even) {{ background: #f2f5f8; }}
  .note {{ background: #e8f4fd; border-left: 4px solid #4a90d9; padding: 10px 14px; margin: 12px 0; font-size: 0.9em; }}
  .warn {{ background: #fff3cd; border-left: 4px solid #ffc107; padding: 10px 14px; margin: 12px 0; font-size: 0.9em; }}
  .good {{ color: #155724; font-weight: bold; }}
  .bad  {{ color: #721c24; font-weight: bold; }}
  .chart {{ margin: 20px 0; }}
</style>
</head>
<body>

<h1>V1.5 Report — Calibration, Threshold Tuning, Vol Sizing, Funding Rate</h1>
<p><strong>Symbol:</strong> {SYMBOL} | <strong>Generated:</strong> {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}</p>
<div class="note">
All backtest results are <strong>net of realistic costs</strong> (taker 7.5 bps + volatility-aware slippage,
1-bar execution delay). Test set is chronologically isolated from training. No threshold or model
parameter was selected using test data.
</div>

<h2>1. Probability Calibration (LGBM — Isotonic Regression)</h2>
<p>LGBM probabilities are calibrated post-hoc using isotonic regression fitted on the validation set,
then evaluated on the held-out test set. Good calibration means a predicted probability of 0.6
corresponds to ~60% of cases being positive.</p>

<table>
  <thead><tr><th>Model</th><th>Brier Score</th><th>ECE (10 bins)</th></tr></thead>
  <tbody>{cal_rows}</tbody>
</table>
<div class="note">{brier_note} &nbsp;|&nbsp; Test samples: {cal['n_test']:,}</div>

<h3>Reliability Diagram (test set)</h3>
<div id="rel_chart" class="chart"></div>

<h2>2. Decision Threshold Tuning (LGBM — Validation Set)</h2>
<p>Symmetric threshold pair (long = tl, short = 1 - tl) grid-searched on the validation set only.
Best threshold applied to the test set for a fair comparison.</p>

<h3>Validation-set results (threshold selection)</h3>
<table>
  <thead><tr><th>Long/Short Threshold</th><th>Sharpe</th><th>Max DD</th><th>Trades</th><th>Total Return</th></tr></thead>
  <tbody>{thr_rows}</tbody>
</table>

<h3>Test-set comparison</h3>
<table>
  <thead><tr><th>Configuration</th><th>Sharpe</th><th>Max DD</th><th>Trades</th><th>Total Return</th></tr></thead>
  <tbody>{thr_compare_rows}</tbody>
</table>
<div class="note">
Best threshold on validation: <strong>{thr['best_tl']:.2f} / {thr['best_ts']:.2f}</strong>.
Note: threshold tuning on negative-Sharpe strategies typically cannot reverse the fundamental
signal quality issue — it can only reduce turnover or drawdown marginally.
</div>

<h2>3. Volatility-Targeted Sizing (LSTM)</h2>
<p>Fixed sizing (95% of cash per entry) vs volatility-targeted sizing
(target 15% annualised vol, position scales as target_vol / realized_vol_24h, capped at 95%).
In high-vol regimes the position shrinks; in low-vol regimes it increases up to the cap.
Uses saved LSTM predictions ({vol.get('test_start', 'N/A')} → {vol.get('test_end', 'N/A')}).</p>

<table>
  <thead><tr><th>Strategy</th><th>Sharpe</th><th>Max DD</th><th>Trades</th><th>Total Return</th></tr></thead>
  <tbody>{vol_rows}</tbody>
</table>
<div class="note">{vol_note}</div>
{"<div class='note'>" + vol_summary + "</div>" if vol_summary else ""}

<h2>4. Funding Rate Features (LGBM OHLCV vs OHLCV+Funding)</h2>
<p>Adds 3 causal funding-rate features to LGBM: current funding rate (forward-filled from 8h Binance
futures data), 30-day z-score, and 7-day cumulative sum. Features aligned causally via backward asof
join — no future funding is visible at time t.</p>

<table>
  <thead><tr><th>Model</th><th>AUC</th><th>Sharpe</th><th>Max DD</th><th>Trades</th></tr></thead>
  <tbody>{fund_rows}</tbody>
</table>
<div class="note">{fund_note}</div>

<h2>5. Conclusions</h2>
<ul>
  <li><strong>Calibration:</strong> Isotonic calibration {'improves' if cal['brier_after'] < cal['brier_before'] else 'does not improve'} Brier score (Δ = {cal['brier_after'] - cal['brier_before']:+.4f}). ECE {'improves' if cal['ece_after'] < cal['ece_before'] else 'does not improve'} (Δ = {cal['ece_after'] - cal['ece_before']:+.4f}).</li>
  <li><strong>Threshold tuning:</strong> Best validation threshold ({thr['best_tl']:.2f}/{thr['best_ts']:.2f}) applies to test — Sharpe {thr['metrics_best']['sharpe']:+.3f} vs default Sharpe {thr['metrics_default']['sharpe']:+.3f}.</li>
  <li><strong>Vol sizing:</strong> {"MaxDD " + ("reduced" if vol.get("available") and vol['metrics_vol']['max_dd'] < vol['metrics_fixed']['max_dd'] else "not reduced") + f" ({vol['metrics_vol']['max_dd']:.1%} vs {vol['metrics_fixed']['max_dd']:.1%})" if vol.get("available") else "Not available."}</li>
  <li><strong>Funding features:</strong> {"AUC delta " + f"{fund['auc_fund'] - fund['auc_base']:+.4f}. Signal quality remains insufficient to overcome transaction costs." if fund.get("available") else fund.get("reason", "Not available.")}</li>
</ul>
<div class="warn">
<strong>Honest assessment:</strong> V1.5 improvements are methodological (better calibration,
honest threshold selection, conservative sizing) rather than economical (the fundamental signal
quality of OHLCV-only features at H1 is too low to generate positive returns net of 7.5 bps
taker fees). These enhancements are valuable for research rigour and CV demonstration, not
for finding a profitable strategy.
</div>

<script>
{rel_js}

// Reliability diagram
Plotly.newPlot('rel_chart', [
  {{
    x: rb_x, y: rb_y,
    mode: 'lines+markers', name: 'Uncalibrated',
    line: {{color: '#e74c3c', width: 2}},
    marker: {{size: 8}}
  }},
  {{
    x: ra_x, y: ra_y,
    mode: 'lines+markers', name: 'Calibrated (isotonic)',
    line: {{color: '#2ecc71', width: 2}},
    marker: {{size: 8}}
  }},
  {{
    x: [0, 1], y: [0, 1],
    mode: 'lines', name: 'Perfect calibration',
    line: {{color: '#95a5a6', dash: 'dash', width: 1}}
  }}
], {{
  title: 'Reliability Diagram — LGBM (test set)',
  xaxis: {{title: 'Mean predicted probability', range: [0, 1]}},
  yaxis: {{title: 'Fraction of positives', range: [0, 1]}},
  height: 380,
  legend: {{orientation: 'h'}},
  plot_bgcolor: '#fff', paper_bgcolor: '#f8f9fa'
}});
</script>
</body>
</html>"""
    return html


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Loading feature store...")
    df = _load_feature_store()
    feature_cols = _get_feature_cols(df)
    print(f"  {len(df)} valid rows, {len(feature_cols)} features")

    split = simple_chronological_split(df, train_pct=0.70, val_pct=0.15)
    df_train, df_val, df_test = split_dataframe(df, split)
    print(f"  Train={len(df_train)} Val={len(df_val)} Test={len(df_test)}")

    print("Loading raw OHLCV for backtest engine...")
    df_ohlcv = _load_raw_ohlcv()
    df_ohlcv_train = df_ohlcv.filter(
        (pl.col("ts") >= split.train_start) & (pl.col("ts") <= split.train_end)
    )
    df_ohlcv_val = df_ohlcv.filter(
        (pl.col("ts") >= split.val_start) & (pl.col("ts") <= split.val_end)
    )
    df_ohlcv_test = df_ohlcv.filter(
        (pl.col("ts") >= split.test_start) & (pl.col("ts") <= split.test_end)
    )

    print("Section 1: Calibration...")
    cal = run_calibration_section(df_train, df_val, df_test, feature_cols)
    print(
        f"  Brier: {cal['brier_before']:.4f} → {cal['brier_after']:.4f}  "
        f"ECE: {cal['ece_before']:.4f} → {cal['ece_after']:.4f}"
    )

    print("Section 2: Threshold tuning...")
    thr = run_threshold_section(
        cal["lgbm"], df_val, df_test, df_ohlcv_val, df_ohlcv_test
    )
    print(
        f"  Best val threshold: {thr['best_tl']:.2f}/{thr['best_ts']:.2f}  "
        f"→ test Sharpe {thr['metrics_best']['sharpe']:+.3f} "
        f"(default {thr['metrics_default']['sharpe']:+.3f})"
    )

    print("Section 3: Vol sizing...")
    vol = run_vol_sizing_section(df_test, df_ohlcv_test)
    if vol.get("available"):
        print(
            f"  Fixed MaxDD={vol['metrics_fixed']['max_dd']:.1%}  "
            f"Vol-sized MaxDD={vol['metrics_vol']['max_dd']:.1%}"
        )
    else:
        print(f"  Skipped: {vol.get('reason', '')}")

    print("Section 4: Funding features...")
    fund = run_funding_section(
        df_train, df_val, df_test,
        df_ohlcv_train, df_ohlcv_val, df_ohlcv_test,
        feature_cols,
    )
    if fund.get("available"):
        print(
            f"  AUC base={fund['auc_base']:.4f}  +funding={fund['auc_fund']:.4f}  "
            f"Δ={fund['auc_fund'] - fund['auc_base']:+.4f}"
        )
    else:
        print(f"  Skipped: {fund.get('reason', '')}")

    print("Building HTML report...")
    html = build_html(cal, thr, vol, fund)
    out_path = PATHS.REPORTS / "V1_5_report.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"\nReport written → {out_path}")


if __name__ == "__main__":
    main()
