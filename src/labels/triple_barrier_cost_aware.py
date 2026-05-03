"""Cost-aware triple-barrier labeling for D1 perpetual-futures strategies.

Extends the V1 triple-barrier with an explicit breakeven adjustment:
the TP barrier is raised and the SL barrier is narrowed so that the label
reflects **net-of-costs** profitability.

Label convention:
    +1  : TP hit first AND net return > cost_floor  (profitable trade)
     0  : timeout (neutral)
    -1  : SL hit first (stop-loss)

The ``cost_floor`` is computed as:
    cost_floor = round_trip_cost_bps / 10_000   (fraction of notional)

For a D1 directional strategy with taker both legs (7.5 + 7.5 bps fees
+ 2 + 2 bps slippage + ~0.9 bps funding × 1 day) the floor is ~20 bps.
This means the TP barrier must be hit AND the net return must exceed ~0.2%.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from loguru import logger

from src.backtest.cost_model import PerpCostConfig, round_trip_cost_bps


def label_triple_barrier_cost_aware(
    df: pl.DataFrame,
    horizon_bars: int,
    tp_mult: float,
    sl_mult: float,
    config: PerpCostConfig,
    bar_atr_pct: float = 0.02,
    holding_days: float = 1.5,
    volatility_col: str = "atr_14",
    close_col: str = "close",
) -> pl.DataFrame:
    """Triple-barrier labeling adjusted for perpetual-futures round-trip costs.

    For each D1 bar at time ``t``:
    1. Compute TP = close[t] * (1 + tp_mult * vol_pct[t])
       and SL = close[t] * (1 - sl_mult * vol_pct[t])
    2. Walk forward up to ``horizon_bars`` days.
    3. If SL is hit first → label = -1.
    4. If TP is hit first:
       - compute gross log-return at the TP bar.
       - if gross_return > cost_floor → label = +1 (net profitable).
       - else → label = 0 (not worth trading after costs).
    5. If neither barrier is hit → label = 0 (timeout).

    The ``volatility_col`` is expected to contain an ATR value in the same
    price units as ``close``.  If absent or all-null, a fallback of 1% × close
    is used.

    Args:
        df: D1 OHLCV DataFrame sorted by date/ts.  Must contain ``close_col``
            and (optionally) ``volatility_col``.
        horizon_bars: Maximum look-ahead in bars (D1 bars).
        tp_mult: ATR multiplier for take-profit barrier.
        sl_mult: ATR multiplier for stop-loss barrier.
        config: PerpCostConfig for the cost floor calculation.
        bar_atr_pct: Assumed ATR fraction of price used in slippage calc
            (passed to round_trip_cost_bps).
        holding_days: Expected holding period for funding cost proration.
        volatility_col: Column with the per-bar ATR estimate.
        close_col: Name of the close price column.

    Returns:
        ``df`` with four new columns (``h`` = horizon_bars):
        - ``label_tb_cost_h{h}`` (i8)   : +1 / 0 / -1.
        - ``label_tb_hit_bar_h{h}`` (i64): bar offset at which barrier was hit.
        - ``label_tb_return_h{h}`` (f64) : gross log-return at hit bar.
        - ``label_tb_net_h{h}`` (f64)    : net log-return (gross − cost_floor).

    Note:
        Last ``horizon_bars`` rows will have ``label_tb_cost_h{h} = 0`` and
        the hit-bar set to ``horizon_bars`` (no forward data available).
    """
    h = horizon_bars
    label_col = f"label_tb_cost_h{h}"
    hit_col = f"label_tb_hit_bar_h{h}"
    ret_col = f"label_tb_return_h{h}"
    net_col = f"label_tb_net_h{h}"

    cost_frac = round_trip_cost_bps(config, bar_atr_pct, holding_days) / 10_000
    logger.debug(
        "Cost-aware triple barrier: horizon={}, tp×={}, sl×={}, cost_floor={:.4f} ({}bps)",
        h, tp_mult, sl_mult, cost_frac, round(cost_frac * 10_000, 2),
    )

    closes = df[close_col].to_numpy().astype(np.float64)

    if volatility_col in df.columns and df[volatility_col].is_not_null().any():
        vols = df[volatility_col].fill_null(strategy="forward").to_numpy().astype(np.float64)
    else:
        logger.warning(
            "Column '{}' absent or all-null — using 1%×close as fallback ATR", volatility_col
        )
        vols = closes * 0.01

    n = len(closes)
    labels = np.zeros(n, dtype=np.int8)
    hit_bars = np.full(n, h, dtype=np.int64)
    log_rets = np.zeros(n, dtype=np.float64)
    net_rets = np.zeros(n, dtype=np.float64)

    for t in range(n):
        entry = closes[t]
        if entry <= 0:
            continue
        vol = vols[t]

        # Barriers in price space
        tp_price = entry + tp_mult * vol
        sl_price = entry - sl_mult * vol

        end = min(t + h, n - 1)
        result: int = 0
        hit_bar: int = h
        gross_ret: float = 0.0

        for i in range(t + 1, end + 1):
            c = closes[i]
            if c <= sl_price:
                result = -1
                hit_bar = i - t
                gross_ret = float(np.log(c / entry))
                break
            if c >= tp_price:
                gross_ret = float(np.log(c / entry))
                net_ret_val = gross_ret - cost_frac
                result = 1 if net_ret_val > 0 else 0
                hit_bar = i - t
                break

        if hit_bar == h:
            gross_ret = float(np.log(closes[min(t + h, n - 1)] / entry))

        net_ret_val = gross_ret - cost_frac
        labels[t] = result
        hit_bars[t] = hit_bar
        log_rets[t] = gross_ret
        net_rets[t] = net_ret_val

    return df.with_columns(
        [
            pl.Series(name=label_col, values=labels),
            pl.Series(name=hit_col, values=hit_bars),
            pl.Series(name=ret_col, values=log_rets),
            pl.Series(name=net_col, values=net_rets),
        ]
    )


def label_distribution_summary(df: pl.DataFrame, label_col: str) -> dict:
    """Compute class distribution of a label column.

    Args:
        df: DataFrame containing the label column.
        label_col: Name of the label column.

    Returns:
        Dict with ``positive_pct``, ``neutral_pct``, ``negative_pct``,
        ``n_total``, ``n_valid``.
    """
    col = df[label_col].drop_nulls()
    n = len(col)
    if n == 0:
        return {"positive_pct": 0.0, "neutral_pct": 0.0, "negative_pct": 0.0,
                "n_total": 0, "n_valid": 0}
    pos = int((col == 1).sum())
    neu = int((col == 0).sum())
    neg = int((col == -1).sum())
    return {
        "positive_pct": round(pos / n * 100, 1),
        "neutral_pct": round(neu / n * 100, 1),
        "negative_pct": round(neg / n * 100, 1),
        "n_total": len(df),
        "n_valid": n,
    }
