"""Triple-barrier labeling: +1 (TP), -1 (SL), or 0 (timeout)."""

from __future__ import annotations

import numpy as np
import polars as pl
from loguru import logger


def label_triple_barrier(
    df: pl.DataFrame,
    horizon_bars: int,
    tp_mult: float,
    sl_mult: float,
    volatility_col: str = "atr_24h",
    close_col: str = "close",
) -> pl.DataFrame:
    """Vectorized triple-barrier labeling.

    For each bar ``t``:
    - The TP level = close[t] + tp_mult * volatility[t]
    - The SL level = close[t] - sl_mult * volatility[t]
    - Walk forward up to ``horizon_bars`` to find which barrier is hit first.
    - label_tb_h{h} = +1 (TP first), -1 (SL first), 0 (timeout)

    Requires a volatility column already present in ``df``. If the column is absent
    or all null, a constant ATR of 1% of close is used as fallback (with a warning).

    Args:
        df: OHLCV DataFrame with a volatility column, sorted by ``ts``.
        horizon_bars: Maximum number of bars to wait for a barrier to be hit.
        tp_mult: Multiplier on volatility for the take-profit barrier.
        sl_mult: Multiplier on volatility for the stop-loss barrier.
        volatility_col: Column name of the per-bar volatility estimate.
        close_col: Name of the close price column.

    Returns:
        DataFrame with three new columns:
        - ``label_tb_h{h}`` (i8): +1 / -1 / 0
        - ``label_tb_hit_bar_h{h}`` (i64): bar index at which the barrier was hit
          (horizon_bars if timeout)
        - ``label_tb_return_h{h}`` (f64): actual log-return at the barrier hit bar
    """
    h = horizon_bars
    label_col = f"label_tb_h{h}"
    hit_col = f"label_tb_hit_bar_h{h}"
    ret_col = f"label_tb_return_h{h}"

    logger.debug("Computing triple-barrier labels: horizon={}, tp={}, sl={}", h, tp_mult, sl_mult)

    closes = df[close_col].to_numpy()
    if volatility_col in df.columns and df[volatility_col].is_not_null().any():
        vols = df[volatility_col].fill_null(strategy="forward").to_numpy()
    else:
        logger.warning(
            "Column '{}' absent or all-null — using 1% of close as fallback ATR", volatility_col
        )
        vols = closes * 0.01

    n = len(closes)
    labels = np.zeros(n, dtype=np.int8)
    hit_bars = np.full(n, h, dtype=np.int64)
    log_rets = np.zeros(n, dtype=np.float64)

    for t in range(n):
        entry = closes[t]
        vol = vols[t]
        tp = entry + tp_mult * vol
        sl = entry - sl_mult * vol

        end = min(t + h, n - 1)
        result = 0
        hit_bar = h

        for i in range(t + 1, end + 1):
            c = closes[i]
            if c >= tp:
                result = 1
                hit_bar = i - t
                break
            if c <= sl:
                result = -1
                hit_bar = i - t
                break

        labels[t] = result
        hit_bars[t] = hit_bar
        log_rets[t] = float(np.log(closes[min(t + hit_bar, n - 1)] / entry)) if entry > 0 else 0.0

    return df.with_columns([
        pl.Series(name=label_col, values=labels),
        pl.Series(name=hit_col, values=hit_bars),
        pl.Series(name=ret_col, values=log_rets),
    ])
