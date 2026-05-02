"""Momentum features — strictly causal, no lookahead.

All features at time t use only data available at bar close time t:
close_t is used (known at bar close), but no future data (t+1, t+2, ...) is ever used.
"""

from __future__ import annotations

import numpy as np
import polars as pl

_HORIZONS: list[int] = [1, 4, 24, 168, 720]
_ZSCORE_WINDOW: int = 720  # 30-day normalization window for z-scores


def compute_momentum_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """Compute momentum features from OHLCV data.

    Per-horizon (H ∈ {1, 4, 24, 168, 720}):
        - log_return_{H}h: log(close_t / close_{t-H})
        - simple_return_{H}h: (close_t / close_{t-H}) - 1
        - roc_zscore_{H}h: rolling z-score of log_return over a 720-bar window

    Composites:
        - macd_line, macd_signal, macd_hist  (EMA 12 / 26 / 9)
        - momentum_14: close_t - close_{t-14}
        - price_accel: log_return_24h_t - log_return_24h_{t-24}
        - distance_from_max_30d: close / rolling_max_720h_lagged - 1
        - distance_from_min_30d: close / rolling_min_720h_lagged - 1
        - time_since_new_high_30d: bars since last 30d high (NaN before enough history)

    Args:
        df_ohlcv: OHLCV DataFrame with columns ts, open, high, low, close, volume.
                  Must be sorted by ts ascending.

    Returns:
        DataFrame with all original columns plus momentum feature columns.
    """
    df = df_ohlcv.sort("ts")

    # ---- Per-horizon returns ----
    for h in _HORIZONS:
        log_close = pl.col("close").log()
        df = df.with_columns(
            (log_close - log_close.shift(h)).alias(f"log_return_{h}h"),
            (pl.col("close") / pl.col("close").shift(h) - 1.0).alias(f"simple_return_{h}h"),
        )
        # Rolling z-score of log return
        col = f"log_return_{h}h"
        min_s = max(12, _ZSCORE_WINDOW // 8)
        df = df.with_columns(
            pl.col(col).rolling_mean(
                window_size=_ZSCORE_WINDOW, min_samples=min_s
            ).alias(f"_lr_mean_{h}"),
            pl.col(col).rolling_std(
                window_size=_ZSCORE_WINDOW, min_samples=min_s
            ).alias(f"_lr_std_{h}"),
        )
        df = df.with_columns(
            pl.when(pl.col(f"_lr_std_{h}") > 0)
            .then(
                (pl.col(col) - pl.col(f"_lr_mean_{h}")) / pl.col(f"_lr_std_{h}")
            )
            .otherwise(0.0)
            .alias(f"roc_zscore_{h}h")
        )
        df = df.drop([f"_lr_mean_{h}", f"_lr_std_{h}"])

    # ---- MACD (EMA 12 / 26 / 9, adjust=False for strict causality) ----
    df = df.with_columns(
        pl.col("close").ewm_mean(span=12, adjust=False).alias("_ema12"),
        pl.col("close").ewm_mean(span=26, adjust=False).alias("_ema26"),
    )
    df = df.with_columns(
        (pl.col("_ema12") - pl.col("_ema26")).alias("macd_line"),
    )
    df = df.with_columns(
        pl.col("macd_line").ewm_mean(span=9, adjust=False).alias("macd_signal"),
    )
    df = df.with_columns(
        (pl.col("macd_line") - pl.col("macd_signal")).alias("macd_hist"),
    )
    df = df.drop(["_ema12", "_ema26"])

    # ---- Momentum 14 ----
    df = df.with_columns(
        (pl.col("close") - pl.col("close").shift(14)).alias("momentum_14"),
    )

    # ---- Price acceleration ----
    df = df.with_columns(
        (pl.col("log_return_24h") - pl.col("log_return_24h").shift(24)).alias("price_accel"),
    )

    # ---- Distance from 30d high/low ----
    # Causal: shift(1) ensures we use close_{t-1}...close_{t-720}, not close_t
    df = df.with_columns(
        pl.col("close").shift(1).rolling_max(window_size=720, min_samples=1).alias("_roll_max_720"),
        pl.col("close").shift(1).rolling_min(window_size=720, min_samples=1).alias("_roll_min_720"),
    )
    df = df.with_columns(
        pl.when(pl.col("_roll_max_720") > 0)
        .then(pl.col("close") / pl.col("_roll_max_720") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("distance_from_max_30d"),
        pl.when(pl.col("_roll_min_720") > 0)
        .then(pl.col("close") / pl.col("_roll_min_720") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("distance_from_min_30d"),
        # A new 30d high if current close >= causal rolling max
        (pl.col("close") >= pl.col("_roll_max_720")).fill_null(True).alias("_is_new_high"),
    )
    df = df.drop(["_roll_max_720", "_roll_min_720"])

    # ---- Time since new 30d high (O(n) pass) ----
    is_new_high = df["_is_new_high"].to_numpy()
    n = len(is_new_high)
    time_since: np.ndarray = np.full(n, np.nan)
    last_high: int = 0  # first bar is treated as a new high
    for i in range(n):
        if is_new_high[i]:
            last_high = i
        time_since[i] = float(i - last_high)

    df = df.with_columns(
        pl.Series("time_since_new_high_30d", time_since, dtype=pl.Float64)
    )
    df = df.drop("_is_new_high")

    return df
