"""Volatility features — strictly causal, no lookahead.

All features at time t use only data available at or before bar close t.
"""

from __future__ import annotations

import math

import polars as pl

_BARS_PER_YEAR: int = 8760  # hourly bars in a year


def compute_volatility_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """Compute volatility features from OHLCV data.

    Features:
        - atr_{14,24,168}: average true range
        - realized_vol_std_{24,168}h: rolling std of log_return_1h (annualized)
        - parkinson_vol_{24,168}h: Parkinson estimator (annualized)
        - garman_klass_vol_{24,168}h: Garman-Klass estimator (annualized)
        - vol_of_vol_30d: rolling std of realized_vol_std_24h over 720 bars
        - vol_regime_flag: 1 if vol > Q80 rolling 1260d, -1 if < Q20, 0 else
        - vol_term_structure: realized_vol_std_24h / realized_vol_std_168h

    Args:
        df_ohlcv: OHLCV DataFrame with ts, open, high, low, close, volume.
                  Must be sorted by ts ascending.

    Returns:
        DataFrame with all original columns plus volatility feature columns.
    """
    df = df_ohlcv.sort("ts")

    # ---- Log return (needed for realized vol) ----
    log_close = pl.col("close").log()
    df = df.with_columns(
        (log_close - log_close.shift(1)).alias("_lr1"),
    )

    # ---- ATR (average of true range over window) ----
    # True range = max(high-low, |high-prev_close|, |low-prev_close|)
    df = df.with_columns(
        pl.col("close").shift(1).alias("_prev_close"),
    )
    df = df.with_columns(
        (
            pl.concat_list(
                [
                    pl.col("high") - pl.col("low"),
                    (pl.col("high") - pl.col("_prev_close")).abs(),
                    (pl.col("low") - pl.col("_prev_close")).abs(),
                ]
            ).list.max()
        ).alias("_tr"),
    )
    for w in (14, 24, 168):
        df = df.with_columns(
            pl.col("_tr").rolling_mean(window_size=w, min_samples=1).alias(f"atr_{w}"),
        )
    df = df.drop(["_prev_close", "_tr"])

    # ---- Realized volatility (rolling std of log_return_1h, annualized) ----
    scale = math.sqrt(_BARS_PER_YEAR)
    for w in (24, 168):
        df = df.with_columns(
            (pl.col("_lr1").rolling_std(window_size=w, min_samples=2) * scale).alias(
                f"realized_vol_std_{w}h"
            ),
        )

    # ---- Parkinson volatility (annualized) ----
    # sigma_p = sqrt(1/(4*ln2) * mean(ln(H/L)^2)) * sqrt(bars_per_year)
    parkinson_const = 1.0 / (4.0 * math.log(2.0))
    df = df.with_columns(
        (pl.col("high") / pl.col("low")).log().pow(2).alias("_hl_sq"),
    )
    for w in (24, 168):
        df = df.with_columns(
            (
                (pl.col("_hl_sq").rolling_mean(window_size=w, min_samples=2) * parkinson_const)
                .sqrt()
                * scale
            ).alias(f"parkinson_vol_{w}h"),
        )
    df = df.drop("_hl_sq")

    # ---- Garman-Klass volatility (annualized) ----
    # sigma_gk = sqrt(0.5*ln(H/L)^2 - (2*ln2 - 1)*ln(C/O)^2) * sqrt(N)
    gk_k = 2.0 * math.log(2.0) - 1.0
    df = df.with_columns(
        (
            0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
            - gk_k * (pl.col("close") / pl.col("open")).log().pow(2)
        ).alias("_gk_term"),
    )
    for w in (24, 168):
        df = df.with_columns(
            (
                pl.col("_gk_term")
                .rolling_mean(window_size=w, min_samples=2)
                .clip(lower_bound=0.0)
                .sqrt()
                * scale
            ).alias(f"garman_klass_vol_{w}h"),
        )
    df = df.drop("_gk_term")

    # ---- Vol of vol (30d = 720 bars) ----
    df = df.with_columns(
        pl.col("realized_vol_std_24h")
        .rolling_std(window_size=720, min_samples=12)
        .alias("vol_of_vol_30d"),
    )

    # ---- Vol regime flag (rolling Q80 / Q20 over 90d = 1260 bars) ----
    df = df.with_columns(
        pl.col("realized_vol_std_24h")
        .rolling_quantile(quantile=0.80, window_size=1260, min_samples=24)
        .alias("_q80"),
        pl.col("realized_vol_std_24h")
        .rolling_quantile(quantile=0.20, window_size=1260, min_samples=24)
        .alias("_q20"),
    )
    df = df.with_columns(
        pl.when(pl.col("realized_vol_std_24h") > pl.col("_q80"))
        .then(pl.lit(1))
        .when(pl.col("realized_vol_std_24h") < pl.col("_q20"))
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
        .alias("vol_regime_flag"),
    )
    df = df.drop(["_q80", "_q20"])

    # ---- Vol term structure ----
    df = df.with_columns(
        pl.when(pl.col("realized_vol_std_168h") > 0)
        .then(pl.col("realized_vol_std_24h") / pl.col("realized_vol_std_168h"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("vol_term_structure"),
    )

    df = df.drop("_lr1")
    return df
