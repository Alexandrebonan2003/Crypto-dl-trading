"""Volume features — strictly causal, no lookahead.

All features at time t use only data available at or before bar close t.
"""

from __future__ import annotations

import polars as pl


def compute_volume_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """Compute volume features from OHLCV data.

    Features:
        - volume_zscore_24h, volume_zscore_168h: rolling z-scores of volume
        - obv: On-Balance Volume (cumulative sum)
        - obv_slope_24h: (obv_t - obv_{t-24}) / 24
        - vwap_deviation_24h: close / causal_rolling_vwap_24h - 1
        - volume_clustering_ratio: volume_zscore_24h / volume_zscore_168h
        - up_volume_ratio_24h: rolling fraction of up-bar volume (always in [0, 1])

    Args:
        df_ohlcv: OHLCV DataFrame with ts, open, high, low, close, volume.
                  Must be sorted by ts ascending.

    Returns:
        DataFrame with all original columns plus volume feature columns.
    """
    df = df_ohlcv.sort("ts")

    # ---- Volume z-scores ----
    for w in (24, 168):
        df = df.with_columns(
            pl.col("volume").rolling_mean(window_size=w, min_samples=2).alias(f"_vol_mean_{w}"),
            pl.col("volume").rolling_std(window_size=w, min_samples=2).alias(f"_vol_std_{w}"),
        )
        df = df.with_columns(
            pl.when(pl.col(f"_vol_std_{w}") > 0)
            .then((pl.col("volume") - pl.col(f"_vol_mean_{w}")) / pl.col(f"_vol_std_{w}"))
            .otherwise(0.0)
            .alias(f"volume_zscore_{w}h"),
        )
        df = df.drop([f"_vol_mean_{w}", f"_vol_std_{w}"])

    # ---- On-Balance Volume (OBV) ----
    # sign = +1 if close > prev_close, -1 if close < prev_close, 0 if equal
    log_close = pl.col("close").log()
    lr1 = (log_close - log_close.shift(1)).fill_null(0.0)
    df = df.with_columns(
        lr1.alias("_lr1"),
    )
    df = df.with_columns(
        (
            pl.when(pl.col("_lr1") > 0)
            .then(pl.col("volume"))
            .when(pl.col("_lr1") < 0)
            .then(-pl.col("volume"))
            .otherwise(pl.lit(0.0))
        )
        .cum_sum()
        .alias("obv"),
    )
    df = df.drop("_lr1")

    # ---- OBV slope over 24 bars ----
    df = df.with_columns(
        ((pl.col("obv") - pl.col("obv").shift(24)) / 24.0).alias("obv_slope_24h"),
    )

    # ---- VWAP deviation 24h (causal: sum over past 24 bars including current) ----
    # vwap = sum(close * volume, window=24) / sum(volume, window=24)
    df = df.with_columns(
        pl.col("close").rolling_sum(window_size=24, min_samples=1).alias("_close_sum_24"),
        pl.col("volume").rolling_sum(window_size=24, min_samples=1).alias("_vol_sum_24"),
        (pl.col("close") * pl.col("volume"))
        .rolling_sum(window_size=24, min_samples=1)
        .alias("_cv_sum_24"),
    )
    df = df.with_columns(
        pl.when(pl.col("_vol_sum_24") > 0)
        .then(pl.col("_cv_sum_24") / pl.col("_vol_sum_24"))
        .otherwise(pl.col("close"))
        .alias("_vwap_24"),
    )
    df = df.with_columns(
        pl.when(pl.col("_vwap_24") > 0)
        .then(pl.col("close") / pl.col("_vwap_24") - 1.0)
        .otherwise(pl.lit(0.0))
        .alias("vwap_deviation_24h"),
    )
    df = df.drop(["_close_sum_24", "_vol_sum_24", "_cv_sum_24", "_vwap_24"])

    # ---- Volume clustering ratio: short-term vs long-term z-score ----
    df = df.with_columns(
        pl.when(pl.col("volume_zscore_168h") != 0.0)
        .then(pl.col("volume_zscore_24h") / pl.col("volume_zscore_168h"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("volume_clustering_ratio"),
    )

    # ---- Up-volume ratio over 24 bars ----
    # Fraction of total volume that came from bars where close > prev_close
    log_close2 = pl.col("close").log()
    lr1_b = (log_close2 - log_close2.shift(1)).fill_null(0.0)
    df = df.with_columns(
        lr1_b.alias("_lr1b"),
    )
    df = df.with_columns(
        pl.when(pl.col("_lr1b") > 0)
        .then(pl.col("volume"))
        .otherwise(pl.lit(0.0))
        .rolling_sum(window_size=24, min_samples=1)
        .alias("_up_vol_24"),
        pl.col("volume")
        .rolling_sum(window_size=24, min_samples=1)
        .alias("_total_vol_24"),
    )
    df = df.with_columns(
        pl.when(pl.col("_total_vol_24") > 0)
        .then(pl.col("_up_vol_24") / pl.col("_total_vol_24"))
        .otherwise(pl.lit(0.5))
        .alias("up_volume_ratio_24h"),
    )
    df = df.drop(["_lr1b", "_up_vol_24", "_total_vol_24"])

    return df
