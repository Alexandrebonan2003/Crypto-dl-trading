"""Basic OHLCV-derived features for the LightGBM baseline.

All features are strictly causal (no lookahead).
"""

import polars as pl


def compute_basic_features(df_ohlcv: pl.DataFrame) -> pl.DataFrame:
    """Compute basic OHLCV-derived features for ML baselines.

    All features at time t use only data strictly prior to t (causal).
    Features: log returns, volatility, ATR, RSI, volume z-score, time encodings.

    Args:
        df_ohlcv: OHLCV DataFrame with columns ts, open, high, low, close, volume.
                  Must be sorted by ts.

    Returns:
        DataFrame with all original columns plus feature columns.
    """
    df = df_ohlcv.sort("ts")

    # --- Log returns ---
    log_close = pl.col("close").log()
    df = df.with_columns(
        (log_close - log_close.shift(1)).alias("log_return_1h"),
        (log_close - log_close.shift(4)).alias("log_return_4h"),
        (log_close - log_close.shift(24)).alias("log_return_24h"),
    )

    # --- Volatility (rolling std of log returns) ---
    df = df.with_columns(
        pl.col("log_return_1h").rolling_std(window_size=24, min_samples=12).alias("volatility_24h"),
        pl.col("log_return_1h")
        .rolling_std(window_size=168, min_samples=84)
        .alias("volatility_168h"),
    )

    # --- ATR (14-bar average true range) ---
    prev_close = pl.col("close").shift(1)
    tr = (
        pl.max_horizontal(
            (pl.col("high") - pl.col("low")).abs(),
            (pl.col("high") - prev_close).abs(),
            (pl.col("low") - prev_close).abs(),
        )
    )
    df = df.with_columns(tr.alias("_tr"))
    df = df.with_columns(
        pl.col("_tr").rolling_mean(window_size=14, min_samples=7).alias("atr_14")
    )
    df = df.drop("_tr")

    # --- RSI (14-bar simple RSI) ---
    delta = pl.col("close") - pl.col("close").shift(1)
    gains = pl.when(delta > 0).then(delta).otherwise(0.0)
    losses = pl.when(delta < 0).then(-delta).otherwise(0.0)
    df = df.with_columns(
        gains.alias("_gain"),
        losses.alias("_loss"),
    )
    df = df.with_columns(
        pl.col("_gain").rolling_mean(window_size=14, min_samples=7).alias("_avg_gain"),
        pl.col("_loss").rolling_mean(window_size=14, min_samples=7).alias("_avg_loss"),
    )
    df = df.with_columns(
        pl.when(pl.col("_avg_loss") == 0)
        .then(100.0)
        .otherwise(100.0 - (100.0 / (1.0 + pl.col("_avg_gain") / pl.col("_avg_loss"))))
        .alias("rsi_14")
    )
    df = df.drop(["_gain", "_loss", "_avg_gain", "_avg_loss"])

    # --- Volume z-score ---
    df = df.with_columns(
        pl.col("volume").rolling_mean(window_size=24, min_samples=12).alias("_vol_mean_24h"),
        pl.col("volume").rolling_std(window_size=24, min_samples=12).alias("_vol_std_24h"),
        pl.col("volume").rolling_mean(window_size=168, min_samples=84).alias("_vol_mean_168h"),
        pl.col("volume").rolling_std(window_size=168, min_samples=84).alias("_vol_std_168h"),
    )
    df = df.with_columns(
        pl.when(pl.col("_vol_std_24h") > 0)
        .then((pl.col("volume") - pl.col("_vol_mean_24h")) / pl.col("_vol_std_24h"))
        .otherwise(0.0)
        .alias("volume_zscore_24h"),
        pl.when(pl.col("_vol_std_168h") > 0)
        .then((pl.col("volume") - pl.col("_vol_mean_168h")) / pl.col("_vol_std_168h"))
        .otherwise(0.0)
        .alias("volume_zscore_168h"),
    )
    df = df.drop(["_vol_mean_24h", "_vol_std_24h", "_vol_mean_168h", "_vol_std_168h"])

    # --- Time encodings ---
    df = df.with_columns(
        pl.col("ts").dt.hour().alias("hour_of_day"),
        pl.col("ts").dt.weekday().alias("day_of_week"),
    )

    return df
