"""Market regime features for D1 ML/DL — strictly causal.

All features at bar t use only data available at close of bar t.
shift(1) is applied before any forward-looking computation.
"""
from __future__ import annotations

import numpy as np
import polars as pl

_ADX_PERIOD: int = 14
_MA_PERIOD: int = 200
_VOL_REGIME_WINDOW: int = 180
_HURST_WINDOW: int = 30


def compute_regime_features(df_ohlcv_d1: pl.DataFrame) -> pl.DataFrame:
    """Compute market regime features from D1 OHLCV data.

    Returns the input DataFrame augmented with:

    - ``adx_14``: Average Directional Index (14-period, causal)
    - ``trend_strength``: ADX normalized to [0, 1] (adx / 100)
    - ``bull_bear_ma_regime``: 1 if close > MA_200d, -1 else (uses prev close)
    - ``volatility_regime``: 1/2/3 (low/medium/high) via rolling quantiles 180d
    - ``hurst_exponent_30d``: simplified Hurst exponent via R/S method
    - ``regime_label``: str label from deterministic rules
        ``trend_up``, ``trend_down``, ``high_vol_shock``, ``range``

    Args:
        df_ohlcv_d1: D1 OHLCV DataFrame with ``open``, ``high``, ``low``, ``close`` columns.

    Returns:
        DataFrame with regime feature columns added.
    """
    df = df_ohlcv_d1.clone()

    df = _add_adx(df)
    df = _add_ma_regime(df)
    df = _add_vol_regime(df)
    df = _add_hurst(df)
    df = _add_regime_label(df)

    return df


# ---------------------------------------------------------------------------
# Private implementations
# ---------------------------------------------------------------------------


def _add_adx(df: pl.DataFrame) -> pl.DataFrame:
    """Compute ADX-14 via Python loop (causal, O(n) per bar)."""
    high = df["high"].to_numpy().astype(float)
    low = df["low"].to_numpy().astype(float)
    close = df["close"].to_numpy().astype(float)
    n = len(df)
    period = _ADX_PERIOD

    adx_vals = np.full(n, np.nan)
    if n < period + 1:
        return df.with_columns(
            pl.Series(adx_vals, dtype=pl.Float64).alias("adx_14"),
            pl.Series(adx_vals, dtype=pl.Float64).alias("trend_strength"),
        )

    tr = np.maximum(
        np.maximum(high[1:] - low[1:], np.abs(high[1:] - close[:-1])),
        np.abs(low[1:] - close[:-1]),
    )
    dm_plus = np.where((high[1:] - high[:-1]) > (low[:-1] - low[1:]),
                       np.maximum(high[1:] - high[:-1], 0.0), 0.0)
    dm_minus = np.where((low[:-1] - low[1:]) > (high[1:] - high[:-1]),
                        np.maximum(low[:-1] - low[1:], 0.0), 0.0)

    # Smoothed with Wilder's method
    atr_s = np.zeros(n - 1)
    dmp_s = np.zeros(n - 1)
    dmm_s = np.zeros(n - 1)

    atr_s[period - 1] = tr[:period].sum()
    dmp_s[period - 1] = dm_plus[:period].sum()
    dmm_s[period - 1] = dm_minus[:period].sum()

    for i in range(period, n - 1):
        atr_s[i] = atr_s[i - 1] - atr_s[i - 1] / period + tr[i]
        dmp_s[i] = dmp_s[i - 1] - dmp_s[i - 1] / period + dm_plus[i]
        dmm_s[i] = dmm_s[i - 1] - dmm_s[i - 1] / period + dm_minus[i]

    with np.errstate(divide="ignore", invalid="ignore"):
        di_plus = 100.0 * dmp_s / np.where(atr_s > 0, atr_s, np.nan)
        di_minus = 100.0 * dmm_s / np.where(atr_s > 0, atr_s, np.nan)
        di_sum = di_plus + di_minus
        dx = 100.0 * np.abs(di_plus - di_minus) / np.where(di_sum > 0, di_sum, np.nan)

    adx_raw = np.full(n - 1, np.nan)
    start = 2 * period - 2
    if start < n - 1:
        adx_raw[start] = np.nanmean(dx[period - 1:start + 1])
        for i in range(start + 1, n - 1):
            if not np.isnan(adx_raw[i - 1]) and not np.isnan(dx[i]):
                adx_raw[i] = (adx_raw[i - 1] * (period - 1) + dx[i]) / period

    # Shift by 1 to align with D1 grid (adx[i] computed from bar[i], bar[i-1])
    adx_vals[1:] = adx_raw

    return df.with_columns(
        pl.Series(adx_vals, dtype=pl.Float64).alias("adx_14"),
        (pl.Series(adx_vals, dtype=pl.Float64) / 100.0).alias("trend_strength"),
    )


def _add_ma_regime(df: pl.DataFrame) -> pl.DataFrame:
    """Bull/bear regime: 1 if close > MA_200d, -1 else (causal: uses prev bar)."""
    close_prev = pl.col("close").shift(1)
    ma200 = close_prev.rolling_mean(window_size=_MA_PERIOD, min_samples=_MA_PERIOD // 2)
    regime = (
        pl.when(close_prev > ma200)
        .then(pl.lit(1).cast(pl.Int8))
        .otherwise(pl.lit(-1).cast(pl.Int8))
        .alias("bull_bear_ma_regime")
    )
    return df.with_columns(regime)


def _add_vol_regime(df: pl.DataFrame) -> pl.DataFrame:
    """Volatility regime: 1/2/3 (low/medium/high) from rolling quantile bands."""
    realized_vol = (
        pl.col("close").log(base=2.718281828).diff().shift(1)
        .rolling_std(window_size=20, min_samples=5)
    )
    q20 = realized_vol.rolling_quantile(
        quantile=0.20, window_size=_VOL_REGIME_WINDOW, min_samples=_VOL_REGIME_WINDOW // 4
    )
    q80 = realized_vol.rolling_quantile(
        quantile=0.80, window_size=_VOL_REGIME_WINDOW, min_samples=_VOL_REGIME_WINDOW // 4
    )
    vol_regime = (
        pl.when(realized_vol >= q80)
        .then(pl.lit(3).cast(pl.Int8))
        .when(realized_vol <= q20)
        .then(pl.lit(1).cast(pl.Int8))
        .otherwise(pl.lit(2).cast(pl.Int8))
        .alias("volatility_regime")
    )
    return df.with_columns(vol_regime)


def _add_hurst(df: pl.DataFrame) -> pl.DataFrame:
    """Simplified Hurst exponent via R/S method over rolling 30-bar window."""
    close = df["close"].to_numpy().astype(float)
    n = len(close)
    window = _HURST_WINDOW
    hurst_vals = np.full(n, np.nan)

    for i in range(window, n):
        w = close[i - window:i]
        ret = np.diff(np.log(np.where(w > 0, w, np.nan)))
        if np.any(np.isnan(ret)) or len(ret) < 4:
            continue
        mean_r = np.nanmean(ret)
        dev = np.nancumsum(ret - mean_r)
        r = dev.max() - dev.min()
        s = np.nanstd(ret, ddof=1)
        if s > 1e-12 and r > 0:
            hurst_vals[i] = np.log(r / s) / np.log(window)

    return df.with_columns(pl.Series(hurst_vals, dtype=pl.Float64).alias("hurst_exponent_30d"))


def _add_regime_label(df: pl.DataFrame) -> pl.DataFrame:
    """Deterministic regime label from ADX + MA + vol.

    Rules (applied in order):
    - ``high_vol_shock``: volatility_regime == 3 AND |ret_5d| > 2 * atr_pct_20d
    - ``trend_up``:       adx_14 > 25 AND bull_bear_ma_regime == 1
    - ``trend_down``:     adx_14 > 25 AND bull_bear_ma_regime == -1
    - ``range``:          else
    """
    ret5 = pl.col("close").shift(1).log(base=2.718281828).diff(5).abs()
    atr_pct = (
        (pl.col("high").shift(1) - pl.col("low").shift(1)) / pl.col("close").shift(1)
    ).rolling_mean(window_size=20, min_samples=5)

    label = (
        pl.when(
            (pl.col("volatility_regime") == 3) & (ret5 > 2.0 * atr_pct)
        )
        .then(pl.lit("high_vol_shock"))
        .when((pl.col("adx_14") > 25) & (pl.col("bull_bear_ma_regime") == 1))
        .then(pl.lit("trend_up"))
        .when((pl.col("adx_14") > 25) & (pl.col("bull_bear_ma_regime") == -1))
        .then(pl.lit("trend_down"))
        .otherwise(pl.lit("range"))
        .alias("regime_label")
    )
    return df.with_columns(label)
