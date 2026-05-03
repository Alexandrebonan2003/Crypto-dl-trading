"""Cross-asset features for D1 ML/DL — strictly causal.

Computes pairwise ratios, rolling correlations, and betas between assets,
plus correlations with macro series (DXY, VIX, TNX).

All rolling operations use shift(1) so bar-t features only use data from
bars 0..t-1 (strictly causal).
"""
from __future__ import annotations

import polars as pl

_CORR_WINDOWS = [30, 90]
_RATIO_ZSCORE_WINDOW = 30
_CROSS_DISPERSION_WINDOWS = [7]
_PIVOT = "BTC/USDT"


def compute_cross_asset_features(
    df_assets: dict[str, pl.DataFrame],
    df_macro: dict[str, pl.DataFrame] | None = None,
    pivot: str = _PIVOT,
    date_col: str = "date",
) -> dict[str, pl.DataFrame]:
    """Compute cross-asset features for each asset.

    For each non-pivot asset X, adds:
    - ``{X_key}_btc_ratio``: close_X / close_pivot (shifted 1 for causality)
    - ``{X_key}_btc_ratio_zscore_30d``
    - ``{X_key}_btc_corr_30d``, ``{X_key}_btc_corr_90d`` (rolling Pearson on log returns)
    - ``{X_key}_btc_beta_30d`` (rolling beta)

    For the pivot (BTC), adds macro correlations:
    - ``btc_dxy_corr_30d``, ``btc_dxy_corr_90d``
    - ``btc_vix_corr_30d``
    - ``btc_tnx_corr_30d``

    For all assets, adds:
    - ``cross_dispersion_7d``: std of log-returns across available assets (rolling 7d)

    Args:
        df_assets: Dict mapping symbol → D1 OHLCV DataFrame (``date``, ``close`` required).
        df_macro: Optional dict mapping macro name (DXY/VIX/TNX) → DataFrame with
            ``ts`` (UTC Datetime) and ``close`` columns.
        pivot: Symbol to use as the cross-sectional pivot (default: BTC/USDT).
        date_col: Name of date column in asset DataFrames.

    Returns:
        Dict mapping symbol → original DataFrame augmented with cross-asset features.
    """
    if pivot not in df_assets:
        return df_assets

    pivot_key = _sym_key(pivot)
    df_pivot = df_assets[pivot].sort(date_col)
    pivot_log_ret = _log_return(df_pivot, "close")

    # Build cross-sectional log returns for dispersion
    log_rets: dict[str, pl.Series] = {pivot_key: pivot_log_ret}
    for sym, df in df_assets.items():
        if sym == pivot:
            continue
        log_rets[_sym_key(sym)] = _log_return(df.sort(date_col), "close")

    # Compute dispersion across all assets (rolling 7d std of individual rets)
    # Assemble panel of log returns
    n_bars = len(df_pivot)
    ret_cols = {k: v for k, v in log_rets.items() if len(v) == n_bars}

    results: dict[str, pl.DataFrame] = {}

    for sym, df_raw in df_assets.items():
        df = df_raw.sort(date_col).clone()
        sym_key = _sym_key(sym)
        sym_log_ret = log_rets.get(sym_key)

        # Cross-dispersion (same length only)
        if len(ret_cols) >= 2 and sym_log_ret is not None and len(sym_log_ret) == n_bars:
            disp = _cross_dispersion(list(ret_cols.values()), window=7)
            df = df.with_columns(disp.shift(1).alias("cross_dispersion_7d"))

        if sym == pivot:
            # Macro correlations for BTC
            if df_macro:
                btc_ret = _log_return(df, "close")
                for macro_name, df_m in df_macro.items():
                    macro_col = f"btc_{macro_name.lower()}_corr"
                    macro_ret = _align_macro_returns(df_m, df, date_col)
                    if macro_ret is not None:
                        for w in _CORR_WINDOWS:
                            df = df.with_columns(
                                _rolling_corr(btc_ret.shift(1), macro_ret.shift(1), w)
                                .alias(f"{macro_col}_{w}d")
                            )
            results[sym] = df
            continue

        # Pairwise vs pivot
        if sym_log_ret is not None and len(sym_log_ret) == n_bars:
            close_shifted = pl.col("close").shift(1)
            pivot_close_shifted = df_pivot["close"].shift(1)

            ratio = close_shifted / pl.Series(pivot_close_shifted.to_list())
            df = df.with_columns(ratio.alias(f"{sym_key}_btc_ratio"))

            # Ratio z-score
            df = df.with_columns(
                _rolling_zscore_expr(f"{sym_key}_btc_ratio", _RATIO_ZSCORE_WINDOW)
                .alias(f"{sym_key}_btc_ratio_zscore_30d")
            )

            # Rolling correlation and beta
            x = sym_log_ret.shift(1)
            y = pivot_log_ret.shift(1)
            for w in _CORR_WINDOWS:
                df = df.with_columns(
                    _rolling_corr(x, y, w).alias(f"{sym_key}_btc_corr_{w}d")
                )
            df = df.with_columns(
                _rolling_beta(x, y, _CORR_WINDOWS[0]).alias(f"{sym_key}_btc_beta_30d")
            )

        results[sym] = df

    return results


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _sym_key(symbol: str) -> str:
    """Convert 'BTC/USDT' → 'btc'."""
    return symbol.split("/")[0].lower()


def _log_return(df: pl.DataFrame, col: str) -> pl.Series:
    """Compute log(close_t / close_{t-1}) as a Series."""
    close = df[col].cast(pl.Float64)
    return (close / close.shift(1)).log(base=2.718281828)


def _cross_dispersion(series_list: list[pl.Series], window: int) -> pl.Series:
    """Rolling std of per-asset returns, treating each bar independently.

    Returns a Series of length = max series length.
    """
    # Compute pointwise std across assets
    stacked = pl.DataFrame({f"r{i}": s for i, s in enumerate(series_list)})
    stacked = stacked.with_columns(
        pl.concat_list(pl.all()).list.std().alias("_xd")
    )
    raw = stacked["_xd"].cast(pl.Float64)
    return raw.rolling_mean(window_size=window, min_samples=2)


def _rolling_corr(x: pl.Series, y: pl.Series, window: int) -> pl.Series:
    """Rolling Pearson correlation using Polars."""
    min_p = max(2, window // 2)
    df_tmp = pl.DataFrame({"x": x, "y": y})
    result = df_tmp.select(
        pl.rolling_corr(pl.col("x"), pl.col("y"), window_size=window, min_samples=min_p)
        .alias("corr")
    )
    return result["corr"].cast(pl.Float64)


def _rolling_beta(x: pl.Series, y: pl.Series, window: int) -> pl.Series:
    """Rolling beta = cov(x, y) / var(y) using a rolling window."""
    min_p = max(2, window // 2)
    df_tmp = pl.DataFrame({"x": x, "y": y})

    beta_vals: list[float | None] = [None] * len(x)
    for i in range(window, len(x) + 1):
        x_w = df_tmp["x"][max(0, i - window):i].to_numpy()
        y_w = df_tmp["y"][max(0, i - window):i].to_numpy()
        valid = ~(
            __import__("numpy").isnan(x_w) | __import__("numpy").isnan(y_w)
        )
        x_v, y_v = x_w[valid], y_w[valid]
        if len(x_v) < min_p:
            beta_vals[i - 1] = None
        else:
            var_y = float(y_v.var())
            if var_y < 1e-12:
                beta_vals[i - 1] = None
            else:
                beta_vals[i - 1] = float((x_v * y_v).mean() - x_v.mean() * y_v.mean()) / var_y

    return pl.Series(beta_vals, dtype=pl.Float64)


def _rolling_zscore_expr(col: str, window: int) -> pl.Expr:
    """Rolling z-score expression for an already-present column."""
    min_p = max(2, window // 2)
    c = pl.col(col)
    mean = c.rolling_mean(window_size=window, min_samples=min_p)
    std = c.rolling_std(window_size=window, min_samples=min_p)
    return (c - mean) / (std + 1e-10)


def _align_macro_returns(
    df_macro: pl.DataFrame, df_d1: pl.DataFrame, date_col: str
) -> pl.Series | None:
    """Align macro close prices to D1 dates and compute log returns."""
    if df_macro.is_empty() or "ts" not in df_macro.columns or "close" not in df_macro.columns:
        return None

    df_d1_ts = df_d1.with_columns(
        pl.col(date_col).cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("_ts")
    ).sort("_ts")

    aligned = df_d1_ts.join_asof(
        df_macro.sort("ts").rename({"close": "_macro_close"}),
        left_on="_ts",
        right_on="ts",
        strategy="backward",
    )

    m = aligned["_macro_close"].cast(pl.Float64)
    return (m / m.shift(1)).log(base=2.718281828)
