"""Realised volatility estimates used as label targets."""

from __future__ import annotations

from typing import Literal

import polars as pl
from loguru import logger


def realized_volatility(
    df: pl.DataFrame,
    window_bars: int,
    method: Literal["std", "parkinson", "garman_klass"] = "std",
    close_col: str = "close",
    high_col: str = "high",
    low_col: str = "low",
    open_col: str = "open",
) -> pl.DataFrame:
    """Compute realised volatility over a rolling window.

    All estimators are strictly causal: each value at ``t`` uses only bars
    ``[t-window+1, t]``.

    Args:
        df: OHLCV DataFrame, sorted by ``ts``.
        window_bars: Rolling window length in bars.
        method: Volatility estimator — ``"std"`` (close-to-close), ``"parkinson"``,
            or ``"garman_klass"``.
        close_col: Name of the close column.
        high_col: Name of the high column.
        low_col: Name of the low column.
        open_col: Name of the open column (only for garman_klass).

    Returns:
        DataFrame with a new column ``realized_vol_{method}_{window}b``.
    """
    w = window_bars
    col_name = f"realized_vol_{method}_{w}b"
    logger.debug("Computing realized volatility: method={}, window={}", method, w)

    if method == "std":
        log_ret = (pl.col(close_col) / pl.col(close_col).shift(1)).log()
        vol = log_ret.rolling_std(window_size=w, min_samples=2)
        return df.with_columns(vol.alias(col_name))

    if method == "parkinson":
        log_hl = (pl.col(high_col) / pl.col(low_col)).log()
        factor = 1.0 / (4.0 * pl.lit(2.0).log())
        sq = (log_hl**2 * factor).rolling_mean(window_size=w, min_samples=2)
        vol = sq**0.5
        return df.with_columns(vol.alias(col_name))

    if method == "garman_klass":
        log_hl = (pl.col(high_col) / pl.col(low_col)).log()
        log_co = (pl.col(close_col) / pl.col(open_col)).log()
        term1 = 0.5 * log_hl**2
        term2 = (2.0 * pl.lit(2.0).log() - 1.0) * log_co**2
        gk = (term1 - term2).rolling_mean(window_size=w, min_samples=2)
        vol = gk**0.5
        return df.with_columns(vol.alias(col_name))

    raise ValueError(f"Unknown method: {method!r}. Choose 'std', 'parkinson', or 'garman_klass'.")
