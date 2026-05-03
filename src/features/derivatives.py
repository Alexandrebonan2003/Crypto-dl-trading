"""Derivatives features for D1 ML/DL — strictly causal.

All features at bar t use only data available at the close of bar t.
Funding, OI, and LSR are aligned via backward asof-join (causal).
"""
from __future__ import annotations

import polars as pl

_FUNDING_ZSCORE_WINDOWS = [7, 30]
_OI_PCTCHANGE_WINDOWS = [1, 7]
_LSR_ZSCORE_WINDOW = 14


def compute_derivatives_features(
    df_ohlcv_d1: pl.DataFrame,
    df_funding: pl.DataFrame | None = None,
    df_oi: pl.DataFrame | None = None,
    df_lsr: pl.DataFrame | None = None,
    date_col: str = "date",
) -> pl.DataFrame:
    """Compute derivative-based features for D1 classification.

    Joins funding rate, open interest, and long/short ratio onto the D1 OHLCV grid
    via backward asof (causal), then computes rolling statistics.

    All rolling operations use ``shift(1)`` before the window so that bar-t features
    use only data from bars 0..t-1 (strictly causal).

    Args:
        df_ohlcv_d1: D1 OHLCV DataFrame with ``date`` (pl.Date) column.
        df_funding: Optional funding rate DataFrame with ``ts`` (UTC Datetime) and
            ``funding_rate`` (Float64). If None, funding features are null.
        df_oi: Optional OI DataFrame with ``ts``, ``open_interest``,
            ``open_interest_value``. If None, OI features are null.
        df_lsr: Optional LSR DataFrame with ``ts``, ``long_short_ratio``,
            ``long_account``, ``short_account``. If None, LSR features are null.
        date_col: Name of the date column in ``df_ohlcv_d1``.

    Returns:
        ``df_ohlcv_d1`` augmented with derivative feature columns.
    """
    df = df_ohlcv_d1.clone()

    # --- Align all raw sources to D1 grid ----------------------------------
    df = _join_funding(df, df_funding, date_col)
    df = _join_oi(df, df_oi, date_col)
    df = _join_lsr(df, df_lsr, date_col)

    # --- Funding features ---------------------------------------------------
    if "funding_rate" in df.columns:
        # Cumulative over past N days (shift(1) ensures bar-t uses t-1..t-N data)
        for w in _FUNDING_ZSCORE_WINDOWS:
            past = pl.col("funding_rate").shift(1)
            df = df.with_columns(
                past.rolling_sum(window_size=w).alias(f"funding_cumulative_{w}d"),
                _rolling_zscore(past, w * 3).alias(f"funding_zscore_{w}d"),
            )
        # Funding regime: 1 if zscore_30d > 1, -1 if < -1, 0 else
        if "funding_zscore_30d" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("funding_zscore_30d") > 1.0)
                .then(pl.lit(1).cast(pl.Int8))
                .when(pl.col("funding_zscore_30d") < -1.0)
                .then(pl.lit(-1).cast(pl.Int8))
                .otherwise(pl.lit(0).cast(pl.Int8))
                .alias("funding_regime")
            )

    # --- OI features --------------------------------------------------------
    if "open_interest" in df.columns:
        oi_shifted = pl.col("open_interest").shift(1)
        for w in _OI_PCTCHANGE_WINDOWS:
            df = df.with_columns(
                (oi_shifted / oi_shifted.shift(w) - 1.0).alias(f"oi_pctchange_{w}d"),
            )
        df = df.with_columns(
            _rolling_zscore(oi_shifted, 30).alias("oi_zscore_30d"),
        )

    # --- LSR features -------------------------------------------------------
    if "long_short_ratio" in df.columns:
        lsr_shifted = pl.col("long_short_ratio").shift(1)
        df = df.with_columns(
            lsr_shifted.alias("long_short_ratio_prev"),
            _rolling_zscore(lsr_shifted, _LSR_ZSCORE_WINDOW).alias("lsr_zscore_14d"),
        )
        # Crowding flag: +1 if ratio > 2.5 (overleveraged longs), -1 if < 0.6
        df = df.with_columns(
            pl.when(pl.col("long_short_ratio_prev") > 2.5)
            .then(pl.lit(1).cast(pl.Int8))
            .when(pl.col("long_short_ratio_prev") < 0.6)
            .then(pl.lit(-1).cast(pl.Int8))
            .otherwise(pl.lit(0).cast(pl.Int8))
            .alias("crowding_flag")
        )

    # --- Basis: perp premium over spot -------------------------------------
    # If df has both spot_close and perp_close columns, compute basis
    if "perp_close" in df.columns and "close" in df.columns:
        df = df.with_columns(
            (pl.col("perp_close").shift(1) / pl.col("close").shift(1) - 1.0)
            .alias("basis_spot_perp")
        )

    return df


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _rolling_zscore(expr: pl.Expr, window: int) -> pl.Expr:
    """Compute rolling z-score on ``expr`` with causal window.

    Uses ``min_periods=window // 2`` so we get values with partial history,
    but mark-to-null if window // 2 is not met.
    """
    min_p = max(2, window // 2)
    mean = expr.rolling_mean(window_size=window, min_samples=min_p)
    std = expr.rolling_std(window_size=window, min_samples=min_p)
    return (expr - mean) / (std + 1e-10)


def _align_ts_to_d1(
    df_d1: pl.DataFrame,
    df_source: pl.DataFrame,
    value_cols: list[str],
    date_col: str = "date",
) -> pl.DataFrame:
    """Backward asof-join a timestamped source onto the D1 date grid (causal)."""
    df_d1_ts = df_d1.with_columns(
        pl.col(date_col).cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("_ts_midnight")
    ).sort("_ts_midnight")

    df_source_sorted = df_source.sort("ts").select(["ts"] + value_cols)

    aligned = df_d1_ts.join_asof(
        df_source_sorted,
        left_on="_ts_midnight",
        right_on="ts",
        strategy="backward",
    ).drop("_ts_midnight")

    # Drop the right-side 'ts' key if it leaked into the result (happens when
    # the left DataFrame already contains a 'ts' column from D1 injection).
    if "ts_right" in aligned.columns:
        aligned = aligned.drop("ts_right")

    return aligned


def _join_funding(
    df: pl.DataFrame, df_funding: pl.DataFrame | None, date_col: str
) -> pl.DataFrame:
    if df_funding is None or df_funding.is_empty():
        return df.with_columns(pl.lit(None).cast(pl.Float64).alias("funding_rate"))
    return _align_ts_to_d1(df, df_funding, ["funding_rate"], date_col)


def _join_oi(
    df: pl.DataFrame, df_oi: pl.DataFrame | None, date_col: str
) -> pl.DataFrame:
    if df_oi is None or df_oi.is_empty():
        return df.with_columns(
            pl.lit(None).cast(pl.Float64).alias("open_interest"),
            pl.lit(None).cast(pl.Float64).alias("open_interest_value"),
        )
    return _align_ts_to_d1(df, df_oi, ["open_interest", "open_interest_value"], date_col)


def _join_lsr(
    df: pl.DataFrame, df_lsr: pl.DataFrame | None, date_col: str
) -> pl.DataFrame:
    if df_lsr is None or df_lsr.is_empty():
        return df.with_columns(
            pl.lit(None).cast(pl.Float64).alias("long_short_ratio"),
            pl.lit(None).cast(pl.Float64).alias("long_account"),
            pl.lit(None).cast(pl.Float64).alias("short_account"),
        )
    cols = ["long_short_ratio", "long_account", "short_account"]
    return _align_ts_to_d1(df, df_lsr, cols, date_col)
