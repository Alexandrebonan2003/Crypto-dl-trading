"""Funding rate features for the V1.5 feature store extension."""
from __future__ import annotations

import polars as pl
from loguru import logger

from src.data.ingestion.funding import align_funding_to_h1

_ROLLING_ZSCORE_WINDOW = 720   # 30 days at H1
_ROLLING_CUMSUM_WINDOW = 168   # 7 days at H1


def compute_funding_features(
    df_ohlcv: pl.DataFrame,
    df_funding: pl.DataFrame,
) -> pl.DataFrame:
    """Compute causal funding rate features aligned to the OHLCV H1 grid.

    All features use only funding data published at or before time t
    (strictly causal via backward asof join).

    Args:
        df_ohlcv: OHLCV DataFrame with ts column at H1 frequency.
        df_funding: DataFrame with ts (UTC, ~8h intervals) and funding_rate.

    Returns:
        df_ohlcv augmented with columns:
        - ``funding_rate``: most recent funding rate
        - ``funding_age_hours``: hours since last published rate
        - ``funding_zscore_30d``: z-score over rolling 30-day window
        - ``funding_cumulative_7d``: cumulative funding over rolling 7-day window
        - ``funding_regime``: 1 if zscore > 1.0, -1 if zscore < -1.0, else 0
    """
    if df_funding.is_empty():
        logger.warning("Empty funding DataFrame — returning null funding columns.")
        return df_ohlcv.with_columns(
            [
                pl.lit(None).cast(pl.Float64).alias("funding_rate"),
                pl.lit(None).cast(pl.Float64).alias("funding_age_hours"),
                pl.lit(None).cast(pl.Float64).alias("funding_zscore_30d"),
                pl.lit(None).cast(pl.Float64).alias("funding_cumulative_7d"),
                pl.lit(None).cast(pl.Int8).alias("funding_regime"),
            ]
        )

    df = align_funding_to_h1(df_funding, df_ohlcv)

    df = df.with_columns(
        [
            (
                (
                    pl.col("funding_rate")
                    - pl.col("funding_rate").rolling_mean(window_size=_ROLLING_ZSCORE_WINDOW)
                )
                / (
                    pl.col("funding_rate").rolling_std(window_size=_ROLLING_ZSCORE_WINDOW)
                    + 1e-8
                )
            ).alias("funding_zscore_30d"),
            pl.col("funding_rate")
            .rolling_sum(window_size=_ROLLING_CUMSUM_WINDOW)
            .alias("funding_cumulative_7d"),
        ]
    ).with_columns(
        pl.when(pl.col("funding_zscore_30d") > 1.0)
        .then(pl.lit(1, dtype=pl.Int8))
        .when(pl.col("funding_zscore_30d") < -1.0)
        .then(pl.lit(-1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("funding_regime")
    )

    n_valid = df["funding_rate"].drop_nulls().len()
    logger.debug("compute_funding_features: {}/{} rows have funding data.", n_valid, len(df))
    return df
