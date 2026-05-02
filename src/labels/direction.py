"""Direction labels: forward log-return bucketed into -1 / 0 / +1."""

from __future__ import annotations

import polars as pl
from loguru import logger


def label_direction(
    df: pl.DataFrame,
    horizon_bars: int,
    threshold_up: float = 0.0,
    threshold_down: float | None = None,
    close_col: str = "close",
    ts_col: str = "ts",
) -> pl.DataFrame:
    """Compute forward log-return labels over a fixed horizon.

    For each bar at time ``t``:
    - ``fwd_logret_h{h}`` = log(close[t+h] / close[t])
    - ``label_dir_h{h}`` = +1 if return > threshold_up, -1 if return < threshold_down, else 0
    - ``label_is_valid_h{h}`` = True for bars where [t+h] is available (False for the last h bars)

    All columns use only data strictly before or at ``t`` to compute ``close[t]``;
    the *future* close at ``t+h`` is the target — the label itself is future by design.
    Leakage-free usage: train only on rows where ``label_is_valid=True``.

    Args:
        df: OHLCV DataFrame sorted by ``ts``.
        horizon_bars: Number of bars ahead for the forward return (e.g. 24 for 24h).
        threshold_up: Minimum log-return to be labelled +1.
        threshold_down: Maximum log-return to be labelled -1. Defaults to -threshold_up.
        close_col: Name of the close price column.
        ts_col: Name of the timestamp column.

    Returns:
        DataFrame with three new columns: ``fwd_logret_h{h}``, ``label_dir_h{h}``,
        ``label_is_valid_h{h}``.
    """
    if threshold_down is None:
        threshold_down = -threshold_up

    h = horizon_bars
    fwd_col = f"fwd_logret_h{h}"
    label_col = f"label_dir_h{h}"
    valid_col = f"label_is_valid_h{h}"

    logger.debug("Computing direction labels: horizon={} bars", h)

    close = pl.col(close_col)
    fwd_close = close.shift(-h)

    fwd_logret = (fwd_close / close).log()

    label = (
        pl.when(fwd_logret > threshold_up)
        .then(pl.lit(1, dtype=pl.Int8))
        .when(fwd_logret < threshold_down)
        .then(pl.lit(-1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
    )

    n = len(df)
    is_valid = pl.Series([True] * (n - h) + [False] * h, dtype=pl.Boolean)

    return df.with_columns([
        fwd_logret.alias(fwd_col),
        label.alias(label_col),
        pl.Series(name=valid_col, values=is_valid),
    ])
