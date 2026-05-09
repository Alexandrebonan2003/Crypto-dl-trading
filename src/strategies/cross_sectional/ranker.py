"""Momentum-based cross-sectional ranker."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl
from loguru import logger


@dataclass
class MomentumRankerConfig:
    """Configuration for the momentum ranker.

    Args:
        horizons_d: Look-back periods in D1 bars (e.g. [7, 14, 30]).
        horizon_weights: Weight for each horizon in the composite score.
            Must sum to 1 and have the same length as horizons_d.
        vol_adjust: Whether to vol-adjust returns before cross-sectional z-scoring.
        vol_window_d: Rolling window for realised-vol adjustment (annualised).
        min_dispersion: Minimum z-score spread (top − bottom score) required
            before emitting non-flat signals.
    """

    horizons_d: list[int] = field(default_factory=lambda: [7, 14, 30])
    horizon_weights: list[float] = field(default_factory=lambda: [0.3, 0.4, 0.3])
    vol_adjust: bool = True
    vol_window_d: int = 30
    min_dispersion: float = 0.3


class MomentumRanker:
    """Ranks assets by a composite cross-sectional momentum score.

    For each horizon h:
    1. Compute simple return r_i = close_t / close_{t-h} − 1 for each asset i.
    2. Optionally divide by annualised realised vol (vol-adjustment).
    3. Cross-sectionally z-score across eligible assets.
    4. Weight and sum over horizons to get a composite score.

    All calculations use only data with date <= ts (causal).

    Args:
        config: Ranker configuration.
    """

    def __init__(self, config: MomentumRankerConfig) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _returns_and_vol(
        self, df: pl.DataFrame, ts: date
    ) -> tuple[list[float], float]:
        """Compute multi-horizon returns and annualised vol for one asset.

        Args:
            df: D1 OHLCV DataFrame for the asset.
            ts: Reference date (inclusive).

        Returns:
            (returns, annualised_vol) — returns is a list of length
            len(horizons_d); each value may be NaN if insufficient history.
        """
        df_past = df.filter(pl.col("date") <= ts)
        closes = df_past["close"].to_numpy()

        returns: list[float] = []
        for h in self._config.horizons_d:
            if len(closes) <= h:
                returns.append(float("nan"))
            else:
                r = closes[-1] / closes[-(h + 1)] - 1.0
                returns.append(float(r))

        # Annualised vol over vol_window_d trailing bars
        vol_window = self._config.vol_window_d
        if self._config.vol_adjust and len(closes) >= vol_window + 1:
            pct = closes[-vol_window:] / closes[-vol_window - 1 : -1] - 1.0
            ann_vol = float(np.std(pct)) * math.sqrt(252.0)
            ann_vol = max(ann_vol, 1e-6)
        else:
            ann_vol = 1.0

        return returns, ann_vol

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rank(
        self,
        df_assets: dict[str, pl.DataFrame],
        ts: date,
        eligible_universe: list[str],
    ) -> pl.DataFrame:
        """Rank eligible assets by composite momentum score.

        Args:
            df_assets: Symbol → D1 OHLCV DataFrame.
            ts: Reference date (inclusive).
            eligible_universe: Symbols to rank.

        Returns:
            DataFrame with columns (symbol: str, score: f64, rank: i32)
            sorted by score descending.  Empty DataFrame if no eligible assets.
        """
        if not eligible_universe:
            return pl.DataFrame(
                {"symbol": [], "score": [], "rank": []},
                schema={"symbol": pl.Utf8, "score": pl.Float64, "rank": pl.Int32},
            )

        asset_returns: dict[str, list[float]] = {}
        asset_vols: dict[str, float] = {}
        for sym in eligible_universe:
            rets, vol = self._returns_and_vol(df_assets[sym], ts)
            asset_returns[sym] = rets
            asset_vols[sym] = vol

        n_horizons = len(self._config.horizons_d)
        weights = self._config.horizon_weights
        scores: dict[str, float] = {sym: 0.0 for sym in eligible_universe}

        for h_idx in range(n_horizons):
            h_returns = np.array(
                [asset_returns[sym][h_idx] for sym in eligible_universe],
                dtype=float,
            )

            # Skip horizon if any asset lacks data
            if np.any(np.isnan(h_returns)):
                logger.debug("Ranker: horizon {} has NaN returns at {} — skipping", h_idx, ts)
                continue

            # Optional vol-adjustment: divide raw return by annualised vol
            if self._config.vol_adjust:
                h_adj = np.array(
                    [h_returns[i] / asset_vols[sym] for i, sym in enumerate(eligible_universe)]
                )
            else:
                h_adj = h_returns

            # Cross-sectional z-score
            mu = float(np.mean(h_adj))
            sigma = float(np.std(h_adj))
            if sigma < 1e-8:
                zscores = np.zeros(len(eligible_universe))
            else:
                zscores = (h_adj - mu) / sigma

            for i, sym in enumerate(eligible_universe):
                scores[sym] += weights[h_idx] * float(zscores[i])

        rows = [{"symbol": sym, "score": scores[sym]} for sym in eligible_universe]
        df_out = pl.DataFrame(rows).sort("score", descending=True)
        df_out = df_out.with_columns(
            pl.Series("rank", list(range(1, len(df_out) + 1)), dtype=pl.Int32)
        )
        return df_out
