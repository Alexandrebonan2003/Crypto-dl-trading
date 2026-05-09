"""Tests for CrossSectionalMomentumStrategy."""

from __future__ import annotations

import datetime as dt
from datetime import date

import polars as pl

from src.strategies.cross_sectional.ranker import MomentumRanker, MomentumRankerConfig
from src.strategies.cross_sectional.strategy import (
    CrossSectionalConfig,
    CrossSectionalMomentumStrategy,
)
from src.strategies.cross_sectional.universe import LiquidityFilter


def _make_df(closes: list[float], start: date = date(2021, 1, 1)) -> pl.DataFrame:
    dates = [start + dt.timedelta(days=i) for i in range(len(closes))]
    return pl.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [2_000_000.0] * len(closes),  # high volume to pass filter
        }
    )


def _build_strategy(
    n_long: int = 1,
    n_short: int = 1,
    long_only: bool = False,
    min_dispersion: float = 0.0,
) -> CrossSectionalMomentumStrategy:
    cfg = CrossSectionalConfig(
        n_long=n_long,
        n_short=n_short,
        long_only=long_only,
        rebalance_weekday=0,  # Monday
        min_dispersion=min_dispersion,
    )
    ranker_cfg = MomentumRankerConfig(
        horizons_d=[7, 14, 30],
        horizon_weights=[0.3, 0.4, 0.3],
        vol_adjust=True,
    )
    ranker = MomentumRanker(ranker_cfg)
    flt = LiquidityFilter(min_volume_usd_30d=1.0, min_history_days=40)
    return CrossSectionalMomentumStrategy(cfg, ranker, flt)


class TestCrossSectionalMomentumStrategy:
    def _make_assets(self) -> tuple[dict[str, pl.DataFrame], date]:
        """Create two synthetic assets (200 bars) and return assets + a late Monday date.

        We need at least min_history_days=40 bars before the Monday to pass the
        LiquidityFilter, so we search from bar 50 onward.
        """
        btc = _make_df([100.0 * (1.01 ** i) for i in range(200)])
        eth = _make_df([100.0 * (0.99 ** i) for i in range(200)])
        dates = btc["date"].to_list()
        monday = None
        for d in dates[50:]:  # start after 50 bars to ensure min_history_days=40
            if d.weekday() == 0:
                monday = d
                break
        assert monday is not None
        return {"BTC/USDT": btc, "ETH/USDT": eth}, monday

    def test_generates_signals_on_monday(self) -> None:
        strat = _build_strategy()
        assets, monday = self._make_assets()
        signals = strat.generate_signals(assets, monday)
        assert len(signals) > 0

    def test_no_signals_on_non_monday(self) -> None:
        strat = _build_strategy()
        assets, monday = self._make_assets()
        tuesday = monday + dt.timedelta(days=1)
        signals = strat.generate_signals(assets, tuesday)
        assert signals == []

    def test_long_short_signals_assigned(self) -> None:
        """BTC going up → ranked first → 'long'; ETH going down → 'short'."""
        strat = _build_strategy(n_long=1, n_short=1)
        assets, monday = self._make_assets()
        signals = strat.generate_signals(assets, monday)
        sides = {s.symbol: s.side for s in signals if s.side != "flat"}
        assert "long" in sides.values()
        assert "short" in sides.values()

    def test_long_only_no_short_signals(self) -> None:
        strat = _build_strategy(n_long=1, n_short=0, long_only=True)
        assets, monday = self._make_assets()
        signals = strat.generate_signals(assets, monday)
        sides = [s.side for s in signals]
        assert "short" not in sides

    def test_low_dispersion_emits_flat(self) -> None:
        """When all assets have identical returns, dispersion = 0 → flat signals."""
        strat = _build_strategy(min_dispersion=999.0)
        flat_df = _make_df([100.0] * 200)
        assets = {"A": flat_df, "B": flat_df.clone()}
        for d in flat_df["date"].to_list():
            if d.weekday() == 0:
                monday = d
                break
        signals = strat.generate_signals(assets, monday)
        # Either empty or all flat
        non_flat = [s for s in signals if s.side != "flat"]
        assert len(non_flat) == 0

    def test_signal_symbols_are_in_eligible_universe(self) -> None:
        strat = _build_strategy()
        assets, monday = self._make_assets()
        signals = strat.generate_signals(assets, monday)
        for s in signals:
            assert s.symbol in assets

    def test_required_features_empty(self) -> None:
        strat = _build_strategy()
        assert strat.required_features() == []
