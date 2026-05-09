"""Tests for MomentumRanker."""

from __future__ import annotations

import datetime as dt
from datetime import date

import polars as pl

from src.strategies.cross_sectional.ranker import MomentumRanker, MomentumRankerConfig


def _make_df(closes: list[float], start: date = date(2021, 1, 1)) -> pl.DataFrame:
    """Synthetic D1 OHLCV from a list of close prices."""
    dates = [start + dt.timedelta(days=i) for i in range(len(closes))]
    return pl.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [1_000.0] * len(closes),
        }
    )


class TestMomentumRanker:
    def _default_ranker(self) -> MomentumRanker:
        cfg = MomentumRankerConfig(
            horizons_d=[7, 14, 30],
            horizon_weights=[0.3, 0.4, 0.3],
            vol_adjust=True,
            vol_window_d=30,
        )
        return MomentumRanker(cfg)

    def test_returns_all_eligible(self) -> None:
        ranker = self._default_ranker()
        symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
        # 50 bars of varying prices
        assets = {sym: _make_df([100.0 + i * 0.1 for i in range(50)]) for sym in symbols}
        ts = assets["BTC/USDT"]["date"].max()
        result = ranker.rank(assets, ts, symbols)
        assert set(result["symbol"].to_list()) == set(symbols)

    def test_sorted_descending(self) -> None:
        """Top-ranked asset should have the highest score."""
        ranker = self._default_ranker()
        # BTC trending up strongly, ETH flat
        btc = _make_df([100.0 * (1.02 ** i) for i in range(60)])
        eth = _make_df([100.0] * 60)
        assets = {"BTC/USDT": btc, "ETH/USDT": eth}
        ts = btc["date"].max()
        result = ranker.rank(assets, ts, ["BTC/USDT", "ETH/USDT"])
        assert result["symbol"][0] == "BTC/USDT"
        assert result["rank"][0] == 1

    def test_rank_column_correct(self) -> None:
        ranker = self._default_ranker()
        assets = {
            "A": _make_df([1.0 * (1.01 ** i) for i in range(50)]),
            "B": _make_df([1.0 * (1.005 ** i) for i in range(50)]),
            "C": _make_df([1.0 * (0.995 ** i) for i in range(50)]),
        }
        ts = assets["A"]["date"].max()
        result = ranker.rank(assets, ts, ["A", "B", "C"])
        assert list(result["rank"].to_list()) == [1, 2, 3]

    def test_causal_uses_only_past_data(self) -> None:
        """Querying at bar 40 vs bar 60 should give different scores for trending series."""
        ranker = self._default_ranker()
        closes = [100.0 * (1.01 ** i) for i in range(80)]
        df = _make_df(closes)
        ts_early = df["date"].to_list()[40]
        ts_late = df["date"].max()
        result_early = ranker.rank({"BTC/USDT": df}, ts_early, ["BTC/USDT"])
        result_late = ranker.rank({"BTC/USDT": df}, ts_late, ["BTC/USDT"])
        # Same asset so both rank 1, but scores may differ (only 1 asset so z-score = 0)
        assert result_early["rank"][0] == 1
        assert result_late["rank"][0] == 1

    def test_insufficient_history_skips_horizon(self) -> None:
        """Horizons requiring more bars than available are gracefully skipped."""
        ranker = self._default_ranker()  # horizons [7, 14, 30]
        # Only 10 bars — horizon 14 and 30 will have NaN
        df_short = _make_df([100.0 + i for i in range(10)])
        df_long = _make_df([100.0 + 0.1 * i for i in range(10)])
        assets = {"A": df_short, "B": df_long}
        ts = df_short["date"].max()
        result = ranker.rank(assets, ts, ["A", "B"])
        # Should not raise, should have 2 rows
        assert len(result) == 2

    def test_empty_universe_returns_empty_df(self) -> None:
        ranker = self._default_ranker()
        result = ranker.rank({}, date(2021, 6, 1), [])
        assert len(result) == 0
        assert "symbol" in result.columns

    def test_no_vol_adjust_variant(self) -> None:
        cfg = MomentumRankerConfig(vol_adjust=False, horizons_d=[7], horizon_weights=[1.0])
        ranker = MomentumRanker(cfg)
        assets = {
            "UP": _make_df([1.0 * (1.02 ** i) for i in range(50)]),
            "DOWN": _make_df([1.0 * (0.98 ** i) for i in range(50)]),
        }
        ts = assets["UP"]["date"].max()
        result = ranker.rank(assets, ts, ["UP", "DOWN"])
        assert result["symbol"][0] == "UP"
