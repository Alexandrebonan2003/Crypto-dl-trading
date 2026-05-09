"""Tests for LiquidityFilter."""

from __future__ import annotations

from datetime import date

import polars as pl

from src.strategies.cross_sectional.universe import LiquidityFilter


def _make_df(n_bars: int, close: float = 50_000.0, volume: float = 2_000.0) -> pl.DataFrame:
    """Synthetic D1 OHLCV starting 2021-01-01."""
    import datetime as dt

    dates = [date(2021, 1, 1) + dt.timedelta(days=i) for i in range(n_bars)]
    return pl.DataFrame(
        {
            "date": dates,
            "open": [close] * n_bars,
            "high": [close * 1.01] * n_bars,
            "low": [close * 0.99] * n_bars,
            "close": [close] * n_bars,
            "volume": [volume] * n_bars,
        }
    )


class TestLiquidityFilter:
    def test_includes_sufficient_history_and_volume(self) -> None:
        flt = LiquidityFilter(min_volume_usd_30d=50_000_000.0, min_history_days=90)
        df = _make_df(n_bars=200, close=50_000.0, volume=2_000.0)
        # avg daily vol = 50000 * 2000 = 100M > 50M
        assets = {"BTC/USDT": df}
        ts = df["date"].max()
        result = flt.filter(assets, ts)
        assert "BTC/USDT" in result

    def test_excludes_insufficient_history(self) -> None:
        flt = LiquidityFilter(min_history_days=90)
        df = _make_df(n_bars=50)
        ts = df["date"].max()
        result = flt.filter({"BTC/USDT": df}, ts)
        assert result == []

    def test_excludes_insufficient_volume(self) -> None:
        flt = LiquidityFilter(min_volume_usd_30d=1_000_000_000.0)
        df = _make_df(n_bars=150, close=1.0, volume=100.0)
        ts = df["date"].max()
        result = flt.filter({"TINY/USDT": df}, ts)
        assert result == []

    def test_causal_uses_only_data_before_ts(self) -> None:
        """A symbol has 100 bars, but we query at bar 50 → only 51 bars used."""
        flt = LiquidityFilter(min_history_days=90)
        df = _make_df(n_bars=200)
        ts = df["date"].to_list()[50]  # only 51 bars available at ts
        result = flt.filter({"BTC/USDT": df}, ts)
        assert result == []  # fewer than 90 bars before ts

    def test_returns_sorted_symbols(self) -> None:
        flt = LiquidityFilter(min_volume_usd_30d=1.0, min_history_days=5)
        df = _make_df(n_bars=20, close=100.0, volume=1_000_000.0)
        ts = df["date"].max()
        assets = {"ETH/USDT": df, "BTC/USDT": df}
        result = flt.filter(assets, ts)
        assert result == sorted(result)

    def test_multi_asset_partial_exclusion(self) -> None:
        flt = LiquidityFilter(min_history_days=90, min_volume_usd_30d=50_000_000.0)
        df_big = _make_df(200, close=50_000.0, volume=2_000.0)   # 100M/day OK
        df_tiny = _make_df(200, close=1.0, volume=10.0)           # 10/day excluded
        ts = df_big["date"].max()
        result = flt.filter({"BTC/USDT": df_big, "TINY/USDT": df_tiny}, ts)
        assert "BTC/USDT" in result
        assert "TINY/USDT" not in result
