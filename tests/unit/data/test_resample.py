"""Tests for H1 → D1 causal resampling."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest

from src.data.resample import resample_h1_to_d1
from tests.fixtures.ohlcv_toy import make_ohlcv


def _make_h1(n_days: int = 5) -> pl.DataFrame:
    """Produce exactly 24 bars per day for n_days."""
    return make_ohlcv(n_bars=n_days * 24, start=datetime(2022, 1, 1, tzinfo=UTC))


class TestResampleH1ToD1:
    def test_output_row_count(self) -> None:
        df = _make_h1(3)
        out = resample_h1_to_d1(df)
        assert out.height == 3

    def test_output_columns(self) -> None:
        out = resample_h1_to_d1(_make_h1(2))
        assert set(out.columns) == {"date", "open", "high", "low", "close", "volume", "bar_count"}

    def test_open_is_first_h1_open(self) -> None:
        df = _make_h1(2)
        out = resample_h1_to_d1(df)
        # First H1 open of day 1
        expected_open = df.filter(pl.col("ts").dt.date() == df["ts"].dt.date().min())["open"][0]
        assert out["open"][0] == pytest.approx(expected_open)

    def test_close_is_last_h1_close(self) -> None:
        df = _make_h1(2)
        out = resample_h1_to_d1(df)
        last_day = df["ts"].dt.date().max()
        expected_close = df.filter(pl.col("ts").dt.date() == last_day)["close"][-1]
        assert out["close"][-1] == pytest.approx(expected_close)

    def test_high_is_max(self) -> None:
        df = _make_h1(3)
        out = resample_h1_to_d1(df)
        first_day = out["date"][0]
        h1_day = df.filter(pl.col("ts").dt.date() == first_day)
        assert out["high"][0] == pytest.approx(h1_day["high"].max())

    def test_low_is_min(self) -> None:
        df = _make_h1(3)
        out = resample_h1_to_d1(df)
        first_day = out["date"][0]
        h1_day = df.filter(pl.col("ts").dt.date() == first_day)
        assert out["low"][0] == pytest.approx(h1_day["low"].min())

    def test_volume_sum(self) -> None:
        df = _make_h1(2)
        out = resample_h1_to_d1(df)
        first_day = out["date"][0]
        h1_day = df.filter(pl.col("ts").dt.date() == first_day)
        assert out["volume"][0] == pytest.approx(h1_day["volume"].sum())

    def test_bar_count_full_day(self) -> None:
        out = resample_h1_to_d1(_make_h1(2))
        assert all(bc == 24 for bc in out["bar_count"].to_list())

    def test_empty_input_returns_empty(self) -> None:
        empty = pl.DataFrame(
            {
                "ts": pl.Series([], dtype=pl.Datetime("us", "UTC")),
                "open": pl.Series([], dtype=pl.Float64),
                "high": pl.Series([], dtype=pl.Float64),
                "low": pl.Series([], dtype=pl.Float64),
                "close": pl.Series([], dtype=pl.Float64),
                "volume": pl.Series([], dtype=pl.Float64),
            }
        )
        out = resample_h1_to_d1(empty)
        assert out.height == 0

    def test_sorted_output(self) -> None:
        df = _make_h1(5)
        out = resample_h1_to_d1(df)
        dates = out["date"].to_list()
        assert dates == sorted(dates)

    def test_no_future_close_in_d1(self) -> None:
        """D1 close must equal last H1 close of the same UTC day (not next day open)."""
        df = _make_h1(2)
        out = resample_h1_to_d1(df)
        for row in out.to_dicts():
            day_bars = df.filter(pl.col("ts").dt.date() == row["date"])
            assert row["close"] == pytest.approx(day_bars["close"][-1])
