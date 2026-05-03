"""Tests for macro data ingestion (DXY, TNX, VIX)."""
from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import patch

import pandas as pd
import polars as pl
import pytest

from src.data.ingestion.macro import (
    MacroFetcher,
    _build_daily_grid_and_ffill,
    _empty_macro_df,
    align_macro_to_d1,
)


def _make_yf_df(dates: list[str], values: list[float], ticker: str = "DX-Y.NYB") -> pd.DataFrame:
    """Build a minimal yfinance-style DataFrame."""
    idx = pd.DatetimeIndex(dates)
    return pd.DataFrame({"Close": values}, index=idx)


class TestMacroFetcher:
    def test_fetch_series_returns_correct_columns(self) -> None:
        mock_df = _make_yf_df(
            ["2022-01-03", "2022-01-04", "2022-01-05"], [96.0, 96.5, 97.0]
        )
        with patch("yfinance.download", return_value=mock_df):
            fetcher = MacroFetcher()
            result = fetcher.fetch_series(
                "DXY",
                since=datetime(2022, 1, 1, tzinfo=UTC),
                until=datetime(2022, 1, 10, tzinfo=UTC),
            )
        assert "ts" in result.columns
        assert "close" in result.columns
        assert "ffill_age_days" in result.columns

    def test_fetch_series_unknown_name_raises(self) -> None:
        fetcher = MacroFetcher()
        with pytest.raises(ValueError, match="Unknown macro name"):
            fetcher.fetch_series(
                "UNKNOWN",
                since=datetime(2022, 1, 1, tzinfo=UTC),
            )

    def test_fetch_series_empty_response_returns_empty(self) -> None:
        empty_df = pd.DataFrame(columns=["Close"])
        empty_df.index = pd.DatetimeIndex([])
        with patch("yfinance.download", return_value=empty_df):
            fetcher = MacroFetcher()
            result = fetcher.fetch_series(
                "VIX",
                since=datetime(2022, 1, 1, tzinfo=UTC),
            )
        assert result.is_empty() or "close" in result.columns

    def test_ts_dtype_is_utc_datetime(self) -> None:
        mock_df = _make_yf_df(["2022-01-03", "2022-01-04"], [96.0, 96.5])
        with patch("yfinance.download", return_value=mock_df):
            fetcher = MacroFetcher()
            result = fetcher.fetch_series(
                "DXY",
                since=datetime(2022, 1, 1, tzinfo=UTC),
                until=datetime(2022, 1, 10, tzinfo=UTC),
            )
        assert result["ts"].dtype == pl.Datetime("us", "UTC")


class TestBuildDailyGridAndFfill:
    def test_weekend_gaps_are_filled(self) -> None:
        """Mon-Fri data → weekend rows should be forward-filled."""
        df = pl.DataFrame(
            {
                "ts": pl.Series(
                    [
                        datetime(2022, 1, 3, tzinfo=UTC),  # Mon
                        datetime(2022, 1, 4, tzinfo=UTC),  # Tue
                        datetime(2022, 1, 5, tzinfo=UTC),  # Wed
                        datetime(2022, 1, 6, tzinfo=UTC),  # Thu
                        datetime(2022, 1, 7, tzinfo=UTC),  # Fri
                    ],
                    dtype=pl.Datetime("us", "UTC"),
                ),
                "close": pl.Series([96.0, 96.5, 97.0, 97.5, 98.0], dtype=pl.Float64),
            }
        )
        result = _build_daily_grid_and_ffill(
            df,
            since=datetime(2022, 1, 3, tzinfo=UTC),
            until=datetime(2022, 1, 10, tzinfo=UTC),  # includes Sat/Sun/Mon
            max_ffill_days=4,
        )
        # Sat Jan 8 and Sun Jan 9 should be filled with Fri's value (98.0)
        sat = result.filter(pl.col("ts") == datetime(2022, 1, 8, tzinfo=UTC))["close"]
        sun = result.filter(pl.col("ts") == datetime(2022, 1, 9, tzinfo=UTC))["close"]
        assert float(sat[0]) == pytest.approx(98.0)
        assert float(sun[0]) == pytest.approx(98.0)

    def test_age_beyond_max_ffill_is_null(self) -> None:
        """Values older than max_ffill_days should become null."""
        df = pl.DataFrame(
            {
                "ts": pl.Series(
                    [datetime(2022, 1, 3, tzinfo=UTC)],
                    dtype=pl.Datetime("us", "UTC"),
                ),
                "close": pl.Series([96.0], dtype=pl.Float64),
            }
        )
        result = _build_daily_grid_and_ffill(
            df,
            since=datetime(2022, 1, 3, tzinfo=UTC),
            until=datetime(2022, 1, 10, tzinfo=UTC),
            max_ffill_days=3,
        )
        # Day 7 and beyond (age > 3) should be null
        day7 = result.filter(pl.col("ts") == datetime(2022, 1, 7, tzinfo=UTC))["close"]
        assert day7[0] is None


class TestAlignMacroToD1:
    def _make_d1(self, n: int = 5) -> pl.DataFrame:
        from datetime import date, timedelta

        start = date(2022, 1, 3)
        return pl.DataFrame(
            {
                "date": pl.Series(
                    [start + timedelta(days=i) for i in range(n)], dtype=pl.Date
                ),
                "close": pl.Series([100.0 + i for i in range(n)], dtype=pl.Float64),
            }
        )

    def test_output_has_correct_columns(self) -> None:
        df_d1 = self._make_d1()
        df_macro = pl.DataFrame(
            {
                "ts": pl.Series(
                    [datetime(2022, 1, 3 + i, tzinfo=UTC) for i in range(5)],
                    dtype=pl.Datetime("us", "UTC"),
                ),
                "close": pl.Series([96.0 + i * 0.1 for i in range(5)], dtype=pl.Float64),
                "ffill_age_days": pl.Series([0.0] * 5, dtype=pl.Float64),
            }
        )
        out = align_macro_to_d1(df_macro, df_d1, "dxy")
        assert "dxy" in out.columns
        assert "dxy_age_days" in out.columns

    def test_empty_macro_returns_nulls(self) -> None:
        df_d1 = self._make_d1()
        out = align_macro_to_d1(_empty_macro_df(), df_d1, "dxy")
        assert out["dxy"].is_null().all()
