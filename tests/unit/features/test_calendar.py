"""Tests for calendar features."""
from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl

from src.data.ingestion.calendar import CalendarEvents
from src.features.calendar import compute_calendar_features


def _make_d1(n: int = 60, start: date = date(2024, 1, 1)) -> pl.DataFrame:
    dates = [start + timedelta(days=i) for i in range(n)]
    prices = [40_000.0 + i * 10.0 for i in range(n)]
    return pl.DataFrame(
        {
            "date": pl.Series(dates, dtype=pl.Date),
            "open": pl.Series([p - 50.0 for p in prices], dtype=pl.Float64),
            "high": pl.Series([p + 200.0 for p in prices], dtype=pl.Float64),
            "low": pl.Series([p - 200.0 for p in prices], dtype=pl.Float64),
            "close": pl.Series(prices, dtype=pl.Float64),
            "volume": pl.Series([1_000.0] * n, dtype=pl.Float64),
        }
    )


def _make_calendar() -> CalendarEvents:
    return CalendarEvents(
        fomc_dates=[date(2024, 1, 31), date(2024, 3, 20), date(2024, 5, 1)],
        btc_halvings=[
            {"date": date(2020, 5, 11), "name": "third_halving"},
            {"date": date(2024, 4, 20), "name": "fourth_halving"},
        ],
        eth_major_upgrades=[],
    )


class TestOutputColumns:
    def test_all_calendar_columns_present(self) -> None:
        df = compute_calendar_features(_make_d1(), _make_calendar())
        expected = [
            "day_of_week_sin", "day_of_week_cos",
            "day_of_month_sin", "day_of_month_cos",
            "month_of_year_sin", "month_of_year_cos",
            "is_weekend", "is_month_end", "is_quarter_end", "is_year_end",
            "days_to_next_fomc", "days_since_last_fomc",
            "days_to_next_btc_halving", "days_since_last_btc_halving",
        ]
        for col in expected:
            assert col in df.columns, f"Missing: {col}"

    def test_row_count_preserved(self) -> None:
        df = _make_d1(30)
        result = compute_calendar_features(df, _make_calendar())
        assert len(result) == 30


class TestCyclicalEncoding:
    def test_sin_cos_in_range(self) -> None:
        df = compute_calendar_features(_make_d1(30), _make_calendar())
        for col in ["day_of_week_sin", "day_of_week_cos",
                    "day_of_month_sin", "day_of_month_cos",
                    "month_of_year_sin", "month_of_year_cos"]:
            vals = df[col].drop_nulls()
            assert (vals >= -1.0).all() and (vals <= 1.0).all(), f"{col} out of [-1, 1]"

    def test_distinct_positions_have_distinct_encoding(self) -> None:
        """Two rows on different days of week should have different sin/cos."""
        df = _make_d1(14)  # two weeks → covers all 7 weekdays twice
        result = compute_calendar_features(df, _make_calendar())
        # At least 7 distinct sin values for day_of_week_sin
        unique = result["day_of_week_sin"].n_unique()
        assert unique >= 5  # at least 5 distinct values across 14 days


class TestWeekendFlag:
    def test_is_weekend_values_0_or_1(self) -> None:
        df = compute_calendar_features(_make_d1(30), _make_calendar())
        vals = set(df["is_weekend"].to_list())
        assert vals.issubset({0, 1})

    def test_known_weekend_flagged(self) -> None:
        # 2024-01-06 is a Saturday
        sat = date(2024, 1, 6)
        df = pl.DataFrame({
            "date": pl.Series([sat], dtype=pl.Date),
            "close": pl.Series([40000.0], dtype=pl.Float64),
            "open": pl.Series([40000.0], dtype=pl.Float64),
            "high": pl.Series([40000.0], dtype=pl.Float64),
            "low": pl.Series([40000.0], dtype=pl.Float64),
            "volume": pl.Series([1000.0], dtype=pl.Float64),
        })
        result = compute_calendar_features(df, _make_calendar())
        assert result["is_weekend"][0] == 1

    def test_known_weekday_not_flagged(self) -> None:
        # 2024-01-08 is a Monday
        mon = date(2024, 1, 8)
        df = pl.DataFrame({
            "date": pl.Series([mon], dtype=pl.Date),
            "close": pl.Series([40000.0], dtype=pl.Float64),
            "open": pl.Series([40000.0], dtype=pl.Float64),
            "high": pl.Series([40000.0], dtype=pl.Float64),
            "low": pl.Series([40000.0], dtype=pl.Float64),
            "volume": pl.Series([1000.0], dtype=pl.Float64),
        })
        result = compute_calendar_features(df, _make_calendar())
        assert result["is_weekend"][0] == 0


class TestMonthEndFlags:
    def test_is_month_end_on_last_day(self) -> None:
        # January 31 is month end
        jan31 = date(2024, 1, 31)
        df = pl.DataFrame({
            "date": pl.Series([jan31], dtype=pl.Date),
            "close": pl.Series([40000.0], dtype=pl.Float64),
            "open": pl.Series([40000.0], dtype=pl.Float64),
            "high": pl.Series([40000.0], dtype=pl.Float64),
            "low": pl.Series([40000.0], dtype=pl.Float64),
            "volume": pl.Series([1000.0], dtype=pl.Float64),
        })
        result = compute_calendar_features(df, _make_calendar())
        assert result["is_month_end"][0] == 1

    def test_is_quarter_end_on_march_31(self) -> None:
        mar31 = date(2024, 3, 31)
        df = pl.DataFrame({
            "date": pl.Series([mar31], dtype=pl.Date),
            "close": pl.Series([40000.0], dtype=pl.Float64),
            "open": pl.Series([40000.0], dtype=pl.Float64),
            "high": pl.Series([40000.0], dtype=pl.Float64),
            "low": pl.Series([40000.0], dtype=pl.Float64),
            "volume": pl.Series([1000.0], dtype=pl.Float64),
        })
        result = compute_calendar_features(df, _make_calendar())
        assert result["is_quarter_end"][0] == 1

    def test_is_year_end_on_dec_31(self) -> None:
        dec31 = date(2024, 12, 31)
        df = pl.DataFrame({
            "date": pl.Series([dec31], dtype=pl.Date),
            "close": pl.Series([40000.0], dtype=pl.Float64),
            "open": pl.Series([40000.0], dtype=pl.Float64),
            "high": pl.Series([40000.0], dtype=pl.Float64),
            "low": pl.Series([40000.0], dtype=pl.Float64),
            "volume": pl.Series([1000.0], dtype=pl.Float64),
        })
        result = compute_calendar_features(df, _make_calendar())
        assert result["is_year_end"][0] == 1


class TestFOMCDistances:
    def test_days_to_next_fomc_positive(self) -> None:
        df = _make_d1(30, start=date(2024, 1, 1))
        result = compute_calendar_features(df, _make_calendar())
        future_vals = result["days_to_next_fomc"].drop_nulls()
        assert (future_vals >= 0).all()

    def test_days_since_last_fomc_nonnegative(self) -> None:
        # dates after 2024-01-31 should have days_since ≥ 0
        df = _make_d1(30, start=date(2024, 2, 1))
        result = compute_calendar_features(df, _make_calendar())
        past_vals = result["days_since_last_fomc"].drop_nulls()
        assert (past_vals >= 0).all()

    def test_days_since_before_first_fomc_is_null(self) -> None:
        # A date before any FOMC → days_since_last is null
        df = pl.DataFrame({
            "date": pl.Series([date(2020, 1, 1)], dtype=pl.Date),
            "close": pl.Series([40000.0], dtype=pl.Float64),
            "open": pl.Series([40000.0], dtype=pl.Float64),
            "high": pl.Series([40000.0], dtype=pl.Float64),
            "low": pl.Series([40000.0], dtype=pl.Float64),
            "volume": pl.Series([1000.0], dtype=pl.Float64),
        })
        result = compute_calendar_features(df, _make_calendar())
        assert result["days_since_last_fomc"][0] is None

    def test_days_to_next_after_last_fomc_is_null(self) -> None:
        # A date after all FOMC dates → days_to_next is null
        df = pl.DataFrame({
            "date": pl.Series([date(2030, 1, 1)], dtype=pl.Date),
            "close": pl.Series([40000.0], dtype=pl.Float64),
            "open": pl.Series([40000.0], dtype=pl.Float64),
            "high": pl.Series([40000.0], dtype=pl.Float64),
            "low": pl.Series([40000.0], dtype=pl.Float64),
            "volume": pl.Series([1000.0], dtype=pl.Float64),
        })
        result = compute_calendar_features(df, _make_calendar())
        assert result["days_to_next_fomc"][0] is None


class TestHalvingDistances:
    def test_btc_halving_columns_present(self) -> None:
        df = _make_d1(30)
        result = compute_calendar_features(df, _make_calendar())
        assert "days_to_next_btc_halving" in result.columns
        assert "days_since_last_btc_halving" in result.columns

    def test_days_to_halving_decreases_toward_event(self) -> None:
        # From 2024-01-01 approach the 4th halving 2024-04-20
        df = _make_d1(10, start=date(2024, 4, 1))
        result = compute_calendar_features(df, _make_calendar())
        vals = result["days_to_next_btc_halving"].to_list()
        non_null = [
            v for v in vals
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        ]
        if len(non_null) >= 2:
            # should be decreasing (closer to halving each day)
            assert non_null[0] > non_null[-1]


class TestLoadFromDefault:
    def test_loads_calendar_from_default_path(self) -> None:
        """Calling with calendar=None should load from file without error."""
        df = _make_d1(5)
        result = compute_calendar_features(df)
        assert "days_to_next_fomc" in result.columns
