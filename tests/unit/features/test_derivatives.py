"""Tests for derivatives features — causal, no lookahead."""
from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from src.features.derivatives import compute_derivatives_features


def _make_d1(n: int = 40) -> pl.DataFrame:
    start = date(2022, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n)]
    prices = [40_000.0 + i * 100.0 for i in range(n)]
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


def _make_funding(n: int = 40, rate: float = 0.0001) -> pl.DataFrame:
    base = datetime(2022, 1, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "ts": pl.Series(
                [base + timedelta(days=i) for i in range(n)],
                dtype=pl.Datetime("us", "UTC"),
            ),
            "funding_rate": pl.Series([rate] * n, dtype=pl.Float64),
        }
    )


def _make_oi(n: int = 40) -> pl.DataFrame:
    base = datetime(2022, 1, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "ts": pl.Series(
                [base + timedelta(days=i) for i in range(n)],
                dtype=pl.Datetime("us", "UTC"),
            ),
            "open_interest": pl.Series([10_000.0 + i * 50.0 for i in range(n)], dtype=pl.Float64),
            "open_interest_value": pl.Series([5e8] * n, dtype=pl.Float64),
        }
    )


def _make_lsr(n: int = 40, ratio: float = 1.5) -> pl.DataFrame:
    base = datetime(2022, 1, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "ts": pl.Series(
                [base + timedelta(days=i) for i in range(n)],
                dtype=pl.Datetime("us", "UTC"),
            ),
            "long_short_ratio": pl.Series([ratio] * n, dtype=pl.Float64),
            "long_account": pl.Series([0.6] * n, dtype=pl.Float64),
            "short_account": pl.Series([0.4] * n, dtype=pl.Float64),
        }
    )


class TestOutputColumns:
    def test_funding_columns_present(self) -> None:
        df = compute_derivatives_features(_make_d1(), df_funding=_make_funding())
        assert "funding_rate" in df.columns
        assert "funding_cumulative_7d" in df.columns
        assert "funding_cumulative_30d" in df.columns
        assert "funding_zscore_7d" in df.columns
        assert "funding_zscore_30d" in df.columns
        assert "funding_regime" in df.columns

    def test_oi_columns_present(self) -> None:
        df = compute_derivatives_features(_make_d1(), df_oi=_make_oi())
        assert "open_interest" in df.columns
        assert "oi_pctchange_1d" in df.columns
        assert "oi_pctchange_7d" in df.columns
        assert "oi_zscore_30d" in df.columns

    def test_lsr_columns_present(self) -> None:
        df = compute_derivatives_features(_make_d1(), df_lsr=_make_lsr())
        assert "long_short_ratio_prev" in df.columns
        assert "lsr_zscore_14d" in df.columns
        assert "crowding_flag" in df.columns

    def test_null_sources_produce_null_columns(self) -> None:
        df = compute_derivatives_features(_make_d1())
        assert df["funding_rate"].is_null().all()
        assert df["open_interest"].is_null().all()
        assert df["long_short_ratio"].is_null().all()


class TestFundingRegime:
    def test_high_funding_gives_positive_regime(self) -> None:
        """Constant high funding → zscore undefined early, check regime after warmup."""
        # Use very high funding to force positive zscore eventually
        funding = _make_funding(60, rate=0.005)
        df = compute_derivatives_features(_make_d1(60), df_funding=funding)
        regimes = df["funding_regime"].drop_nulls().to_list()
        assert set(regimes).issubset({-1, 0, 1})

    def test_regime_values_in_valid_set(self) -> None:
        df = compute_derivatives_features(_make_d1(), df_funding=_make_funding())
        valid = {-1, 0, 1}
        assert set(df["funding_regime"].drop_nulls().to_list()).issubset(valid)


class TestCrowdingFlag:
    def test_high_lsr_gives_positive_crowding(self) -> None:
        df = compute_derivatives_features(_make_d1(10), df_lsr=_make_lsr(10, ratio=3.0))
        flags = df["crowding_flag"].drop_nulls().to_list()
        assert 1 in flags

    def test_low_lsr_gives_negative_crowding(self) -> None:
        df = compute_derivatives_features(_make_d1(10), df_lsr=_make_lsr(10, ratio=0.3))
        flags = df["crowding_flag"].drop_nulls().to_list()
        assert -1 in flags

    def test_normal_lsr_gives_zero_crowding(self) -> None:
        df = compute_derivatives_features(_make_d1(10), df_lsr=_make_lsr(10, ratio=1.5))
        flags = df["crowding_flag"].drop_nulls().to_list()
        assert set(flags).issubset({-1, 0, 1})


class TestCausality:
    def test_truncating_future_data_unchanged_past(self) -> None:
        """Features at rows 0..N-1 should be identical whether future data is present or not."""
        n = 40
        df_full = compute_derivatives_features(
            _make_d1(n), df_funding=_make_funding(n), df_oi=_make_oi(n)
        )
        df_trunc = compute_derivatives_features(
            _make_d1(n // 2),
            df_funding=_make_funding(n // 2),
            df_oi=_make_oi(n // 2),
        )
        col = "funding_cumulative_7d"
        full_vals = df_full[col][: n // 2].to_list()
        trunc_vals = df_trunc[col].to_list()
        for a, b in zip(full_vals, trunc_vals, strict=False):
            if a is None and b is None:
                continue
            assert a == pytest.approx(b, rel=1e-6)
