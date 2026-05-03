"""Tests for compute_funding_features."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl

from src.features.funding import compute_funding_features


def _make_ohlcv(n: int = 800) -> pl.DataFrame:
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame(
        {
            "ts": ts,
            "open": [40000.0] * n,
            "high": [40100.0] * n,
            "low": [39900.0] * n,
            "close": [40000.0] * n,
            "volume": [100.0] * n,
        }
    )


def _make_funding(n_funding: int = 100, rate: float = 0.0001) -> pl.DataFrame:
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i * 8) for i in range(n_funding)]
    return pl.DataFrame({"ts": ts, "funding_rate": [rate] * n_funding})


def test_empty_funding_returns_null_cols() -> None:
    """Empty funding → all funding columns are null."""
    df = _make_ohlcv(50)
    funding = pl.DataFrame(
        {
            "ts": pl.Series([], dtype=pl.Datetime("us", "UTC")),
            "funding_rate": pl.Series([], dtype=pl.Float64),
        }
    )
    result = compute_funding_features(df, funding)
    for col in ["funding_rate", "funding_zscore_30d", "funding_cumulative_7d"]:
        assert result[col].is_null().all()


def test_output_columns_present() -> None:
    """All expected columns are in the output."""
    df = _make_ohlcv()
    funding = _make_funding()
    result = compute_funding_features(df, funding)
    expected = [
        "funding_rate",
        "funding_age_hours",
        "funding_zscore_30d",
        "funding_cumulative_7d",
        "funding_regime",
    ]
    for col in expected:
        assert col in result.columns, f"Missing column: {col}"


def test_funding_regime_values() -> None:
    """funding_regime values are always in {-1, 0, 1}."""
    df = _make_ohlcv()
    funding = _make_funding()
    result = compute_funding_features(df, funding)
    valid_values = {-1, 0, 1, None}
    actual = set(result["funding_regime"].to_list())
    assert actual.issubset(valid_values)


def test_constant_funding_zscore_near_zero() -> None:
    """Constant funding rate → zscore ≈ 0 after warm-up."""
    df = _make_ohlcv(800)
    funding = _make_funding(100, rate=0.0001)
    result = compute_funding_features(df, funding)
    # After warm-up (720 bars), zscore should be near 0 for constant rate
    tail = result.tail(50).filter(pl.col("funding_zscore_30d").is_not_null())
    if len(tail) > 0:
        max_abs = tail["funding_zscore_30d"].abs().max()
        assert max_abs is not None
        assert max_abs < 1.0  # near 0 for constant rate


def test_causality_truncation() -> None:
    """Funding features on first N rows = features on full df at same positions."""
    n = 800
    df_full = _make_ohlcv(n)
    funding = _make_funding(100)
    result_full = compute_funding_features(df_full, funding)

    # Truncate to first N-100 rows — features for those rows should be identical
    n_trunc = n - 100
    df_trunc = _make_ohlcv(n_trunc)
    result_trunc = compute_funding_features(df_trunc, funding.filter(
        pl.col("ts") <= df_trunc["ts"][-1]
    ))

    cols = ["funding_rate", "funding_cumulative_7d"]
    for col in cols:
        full_vals = result_full[col].head(n_trunc).to_list()
        trunc_vals = result_trunc[col].to_list()
        for i, (a, b) in enumerate(zip(full_vals, trunc_vals, strict=False)):
            if a is not None and b is not None:
                assert abs(a - b) < 1e-10, f"Causality violation at row {i} col {col}"
