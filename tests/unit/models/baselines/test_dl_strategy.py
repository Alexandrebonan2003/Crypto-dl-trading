"""Tests for DLDirectionStrategy."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl

from src.models.baselines.dl_strategy import DLDirectionStrategy


def _make_preds() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": [
                datetime(2021, 1, 1, tzinfo=UTC),
                datetime(2021, 1, 2, tzinfo=UTC),
                datetime(2021, 1, 3, tzinfo=UTC),
            ],
            "prob_up": [0.70, 0.40, 0.50],
        }
    )


def test_signals_precomputed_correctly() -> None:
    """prob_up → signal mapping respects thresholds."""
    ts1 = datetime(2021, 1, 1, tzinfo=UTC)
    ts2 = datetime(2021, 1, 2, tzinfo=UTC)
    ts3 = datetime(2021, 1, 3, tzinfo=UTC)

    strat = DLDirectionStrategy(
        _make_preds(), "BTC/USDT", threshold_long=0.55, threshold_short=0.45
    )
    assert strat._signals[ts1] == 1    # 0.70 >= 0.55
    assert strat._signals[ts2] == -1   # 0.40 <= 0.45
    assert strat._signals[ts3] == 0    # 0.50 in neutral band


def test_unknown_ts_returns_neutral() -> None:
    """Bar not in predictions → hold (no orders)."""
    strat = DLDirectionStrategy(_make_preds(), "BTC/USDT")
    unknown_ts = datetime(2022, 6, 1, tzinfo=UTC)
    assert strat._signals.get(unknown_ts, 0) == 0


def test_all_long_signals() -> None:
    """All high probabilities → all signals are long."""
    preds = pl.DataFrame(
        {
            "ts": [datetime(2021, 1, i, tzinfo=UTC) for i in range(1, 6)],
            "prob_up": [0.9, 0.8, 0.7, 0.85, 0.95],
        }
    )
    strat = DLDirectionStrategy(preds, "ETH/USDT", threshold_long=0.55)
    assert all(v == 1 for v in strat._signals.values())


def test_symmetric_thresholds() -> None:
    """threshold_long = 1 - threshold_short produces correct split."""
    preds = pl.DataFrame(
        {
            "ts": [datetime(2021, 1, i, tzinfo=UTC) for i in range(1, 4)],
            "prob_up": [0.6, 0.4, 0.5],
        }
    )
    strat = DLDirectionStrategy(preds, "BTC/USDT", threshold_long=0.55, threshold_short=0.45)
    assert strat._signals[datetime(2021, 1, 1, tzinfo=UTC)] == 1
    assert strat._signals[datetime(2021, 1, 2, tzinfo=UTC)] == -1
    assert strat._signals[datetime(2021, 1, 3, tzinfo=UTC)] == 0


def test_empty_predictions_no_signals() -> None:
    """Empty predictions DataFrame → no signals."""
    preds = pl.DataFrame({"ts": [], "prob_up": []}).with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC")),
        pl.col("prob_up").cast(pl.Float64),
    )
    strat = DLDirectionStrategy(preds, "BTC/USDT")
    assert len(strat._signals) == 0
