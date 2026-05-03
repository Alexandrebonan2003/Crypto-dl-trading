"""Tests for threshold grid search."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from src.backtest.threshold_search import ThresholdResult, search_thresholds


def _make_price_df(n: int = 200) -> pl.DataFrame:
    """Synthetic OHLCV for testing."""
    import numpy as np

    rng = np.random.default_rng(42)
    base = 40000.0
    prices = base + np.cumsum(rng.normal(0, 100, n))
    prices = np.clip(prices, 1000.0, None)
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame(
        {
            "ts": ts,
            "open": prices.tolist(),
            "high": (prices * 1.002).tolist(),
            "low": (prices * 0.998).tolist(),
            "close": prices.tolist(),
            "volume": [1000.0] * n,
        }
    )


def _make_preds_df(n: int = 200, prob: float = 0.6) -> pl.DataFrame:
    """Synthetic predictions DataFrame."""
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame({"ts": ts, "prob_up": [prob] * n})


def test_search_returns_n_results() -> None:
    """Number of results equals the threshold grid size."""
    from src.models.baselines.dl_strategy import DLDirectionStrategy

    preds = _make_preds_df()
    df_price = _make_price_df()
    grid = [0.50, 0.55, 0.60]

    def make_strat(tl: float, ts: float) -> DLDirectionStrategy:
        return DLDirectionStrategy(preds, "BTC/USDT", threshold_long=tl, threshold_short=ts)

    results = search_thresholds(make_strat, df_price, threshold_grid=grid)
    assert len(results) == len(grid)


def test_results_sorted_descending_sharpe() -> None:
    """Results are sorted by Sharpe in descending order."""
    from src.models.baselines.dl_strategy import DLDirectionStrategy

    preds = _make_preds_df()
    df_price = _make_price_df()
    grid = [0.50, 0.55, 0.60, 0.65]

    def make_strat(tl: float, ts: float) -> DLDirectionStrategy:
        return DLDirectionStrategy(preds, "BTC/USDT", threshold_long=tl, threshold_short=ts)

    results = search_thresholds(make_strat, df_price, threshold_grid=grid)
    sharpes = [r.sharpe for r in results]
    assert sharpes == sorted(sharpes, reverse=True)


def test_threshold_result_fields() -> None:
    """ThresholdResult has all expected fields."""
    from src.models.baselines.dl_strategy import DLDirectionStrategy

    preds = _make_preds_df()
    df_price = _make_price_df()
    grid = [0.55]

    def make_strat(tl: float, ts: float) -> DLDirectionStrategy:
        return DLDirectionStrategy(preds, "BTC/USDT", threshold_long=tl, threshold_short=ts)

    results = search_thresholds(make_strat, df_price, threshold_grid=grid)
    r = results[0]
    assert isinstance(r, ThresholdResult)
    assert r.threshold_long == pytest.approx(0.55)
    assert r.threshold_short == pytest.approx(0.45)
    assert isinstance(r.sharpe, float)
    assert isinstance(r.max_dd, float)
    assert isinstance(r.n_trades, int)
    assert isinstance(r.total_return, float)


def test_high_threshold_fewer_trades() -> None:
    """Higher threshold_long → fewer or equal trade entries."""
    import numpy as np

    from src.models.baselines.dl_strategy import DLDirectionStrategy

    rng = np.random.default_rng(7)
    n = 300
    prob_arr = rng.uniform(0.4, 0.8, n).tolist()
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]
    preds = pl.DataFrame({"ts": ts, "prob_up": prob_arr})
    df_price = _make_price_df(n)
    grid = [0.50, 0.65]

    def make_strat(tl: float, tsh: float) -> DLDirectionStrategy:
        return DLDirectionStrategy(preds, "BTC/USDT", threshold_long=tl, threshold_short=tsh)

    results_by_tl = {
        r.threshold_long: r
        for r in search_thresholds(make_strat, df_price, threshold_grid=grid)
    }
    assert results_by_tl[0.65].n_trades <= results_by_tl[0.50].n_trades
