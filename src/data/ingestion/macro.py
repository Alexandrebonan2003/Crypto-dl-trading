"""Macro data ingestion — DXY, TNX, VIX via yfinance.

All three series are daily (weekday only). Weekend and holiday gaps are
forward-filled with a maximum age of 80 hours (3+ days) to bridge weekends
while still allowing staleness tracking.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import yfinance as yf
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

MACRO_TICKERS: dict[str, str] = {
    "DXY": "DX-Y.NYB",
    "TNX": "^TNX",
    "VIX": "^VIX",
}

_MAX_FFILL_DAYS = 4  # bridge weekends (Fri → Mon = 3 days gap, +1 buffer)


class MacroFetcher:
    """Fetches macro time series from Yahoo Finance.

    Downloads daily closing prices for DXY, TNX, and VIX.
    Forward-fills weekend/holiday gaps up to ``max_ffill_days`` calendar days.

    Args:
        max_ffill_days: Maximum number of calendar days to forward-fill.
    """

    def __init__(self, max_ffill_days: int = _MAX_FFILL_DAYS) -> None:
        self._max_ffill_days = max_ffill_days

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def fetch_series(
        self,
        name: str,
        since: datetime,
        until: datetime | None = None,
        ticker: str | None = None,
    ) -> pl.DataFrame:
        """Fetch a single macro series.

        Args:
            name: Friendly name, e.g. ``'DXY'``.  Used for logging and error messages.
            since: Start datetime (UTC).
            until: End datetime (UTC); defaults to now.
            ticker: Yahoo Finance ticker override; falls back to ``MACRO_TICKERS[name]``.

        Returns:
            DataFrame with columns: ``ts`` (UTC Date), ``close`` (Float64),
            ``ffill_age_days`` (Float64). Days with no data have ``close=null``
            beyond the max ffill horizon.
        """
        if until is None:
            until = datetime.now(UTC)

        if ticker is None:
            if name not in MACRO_TICKERS:
                raise ValueError(f"Unknown macro name '{name}'. Known: {list(MACRO_TICKERS)}")
            ticker = MACRO_TICKERS[name]

        # yfinance end date is exclusive, add one day
        end_str = (until + timedelta(days=1)).strftime("%Y-%m-%d")
        start_str = since.strftime("%Y-%m-%d")

        logger.info("Fetching {} ({}) from {} to {}", name, ticker, start_str, end_str)
        raw = yf.download(ticker, start=start_str, end=end_str, progress=False, auto_adjust=True)

        if raw.empty:
            logger.warning("No macro data returned for {} ({})", name, ticker)
            return _empty_macro_df()

        # Extract close column — yfinance returns MultiIndex when one ticker
        if hasattr(raw.columns, "levels"):
            close_series = raw["Close"][ticker]
        else:
            close_series = raw["Close"]

        dates = [d.to_pydatetime().replace(tzinfo=UTC) for d in close_series.index]
        values = [float(v) for v in close_series.values]

        df = pl.DataFrame(
            {
                "ts": pl.Series(dates, dtype=pl.Datetime("us", "UTC")),
                "close": pl.Series(values, dtype=pl.Float64),
            }
        ).filter(
            (pl.col("ts") >= since) & (pl.col("ts") <= until)
        ).sort("ts")

        df = _build_daily_grid_and_ffill(df, since, until, self._max_ffill_days)

        logger.info("Fetched {} macro rows for {}", df["close"].drop_nulls().len(), name)
        return df

    def fetch_all(
        self,
        since: datetime,
        until: datetime | None = None,
    ) -> dict[str, pl.DataFrame]:
        """Fetch DXY, TNX, and VIX in sequence.

        Args:
            since: Start datetime (UTC).
            until: End datetime (UTC); defaults to now.

        Returns:
            Dict mapping name → DataFrame with ``ts``, ``close``, ``ffill_age_days``.
        """
        result: dict[str, pl.DataFrame] = {}
        for name in MACRO_TICKERS:
            try:
                result[name] = self.fetch_series(name, since, until)
            except Exception as exc:
                logger.warning("Failed to fetch {}: {}", name, exc)
                result[name] = _empty_macro_df()
        return result


def _build_daily_grid_and_ffill(
    df: pl.DataFrame,
    since: datetime,
    until: datetime,
    max_ffill_days: int,
) -> pl.DataFrame:
    """Fill a complete daily UTC grid and track staleness.

    Args:
        df: Raw DataFrame with ``ts`` and ``close`` columns (no weekends/holidays).
        since: Grid start.
        until: Grid end.
        max_ffill_days: Values older than this many days are set to null.

    Returns:
        DataFrame with ``ts``, ``close``, ``ffill_age_days`` on a full daily grid.
    """
    # Build full daily UTC grid
    grid_days: list[datetime] = []
    cur = datetime(since.year, since.month, since.day, tzinfo=UTC)
    end_day = datetime(until.year, until.month, until.day, tzinfo=UTC)
    while cur <= end_day:
        grid_days.append(cur)
        cur += timedelta(days=1)

    grid = pl.DataFrame({"ts": pl.Series(grid_days, dtype=pl.Datetime("us", "UTC"))})

    df_tagged = df.with_columns(pl.col("ts").alias("_last_obs_ts"))
    aligned = grid.join_asof(df_tagged, on="ts", strategy="backward")

    aligned = aligned.with_columns(
        (
            (pl.col("ts") - pl.col("_last_obs_ts")).dt.total_seconds() / 86400.0
        ).cast(pl.Float64).alias("ffill_age_days")
    )

    # Null out values beyond the ffill horizon
    aligned = aligned.with_columns(
        pl.when(pl.col("ffill_age_days") > max_ffill_days)
        .then(None)
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when(pl.col("ffill_age_days") > max_ffill_days)
        .then(None)
        .otherwise(pl.col("ffill_age_days"))
        .alias("ffill_age_days"),
    )

    return aligned.drop("_last_obs_ts").select(["ts", "close", "ffill_age_days"])


def _empty_macro_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": pl.Series([], dtype=pl.Datetime("us", "UTC")),
            "close": pl.Series([], dtype=pl.Float64),
            "ffill_age_days": pl.Series([], dtype=pl.Float64),
        }
    )


def align_macro_to_d1(
    df_macro: pl.DataFrame,
    df_d1: pl.DataFrame,
    col_name: str,
    date_col: str = "date",
) -> pl.DataFrame:
    """Align a macro series onto a D1 OHLCV grid (causal backward ffill).

    Args:
        df_macro: DataFrame with ``ts`` (UTC Datetime) and ``close`` columns.
        df_d1: D1 OHLCV DataFrame with ``date`` column (pl.Date).
        col_name: Output column name for the close values.
        date_col: Name of the date column in ``df_d1``.

    Returns:
        ``df_d1`` augmented with ``{col_name}`` and ``{col_name}_age_days``.
    """
    if df_macro.is_empty():
        return df_d1.with_columns(
            pl.lit(None).cast(pl.Float64).alias(col_name),
            pl.lit(None).cast(pl.Float64).alias(f"{col_name}_age_days"),
        )

    df_macro_sorted = df_macro.sort("ts").with_columns(
        pl.col("ts").alias("_macro_ts")
    ).rename({"close": col_name})

    df_d1_ts = df_d1.with_columns(
        pl.col(date_col).cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("_ts_midnight")
    ).sort("_ts_midnight")

    aligned = df_d1_ts.join_asof(
        df_macro_sorted.select(["ts", col_name, "_macro_ts"]),
        left_on="_ts_midnight",
        right_on="ts",
        strategy="backward",
    ).with_columns(
        (
            (pl.col("_ts_midnight") - pl.col("_macro_ts")).dt.total_seconds() / 86400.0
        ).cast(pl.Float64).alias(f"{col_name}_age_days")
    ).drop(["_ts_midnight", "_macro_ts"])

    return aligned
