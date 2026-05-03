"""Calendar features for D1 ML/DL — cyclical encodings and event distances.

All features are fully causal: they depend only on the current date and
past/present event dates from calendar.yaml (no future events).
"""
from __future__ import annotations

import math
from datetime import date

import polars as pl

from src.data.ingestion.calendar import CalendarEvents, load_calendar_events


def compute_calendar_features(
    df: pl.DataFrame,
    calendar: CalendarEvents | None = None,
    date_col: str = "date",
) -> pl.DataFrame:
    """Compute calendar-based features for D1 data.

    Args:
        df: D1 OHLCV DataFrame with a date column.
        calendar: :class:`CalendarEvents` instance. Loaded from ``data/external/calendar.yaml``
            if None.
        date_col: Name of the date column (dtype ``pl.Date``).

    Returns:
        ``df`` augmented with calendar feature columns:

        - ``day_of_week_sin``, ``day_of_week_cos``: cyclical day of week (0=Mon, 6=Sun)
        - ``day_of_month_sin``, ``day_of_month_cos``: cyclical day of month (1-31)
        - ``month_of_year_sin``, ``month_of_year_cos``: cyclical month (1-12)
        - ``is_weekend``: 1 if Saturday or Sunday, else 0 (crypto trades 24/7)
        - ``is_month_end``: 1 if last day of month
        - ``is_quarter_end``: 1 if last day of quarter (Mar/Jun/Sep/Dec)
        - ``is_year_end``: 1 if Dec 31
        - ``days_to_next_fomc``: calendar days to next FOMC date
        - ``days_since_last_fomc``: calendar days since most recent past FOMC date
        - ``days_to_next_btc_halving``: calendar days to next BTC halving
        - ``days_since_last_btc_halving``: calendar days since last BTC halving
    """
    if calendar is None:
        calendar = load_calendar_events()

    out = df.with_columns(
        pl.col(date_col).dt.weekday().alias("_dow"),  # 1=Mon, 7=Sun in Polars
        pl.col(date_col).dt.day().alias("_dom"),
        pl.col(date_col).dt.month().alias("_month"),
    )

    # Cyclical encoding (sine / cosine)
    out = out.with_columns(
        _sin_cos("_dow", 7, "day_of_week") +
        _sin_cos("_dom", 31, "day_of_month") +
        _sin_cos("_month", 12, "month_of_year")
    )

    # is_weekend: Polars weekday 6=Sat, 7=Sun
    out = out.with_columns(
        pl.when(pl.col("_dow") >= 6)
        .then(pl.lit(1).cast(pl.Int8))
        .otherwise(pl.lit(0).cast(pl.Int8))
        .alias("is_weekend")
    )

    # Month / quarter / year end
    out = out.with_columns(
        # is_month_end: next day is a different month
        (pl.col(date_col).dt.month_end() == pl.col(date_col))
        .cast(pl.Int8)
        .alias("is_month_end")
    )
    out = out.with_columns(
        (
            (pl.col("is_month_end") == 1) &
            pl.col(date_col).dt.month().is_in([3, 6, 9, 12])
        ).cast(pl.Int8).alias("is_quarter_end"),
        (
            (pl.col("is_month_end") == 1) &
            (pl.col(date_col).dt.month() == 12)
        ).cast(pl.Int8).alias("is_year_end"),
    )

    # FOMC distances
    if calendar.fomc_dates:
        fomc_col = _distance_to_events(
            out[date_col], calendar.fomc_dates, "days_to_next_fomc", "days_since_last_fomc"
        )
        out = pl.concat([out, fomc_col], how="horizontal")

    # BTC halving distances
    halving_dates = [h["date"] for h in calendar.btc_halvings]
    if halving_dates:
        halv_col = _distance_to_events(
            out[date_col], halving_dates,
            "days_to_next_btc_halving", "days_since_last_btc_halving"
        )
        out = pl.concat([out, halv_col], how="horizontal")

    # Drop temp columns
    out = out.drop(["_dow", "_dom", "_month"])

    return out


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _sin_cos(col: str, period: float, prefix: str) -> list[pl.Expr]:
    """Return [sin, cos] expressions for cyclical encoding."""
    return [
        (2 * math.pi * pl.col(col) / period).sin().alias(f"{prefix}_sin"),
        (2 * math.pi * pl.col(col) / period).cos().alias(f"{prefix}_cos"),
    ]


def _distance_to_events(
    dates: pl.Series,
    event_dates: list[date],
    col_to_next: str,
    col_since_last: str,
) -> pl.DataFrame:
    """Compute days-to-next and days-since-last for a list of event dates.

    Both are computed per row based on the bar date only (causal).
    """
    events_sorted = sorted(event_dates)
    to_next: list[float | None] = []
    since_last: list[float | None] = []

    for d in dates.to_list():
        if d is None:
            to_next.append(None)
            since_last.append(None)
            continue

        # days to next event (first event strictly after d)
        fut = [e for e in events_sorted if e > d]
        to_next.append(float((fut[0] - d).days) if fut else None)

        # days since last event (most recent event on or before d)
        past = [e for e in events_sorted if e <= d]
        since_last.append(float((d - past[-1]).days) if past else None)

    return pl.DataFrame(
        {
            col_to_next: pl.Series(to_next, dtype=pl.Float64),
            col_since_last: pl.Series(since_last, dtype=pl.Float64),
        }
    )
