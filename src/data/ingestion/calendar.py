"""Calendar events loader for V2 feature engineering."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from src.config.paths import PATHS

_DEFAULT_CALENDAR_PATH = PATHS.REPO_ROOT / "data" / "external" / "calendar.yaml"


@dataclass
class CalendarEvents:
    """Structured container for calendar events.

    Attributes:
        fomc_dates: List of FOMC meeting end dates (market-moving days).
        btc_halvings: List of dicts with 'date', 'name', 'block_height' keys.
        eth_major_upgrades: List of dicts with 'date', 'name' keys.
    """

    fomc_dates: list[date] = field(default_factory=list)
    btc_halvings: list[dict] = field(default_factory=list)
    eth_major_upgrades: list[dict] = field(default_factory=list)


def load_calendar_events(path: Path | None = None) -> CalendarEvents:
    """Load calendar events from YAML file.

    Args:
        path: Path to calendar YAML file. Defaults to ``data/external/calendar.yaml``.

    Returns:
        :class:`CalendarEvents` populated from the YAML file.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
    """
    if path is None:
        path = _DEFAULT_CALENDAR_PATH

    if not path.exists():
        raise FileNotFoundError(f"Calendar file not found: {path}")

    with open(path) as f:
        raw: dict = yaml.safe_load(f)

    fomc_dates: list[date] = []
    for d in raw.get("fomc_dates", []):
        fomc_dates.append(date.fromisoformat(str(d)))

    btc_halvings: list[dict] = []
    for item in raw.get("btc_halvings", []):
        entry = dict(item)
        entry["date"] = date.fromisoformat(str(entry["date"]))
        btc_halvings.append(entry)

    eth_upgrades: list[dict] = []
    for item in raw.get("eth_major_upgrades", []):
        entry = dict(item)
        entry["date"] = date.fromisoformat(str(entry["date"]))
        eth_upgrades.append(entry)

    return CalendarEvents(
        fomc_dates=sorted(fomc_dates),
        btc_halvings=sorted(btc_halvings, key=lambda x: x["date"]),
        eth_major_upgrades=sorted(eth_upgrades, key=lambda x: x["date"]),
    )
