"""Tests for calendar events loader."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from src.data.ingestion.calendar import load_calendar_events


class TestLoadCalendarEvents:
    def test_loads_fomc_dates(self) -> None:
        events = load_calendar_events()
        assert len(events.fomc_dates) > 0
        assert all(isinstance(d, date) for d in events.fomc_dates)

    def test_fomc_dates_are_sorted(self) -> None:
        events = load_calendar_events()
        assert events.fomc_dates == sorted(events.fomc_dates)

    def test_btc_halvings_loaded(self) -> None:
        events = load_calendar_events()
        assert len(events.btc_halvings) >= 2
        # Third halving
        names = [h["name"] for h in events.btc_halvings]
        assert "third_halving" in names

    def test_eth_upgrades_loaded(self) -> None:
        events = load_calendar_events()
        assert len(events.eth_major_upgrades) >= 2
        names = [u["name"] for u in events.eth_major_upgrades]
        assert "Merge_PoS" in names

    def test_dates_are_date_objects(self) -> None:
        events = load_calendar_events()
        for h in events.btc_halvings:
            assert isinstance(h["date"], date)
        for u in events.eth_major_upgrades:
            assert isinstance(u["date"], date)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_calendar_events(path=tmp_path / "nonexistent.yaml")

    def test_custom_path(self, tmp_path: Path) -> None:
        custom = {
            "fomc_dates": ["2022-03-16", "2022-05-04"],
            "btc_halvings": [{"date": "2024-04-20", "name": "fourth_halving"}],
            "eth_major_upgrades": [],
        }
        p = tmp_path / "calendar.yaml"
        with open(p, "w") as f:
            yaml.dump(custom, f)

        events = load_calendar_events(path=p)
        assert len(events.fomc_dates) == 2
        assert events.fomc_dates[0] == date(2022, 3, 16)
        assert events.btc_halvings[0]["date"] == date(2024, 4, 20)
