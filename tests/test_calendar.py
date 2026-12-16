from pathlib import Path

from rotor.weather import harvest_days, load_calendar


def test_calendar_windows():
    cal = load_calendar(Path("configs/calendar.yaml"))
    for muni in ("sorriso", "rio_verde", "cascavel", "cruz_alta"):
        assert cal[muni]["soy"] and cal[muni]["corn"]


def test_harvest_days_inside_windows():
    cal = load_calendar(Path("configs/calendar.yaml"))
    days = harvest_days(cal, "sorriso", "soy", "2022-07-01", "2023-06-30")
    assert len(days) > 60
    assert days.min().month >= 1 and days.max().month <= 4
