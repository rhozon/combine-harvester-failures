from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rotor.world import load_config

CONFIG = Path("configs/world.yaml")
RAIN_DAY = pd.Timestamp("2024-02-21")  # dry (< 6 mm) in all four municipalities, inside soy/corn windows


def base_cfg(scenario: str = "a"):
    return load_config(CONFIG, scenario)


def cfg_with_rain_day():
    cfg = base_cfg()
    cfg.weather_overrides = {RAIN_DAY.strftime("%Y-%m-%d"): {"rain_mm": 40.0}}
    return cfg


def next_window_throughput_change_after_high_pressure(w: pd.DataFrame) -> float:
    """Mean change of the throughput target in the next window after a top-decile rotor pressure."""
    w = w.sort_values(["machine_id", "ts"])
    same_day = w.groupby(["machine_id", "date"]).cumcount(ascending=False) > 0
    nxt = w.groupby(["machine_id", "date"]).throughput_target.shift(-1)
    high = w.rotor_pressure > w.groupby("crop", observed=True).rotor_pressure.transform(lambda s: s.quantile(0.9))
    d = (nxt - w.throughput_target)[same_day & high]
    return float(d.mean())


@pytest.fixture(scope="session")
def cfg():
    return base_cfg()
