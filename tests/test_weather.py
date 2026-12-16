from pathlib import Path

import numpy as np
import pandas as pd

from rotor.weather import fill_gaps, load_weather

MUNIS = {"sorriso", "rio_verde", "cascavel", "cruz_alta"}


def test_weather_complete():
    w = load_weather()
    assert set(w.muni) == MUNIS
    assert w.groupby("muni").date.nunique().eq(1096).all()  # 2022-07-01..2025-06-30
    assert w[["tmax", "tmin", "rh", "rain_mm"]].notna().all().all()
    assert w.tmax.between(-5, 48).all() and w.rh.between(0, 100).all() and (w.rain_mm >= 0).all()


def test_fill_gaps_interpolates_power_missing_flag():
    df = pd.DataFrame({"tmax": [30.0, -999.0, 32.0], "rh": [70.0, 80.0, -999.0]})
    out, n = fill_gaps(df)
    assert n == 2
    assert out.tmax.tolist() == [30.0, 31.0, 32.0]
    assert np.isfinite(out.rh).all()
