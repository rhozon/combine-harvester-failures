"""Real daily weather (NASA POWER) and harvest calendars (CONAB) for four municipalities."""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)

# Municipal seats (IBGE). NASA POWER resolves 0.5 x 0.625 degrees, so 0.01 degree is ample.
SEATS = {
    "sorriso": (-12.545, -55.711),
    "rio_verde": (-17.792, -50.919),
    "cascavel": (-24.956, -53.455),
    "cruz_alta": (-28.639, -53.606),
}
POWER_PARAMS = ("T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS2M")
RENAME = {"T2M_MAX": "tmax", "T2M_MIN": "tmin", "RH2M": "rh", "PRECTOTCORR": "rain_mm", "WS2M": "wind"}
PERIOD = ("2022-07-01", "2025-06-30")
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "public" / "weather_daily.csv"


def fetch_power(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Daily point data from the NASA POWER API (community AG)."""
    q = urllib.parse.urlencode({
        "parameters": ",".join(POWER_PARAMS), "community": "AG", "latitude": lat,
        "longitude": lon, "start": start.replace("-", ""), "end": end.replace("-", ""),
        "format": "JSON",
    })
    url = "https://power.larc.nasa.gov/api/temporal/daily/point?" + q
    with urllib.request.urlopen(url, timeout=120) as r:
        js = json.load(r)
    p = js["properties"]["parameter"]
    df = pd.DataFrame({k: pd.Series(v) for k, v in p.items()})
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df.rename_axis("date").reset_index()


def fill_gaps(df: pd.DataFrame, flag: float = -999.0) -> tuple[pd.DataFrame, int]:
    """Replace the POWER missing flag by linear interpolation; return the frame and the count filled."""
    out = df.copy()
    num = out.select_dtypes("number").columns
    mask = out[num].eq(flag) | out[num].isna()
    n = int(mask.to_numpy().sum())
    out[num] = out[num].mask(mask).interpolate(limit_direction="both")
    return out, n


def build_weather(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    frames = []
    for muni, (lat, lon) in SEATS.items():
        raw = fetch_power(lat, lon, *PERIOD)
        df, n = fill_gaps(raw)
        log.info("%s: %d POWER gaps filled", muni, n)
        df = df.rename(columns=RENAME)
        df.insert(0, "muni", muni)
        frames.append(df)
    w = pd.concat(frames, ignore_index=True)
    w["date"] = w["date"].dt.strftime("%Y-%m-%d")
    w = w[["muni", "date", "tmax", "tmin", "rh", "rain_mm", "wind"]].round(3)
    path.parent.mkdir(parents=True, exist_ok=True)
    w.to_csv(path, index=False)
    return w


def load_weather(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    w = pd.read_csv(path)
    w["date"] = pd.to_datetime(w["date"])
    return w


def load_calendar(path: Path) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """muni -> crop -> list of (start MM-DD, end MM-DD) harvest windows."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {m: {c: [tuple(w) for w in wins] for c, wins in crops.items()}
            for m, crops in raw["harvest"].items()}


def harvest_days(cal, muni: str, crop: str, start: str, end: str) -> pd.DatetimeIndex:
    """Calendar days in [start, end] that fall inside a harvest window of (muni, crop)."""
    days = pd.date_range(start, end, freq="D")
    md = days.strftime("%m-%d")
    keep = np.zeros(len(days), bool)
    for a, b in cal[muni][crop]:
        keep |= (md >= a) & (md <= b) if a <= b else (md >= a) | (md <= b)
    return days[keep]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    w = build_weather()
    print(w.groupby("muni").agg(days=("date", "nunique"), rain=("rain_mm", "sum")))
