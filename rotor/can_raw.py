"""Raw CAN layer: 1-second frames rebuilt from the 10-minute windows, and the field defects a fleet data
team meets in them.

The frames carry only what the machine broadcasts. Farm records (crop, field, weather, scale tickets) and
the service log travel beside them as side tables; nothing hidden in the world reaches either.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import lfilter

from .world import World

WINDOW_S = 600
DTC_PERIOD_S = 10
STUCK_MIN = 30                       # identical consecutive readings that make a stuck sensor


@dataclass(frozen=True)
class Channel:
    period_s: int                    # seconds between frames
    lo: float                        # physical range; readings outside it are transmission faults
    hi: float
    rel_sd: float = 0.0              # within-window noise: rel_sd x |level| + abs_sd, AR(1)
    abs_sd: float = 0.0
    dynamic: bool = True             # a setting or a counter is constant by design and cannot be "stuck"


CHANNELS = {
    "engine_rpm": Channel(1, 0, 3500, 0.004, 2.0),
    "engine_load": Channel(1, 0, 125, 0.03, 0.5),
    "ground_speed": Channel(1, 0, 40, 0.02, 0.05),
    "rotor_rpm": Channel(1, 0, 1500, 0.005, 1.0),
    "rotor_pressure": Channel(1, 0, 1000, 0.03, 1.0),
    "belt_slip": Channel(1, -5, 100, 0.05, 0.05),
    "feeder_rpm": Channel(1, 0, 1000, 0.005, 1.0),
    "mass_flow": Channel(1, -5, 80, 0.05, 0.05),
    "header_height": Channel(1, -20, 200, 0.03, 0.3),
    "coolant_c": Channel(5, -40, 150, 0.005, 0.2),
    "oil_kpa": Channel(5, 0, 1000, 0.01, 2.0),
    "fuel_lph": Channel(5, 0, 250, 0.03, 0.3),
    "dpf_soot": Channel(5, -10, 150, 0.01, 0.2),
    "grain_moisture": Channel(5, 0, 45, 0.01, 0.1),
    "loss_rotor": Channel(5, -5, 20000, 0.05, 0.2),
    "loss_shoe": Channel(5, -5, 20000, 0.05, 0.2),
    "tailings": Channel(5, -5, 100, 0.03, 0.1),
    "screen_clog": Channel(5, -10, 200, 0.03, 0.3),
    "hydro_oil_c": Channel(5, -40, 150, 0.005, 0.2),
    "hydro_charge_kpa": Channel(5, 0, 6000, 0.005, 5.0),
    "sieve_mm": Channel(5, 0, 40, 0.01, 0.05),
    "fan_rpm": Channel(60, 0, 2500, dynamic=False),
    "concave_mm": Channel(60, 0, 80, dynamic=False),
    "header_width": Channel(60, 0, 20, dynamic=False),
    "auto_feed": Channel(60, 0, 1, dynamic=False),
    "hour_meter": Channel(60, 0, 50000, dynamic=False),
}
CHANNEL_NAMES = tuple(CHANNELS) + ("dtc", "dtc_clear")
DYNAMIC = tuple(c for c, ch in CHANNELS.items() if ch.dynamic)
LOSS = ("loss_rotor", "loss_shoe")
DEFECTS = ("gap", "stuck", "out_of_range", "duplicate", "out_of_order", "dtc_clear", "massflow_uncal",
           "loss_gain", "moisture_drift", "header_swap")
DAY_COLS = ("operator_id", "group_id", "season", "crop", "muni", "field_id", "power_class", "architecture", "capacity",
            "days_into_window", "rh_day", "tmax", "tmin", "rain_mm", "rain_prev", "wind", "rain_forecast", "field_km",
            "yield_sc_ha")


def _subset(world: World, machine_ids, days) -> pd.DataFrame:
    w = world.observed().windows if not world.is_observed else world.windows
    keep = w.machine_id.isin(machine_ids) & w.date.isin(pd.to_datetime(list(days)))
    return w[keep].sort_values(["machine_id", "ts"]).reset_index(drop=True)


def raw_frames(world: World, machine_ids: list[int], days: list[str], seed: int) -> pd.DataFrame:
    """What the machines broadcast on the chosen days: one row per frame, long format
    (ts, machine_id, channel, value). Each 10-minute window's readings vary around the window value with
    autocorrelated noise that averages to zero over the window; settings and counters come once a minute;
    an active trouble code repeats every 10 seconds."""
    w = _subset(world, machine_ids, days)
    rng = np.random.default_rng(seed)
    t0 = w.ts.to_numpy("datetime64[ns]")
    mid = w.machine_id.to_numpy(np.int32)
    n = len(w)
    # engine hours: a starting reading per machine plus the operating time before each window
    start = {m: rng.uniform(800.0, 4000.0) for m in np.unique(mid)}
    before = w.groupby("machine_id").cumcount().to_numpy() / 6.0
    hour0 = np.array([start[m] for m in mid]) + before
    parts = []
    for name, ch in CHANNELS.items():
        k = WINDOW_S // ch.period_s
        offs = (np.arange(k) * ch.period_s).astype("timedelta64[s]")
        if name == "hour_meter":
            vals = hour0[:, None] + np.arange(k)[None, :] * ch.period_s / 3600.0
        else:
            level = w[name].to_numpy(float)
            vals = np.repeat(level[:, None], k, axis=1)
            if ch.rel_sd or ch.abs_sd:
                phi = 0.9 if ch.period_s == 1 else 0.7
                e = lfilter([math.sqrt(1.0 - phi * phi)], [1.0, -phi], rng.standard_normal((n, k)), axis=1)
                e -= e.mean(axis=1, keepdims=True)
                vals = vals + (ch.rel_sd * np.abs(level) + ch.abs_sd)[:, None] * e
        parts.append(pd.DataFrame({"ts": (t0[:, None] + offs[None, :]).ravel(), "machine_id": np.repeat(mid, k),
                                   "channel": name, "value": vals.ravel().astype(np.float32)}))
    code = w.dtc.to_numpy()
    on = np.flatnonzero(code != 0)
    k = WINDOW_S // DTC_PERIOD_S
    offs = (np.arange(k) * DTC_PERIOD_S).astype("timedelta64[s]")
    parts.append(pd.DataFrame({"ts": (t0[on, None] + offs[None, :]).ravel(), "machine_id": np.repeat(mid[on], k),
                               "channel": "dtc", "value": np.repeat(code[on], k).astype(np.float32)}))
    f = pd.concat(parts, ignore_index=True)
    f["channel"] = pd.Categorical(f.channel, categories=CHANNEL_NAMES)
    return f.sort_values(["machine_id", "ts", "channel"], kind="stable").reset_index(drop=True)


def raw_meta(world: World, machine_ids: list[int], days: list[str]) -> dict:
    """Side tables a data team holds beside the frames: the machine register (with the header width of
    each header), farm records per machine-day with the scale tickets (sacks and moisture delivered), and
    the service log of plugs and failures."""
    w = _subset(world, machine_ids, days)
    m = world.machines
    machines = m[m.machine_id.isin(machine_ids)][["machine_id", "group_id", "power_class", "architecture", "cap_kgs",
                                                 "width_soy_m", "width_corn_m"]].reset_index(drop=True)
    g = w.groupby(["machine_id", "date"], observed=True)
    rec = g[list(DAY_COLS)].first().reset_index()
    rng = np.random.default_rng(int(np.sum(machine_ids)) + 17)
    tickets = g.apply(lambda d: pd.Series({"delivered_sc": float((d.area_ha * d.yield_sc_ha).sum()),
                                           "delivered_moisture": float(d.grain_moisture.mean())}),
                      include_groups=False).reset_index()
    tickets["delivered_moisture"] += rng.normal(0.0, 0.15, len(tickets))
    days_t = rec.merge(tickets, on=["machine_id", "date"])
    ev = world.events
    end = pd.to_datetime(list(days)).max() + pd.Timedelta(days=1)
    events = ev[ev.machine_id.isin(machine_ids) & (ev.ts >= pd.to_datetime(list(days)).min()) & (ev.ts < end)]
    return {"machines": machines, "days": days_t, "events": events.reset_index(drop=True)}


def _day_key(machine_id: np.ndarray, ts: np.ndarray) -> np.ndarray:
    return machine_id.astype(np.int64) * 100_000 + ts.astype("datetime64[D]").astype(np.int64)


def write_raw(raw_dir: Path, frames: pd.DataFrame, meta: dict) -> None:
    """One Parquet file per machine-day, rows in arrival order, plus the side tables."""
    raw_dir = Path(raw_dir)
    (raw_dir / "frames").mkdir(parents=True, exist_ok=True)
    ts = frames.ts.to_numpy("datetime64[ns]")
    key = _day_key(frames.machine_id.to_numpy(), ts)
    order = np.argsort(key, kind="stable")
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    table = pa.Table.from_pandas(frames[["ts", "machine_id", "channel", "value"]], preserve_index=False)
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(order)]):
        k = int(key[order[a]])
        day = np.datetime64(k % 100_000, "D").astype(str).replace("-", "")
        pq.write_table(table.take(order[a:b]), raw_dir / "frames" / f"m{k // 100_000:04d}_{day}.parquet")
    for name, t in meta.items():
        t.to_parquet(raw_dir / f"{name}.parquet", index=False)


# ---------------------------------------------------------------- defects

def _n(rate: float, pool: int) -> int:
    return min(pool, math.ceil(rate * pool)) if rate > 0 else 0


def inject_defects(frames: pd.DataFrame, rates: dict[str, float], rng: np.random.Generator,
                   meta: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Field defects at the given rates, and a log of every one injected.

    Machine-day defects (gaps, mass flow without crop calibration, loss sensor gain, moisture drift, a
    header swap with the old width left in the monitor, trouble codes cleared at the dealer) each take a
    share `rate` of machine-days, distinct across defects; stuck sensors take a share of machine-day
    channels; out-of-range readings, duplicates and out-of-order frames take a share of frames. The header
    swap needs the machine register (`meta`)."""
    bad = set(rates) - set(DEFECTS)
    if bad:
        raise ValueError(f"unknown defects {bad}")
    code = {c: i for i, c in enumerate(CHANNEL_NAMES)}
    ts = frames.ts.to_numpy("datetime64[ns]").copy()
    mid = frames.machine_id.to_numpy(np.int64).copy()
    ch = pd.Categorical(frames.channel, categories=CHANNEL_NAMES).codes.astype(np.int16)
    val = frames.value.to_numpy(np.float64).copy()
    mdk = _day_key(mid, ts)
    ten = np.int64(600 * 10**9)
    wts = (ts.astype(np.int64) // ten * ten).astype("datetime64[ns]")
    keep = np.ones(len(ts), bool)
    rows: list = []

    def log(defect, m, k_day, w=pd.NaT, channel=None, n=1, detail=np.nan):
        rows.append({"defect": defect, "machine_id": int(m), "date": pd.Timestamp(np.datetime64(int(k_day), "D")),
                     "window_ts": pd.Timestamp(w) if not pd.isna(w) else pd.NaT, "channel": channel, "n": int(n),
                     "detail": float(detail)})

    md = np.unique(mdk)
    n_md = len(md)
    pool = list(rng.permutation(n_md))
    days_of = pd.Series(md // 100_000).value_counts()
    has_dtc = set(np.unique(mdk[ch == code["dtc"]]).tolist())

    def take(defect, eligible=lambda k: True, k=None):
        k = _n(rates.get(defect, 0.0), n_md) if k is None else k
        got = [i for i in pool if eligible(int(md[i]))][:k]
        for i in got:
            pool.remove(i)
        return [int(md[i]) for i in got]

    # --- value defects on whole machine-days
    for k in take("massflow_uncal"):
        f = rng.choice([0.75, 1.3])
        m = (mdk == k) & (ch == code["mass_flow"])
        val[m] *= f
        log("massflow_uncal", k // 100_000, k % 100_000, channel="mass_flow", n=m.sum(), detail=f)
    n_loss = _n(rates.get("loss_gain", 0.0), n_md)
    for c in LOSS:
        used: set = set()
        for k in take("loss_gain", lambda k: days_of[k // 100_000] >= 2 and k // 100_000 not in used, n_loss):
            used.add(k // 100_000)
            f = rng.choice([1.0 / 3.0, 3.0])
            m = (mdk == k) & (ch == code[c])
            val[m] *= f
            log("loss_gain", k // 100_000, k % 100_000, channel=c, n=m.sum(), detail=f)
    for k in take("moisture_drift"):
        slope = rng.uniform(0.8, 1.2)
        day_rows = mdk == k
        m = day_rows & (ch == code["grain_moisture"])
        val[m] += slope * (ts[m] - ts[day_rows].min()).astype("timedelta64[s]").astype(float) / 3600.0
        log("moisture_drift", k // 100_000, k % 100_000, channel="grain_moisture", n=m.sum(), detail=slope)
    swap = take("header_swap")
    if swap:
        if meta is None:
            raise ValueError("header_swap needs the machine register (meta)")
        reg = meta["machines"].set_index("machine_id")
        crop = meta["days"].assign(k=lambda d: _day_key(d.machine_id.to_numpy(), d.date.to_numpy("datetime64[ns]")))
        crop = crop.set_index("k").crop.astype(str)
        for k in swap:
            other = "width_corn_m" if crop[k] == "soy" else "width_soy_m"
            width = float(reg.loc[k // 100_000, other])
            m = (mdk == k) & (ch == code["header_width"])
            val[m] = width
            log("header_swap", k // 100_000, k % 100_000, channel="header_width", n=m.sum(), detail=width)
    # --- telemetry gaps: a block of one to three windows that arrive only in part
    for k in take("gap"):
        idx = np.flatnonzero(mdk == k)
        wins = np.unique(wts[idx])
        n_block = int(rng.integers(1, 4))
        s = int(rng.integers(0, max(len(wins) - n_block, 0) + 1))
        for w0 in wins[s:s + n_block]:
            length = rng.uniform(0.4, 0.9) * WINDOW_S
            a = w0 + np.timedelta64(int(rng.uniform(0.0, WINDOW_S - length) * 1e9), "ns")
            b = a + np.timedelta64(int(length * 1e9), "ns")
            hit = idx[(ts[idx] >= a) & (ts[idx] < b)]
            keep[hit] = False
            log("gap", k // 100_000, k % 100_000, w=w0, n=len(hit), detail=1.0 - length / WINDOW_S)
    # --- trouble codes cleared at the dealer: the stored history before the clear is gone
    extra = []
    for k in take("dtc_clear", lambda k: k in has_dtc):
        idx = np.flatnonzero(mdk == k)
        codes = idx[(ch[idx] == code["dtc"]) & keep[idx]]
        if not len(codes):
            continue
        t_first, t_last = ts[codes].min(), ts[idx].max()
        span = max((t_last - t_first) / np.timedelta64(1, "s"), 2.0)
        t_clear = t_first + np.timedelta64(int(rng.uniform(1.0, span) * 1e9), "ns")
        gone = codes[ts[codes] < t_clear]
        keep[gone] = False
        for w0, n in zip(*np.unique(wts[gone], return_counts=True)):
            log("dtc_clear", k // 100_000, k % 100_000, w=w0, channel="dtc", n=n)
        extra.append((t_clear, k // 100_000))
    if extra:
        t_new = np.array([e[0] for e in extra], "datetime64[ns]")
        m_new = np.array([e[1] for e in extra], np.int64)
        ts, mid = np.r_[ts, t_new], np.r_[mid, m_new]
        ch = np.r_[ch, np.full(len(extra), code["dtc_clear"], np.int16)]
        val, keep = np.r_[val, np.ones(len(extra))], np.r_[keep, np.ones(len(extra), bool)]
        mdk = _day_key(mid, ts)
        wts = (ts.astype(np.int64) // ten * ten).astype("datetime64[ns]")
    sel = np.flatnonzero(keep)
    ts, mid, ch, val, mdk, wts = ts[sel], mid[sel], ch[sel], val[sel], mdk[sel], wts[sel]
    # --- stuck sensors: a run of identical readings on a machine-day channel
    dyn = np.array([code[c] for c in DYNAMIC])
    gk = mdk * 64 + ch
    k_stuck = _n(rates.get("stuck", 0.0), n_md * len(DYNAMIC))
    if k_stuck:
        g, cnt = np.unique(gk[np.isin(ch, dyn)], return_counts=True)
        cands = g[cnt >= 300]
        for gsel in rng.choice(cands, size=min(k_stuck, len(cands)), replace=False):
            idx = np.flatnonzero(gk == gsel)
            idx = idx[np.argsort(ts[idx], kind="stable")]
            run = int(rng.integers(2 * STUCK_MIN, 8 * STUCK_MIN))
            s = int(rng.integers(0, len(idx) - run))
            r = idx[s:s + run]
            val[r] = val[r[0]]
            k = int(gsel // 64)
            log("stuck", k // 100_000, k % 100_000, w=wts[r[0]], channel=CHANNEL_NAMES[int(gsel % 64)], n=run,
                detail=(ts[r[-1]] - ts[r[0]]) / np.timedelta64(1, "s"))
    # --- frame-level faults

    def log_counts(defect, idx):
        if not len(idx):
            return
        t = pd.DataFrame({"m": mid[idx], "w": wts[idx]}).value_counts()
        for (m, w0), n in t.items():
            log(defect, m, np.datetime64(w0, "D").astype(np.int64), w=w0, n=n)

    sensor = np.flatnonzero(ch < len(CHANNELS))
    k = _n(rates.get("out_of_range", 0.0), len(sensor))
    if k:
        idx = rng.choice(sensor, size=k, replace=False)
        lo = np.array([c.lo for c in CHANNELS.values()])[ch[idx]]
        hi = np.array([c.hi for c in CHANNELS.values()])[ch[idx]]
        val[idx] = np.where(rng.random(k) < 0.5, hi * 10.0 + 1000.0, lo - 10.0 * np.abs(lo) - 1000.0)
        log_counts("out_of_range", idx)
    base = np.flatnonzero(ch <= code["dtc"])
    k = _n(rates.get("out_of_order", 0.0), len(base))
    late = np.sort(rng.choice(base, size=k, replace=False)) if k else np.array([], np.int64)
    log_counts("out_of_order", late)
    k = _n(rates.get("duplicate", 0.0), len(base))
    dup = rng.choice(base, size=k, replace=False) if k else np.array([], np.int64)
    log_counts("duplicate", dup)
    stay = np.ones(len(ts), bool)
    stay[late] = False
    order = np.r_[np.flatnonzero(stay), late, dup]
    out = pd.DataFrame({"ts": ts[order], "machine_id": mid[order].astype(np.int32),
                        "channel": pd.Categorical.from_codes(ch[order], categories=CHANNEL_NAMES),
                        "value": val[order].astype(np.float32)})
    log_df = pd.DataFrame(rows, columns=["defect", "machine_id", "date", "window_ts", "channel", "n", "detail"])
    return out, log_df
