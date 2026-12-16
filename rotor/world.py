"""World orchestrator: fleet, calendar, days, 10-minute windows, events.

Loop structure: one pass over calendar days (vectorised over machines), and inside each day one
pass over 10-minute slots (vectorised over the machines working that day). The slot loop is where
the operator reacts to the previous window's rotor pressure, so the decision at t depends on the
state the decision at t-1 produced.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import crop as C
from . import machine as M
from . import operator as O
from . import sensors as SN
from .rng import S, normal, uniform
from .weather import load_calendar, load_weather

ROOT = Path(__file__).resolve().parent.parent
CROPS = ("soy", "corn")
MUNIS = ("sorriso", "rio_verde", "cascavel", "cruz_alta")

HIDDEN_WINDOWS = ("straw_moisture", "green_stem", "skill", "capacity_eff", "ratio_eff", "load",
                  "loss_sc", "mog_ratio")
HIDDEN_MACHINES = ("management",)


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@dataclass
class WorldConfig:
    params: dict
    scenario: str = "a"
    weather_path: Path = ROOT / "public" / "weather_daily.csv"
    calendar_path: Path = ROOT / "configs" / "calendar.yaml"
    weather_overrides: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict, repr=False, compare=False)


def load_config(path: Path, scenario: str = "a") -> WorldConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if scenario not in raw["scenarios"]:
        raise KeyError(f"unknown scenario {scenario!r}")
    params = _merge(raw["base"], raw["scenarios"][scenario] or {})
    return WorldConfig(params=params, scenario=scenario)


@dataclass
class World:
    machines: pd.DataFrame
    windows: pd.DataFrame
    events: pd.DataFrame
    days: pd.DataFrame
    hidden: frozenset
    scenario: str = "a"
    seed: int = 0
    is_observed: bool = False

    def observed(self) -> "World":
        """The same world with every hidden column removed; estimators only ever see this."""
        def drop(df):
            return df.drop(columns=[c for c in df.columns if c in self.hidden])
        return World(drop(self.machines), drop(self.windows), drop(self.events), drop(self.days),
                     self.hidden, self.scenario, self.seed, True)


# ---------------------------------------------------------------- fleet and calendar

def _fleet(seed: int, n: int, P: dict) -> pd.DataFrame:
    lo, hi = P["group_size"]
    sizes, k = [], 0
    while sum(sizes) < n:
        u = uniform(seed, S.GROUP, k, 0)
        sizes.append(int(round(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))))
        k += 1
    sizes[-1] -= sum(sizes) - n
    if sizes[-1] <= 0:
        sizes.pop()
    group = np.repeat(np.arange(len(sizes)), sizes)[:n]
    gmuni = np.floor(uniform(seed, S.GROUP, np.arange(len(sizes)), 1) * 4).astype(int)
    gsize = np.asarray(sizes)
    ids = np.arange(n)
    share = np.cumsum(P["power_class"]["share"])
    pc = np.searchsorted(share, uniform(seed, S.MACHINE, ids, 0) * share[-1], side="right")
    pc = np.minimum(pc, len(share) - 1)
    axial = uniform(seed, S.MACHINE, ids, 1) < P["axial_share"]
    pcp = P["power_class"]
    return pd.DataFrame({
        "machine_id": ids,
        "group_id": group,
        "group_size": gsize[group],
        "muni": pd.Categorical([MUNIS[m] for m in gmuni[group]], categories=MUNIS),
        "power_class": pc + 1,
        "architecture": pd.Categorical(np.where(axial, "axial", "tangential"), categories=("axial", "tangential")),
        "cap_kgs": np.asarray(pcp["cap_kgs"])[pc],
        "width_soy_m": np.asarray(pcp["width_soy_m"])[pc],
        "width_corn_m": np.asarray(pcp["width_corn_m"])[pc],
        "management": normal(seed, S.GROUP, group, 2),
    })


def _season_of(dates: pd.DatetimeIndex) -> np.ndarray:
    y = dates.year - (dates.month < 7)
    return np.array([f"{a}/{(a + 1) % 100:02d}" for a in y])


def _segments(seed, machines, cal, dates, keep_day, P):
    """Crop code per machine-day (-1 none, 0 soy, 1 corn), with segment and window start days."""
    n, nd = len(machines), len(dates)
    crop_code = np.full((n, nd), -1, np.int8)
    seg0 = np.zeros((n, nd), np.int32)
    win0 = np.zeros((n, nd), np.int32)
    years = range(dates.min().year, dates.max().year + 1)
    lo, hi = P["segment_days"]
    for ci, cname in reversed(list(enumerate(CROPS))):           # soy written last: wins overlaps
        for muni in MUNIS:
            rows = np.flatnonzero(machines.muni.to_numpy() == muni)
            if not len(rows):
                continue
            for w_i, (a, b) in enumerate(cal[muni][cname]):
                for y in years:
                    ws, we = pd.Timestamp(f"{y}-{a}"), pd.Timestamp(f"{y}-{b}")
                    if we < ws:
                        we = pd.Timestamp(f"{y + 1}-{b}")
                    ws_off, we_off = (ws - dates[0]).days, (we - dates[0]).days
                    if we_off < 0 or ws_off >= nd:
                        continue
                    wlen = we_off - ws_off + 1
                    key = y * 10 + ci * 3 + w_i
                    seg = lo + uniform(seed, S.SEGMENT, rows, key, 0) * (hi - lo)
                    off = 0.7 * uniform(seed, S.SEGMENT, rows, key, 1) * np.maximum(wlen - seg, 0)
                    s0 = ws_off + off.astype(int)
                    e0 = np.minimum(s0 + seg.astype(int), we_off) + 1
                    for r, s, e in zip(rows, s0, e0):
                        a_, b_ = max(s, 0), min(e, nd)
                        if b_ <= a_:
                            continue
                        crop_code[r, a_:b_] = ci
                        seg0[r, a_:b_] = s
                        win0[r, a_:b_] = ws_off
    crop_code[:, ~keep_day] = -1
    return crop_code, seg0, win0


def _weather_arrays(cfg: WorldConfig):
    w = load_weather(cfg.weather_path)
    for d, vals in cfg.weather_overrides.items():
        for col, v in vals.items():
            w.loc[w.date == pd.Timestamp(d), col] = v
    w = w.sort_values(["muni", "date"])
    dates = pd.DatetimeIndex(sorted(w.date.unique()))
    arr = {c: np.vstack([w.loc[w.muni == m, c].to_numpy() for m in MUNIS])
           for c in ("tmax", "tmin", "rh", "rain_mm", "wind")}
    return dates, arr


def pressure_threshold(cfg: WorldConfig, quantile: float) -> dict:
    """Crop quantile of rotor pressure in a reference natural-course world (cached per config)."""
    key = ("pressure_q", round(quantile, 4))
    if key not in cfg.cache:
        ref = simulate(cfg, 20261216, None, n_machines=80, seasons=(cfg.params["seasons"][1],))
        cfg.cache[key] = ref.windows.groupby("crop", observed=True).rotor_pressure.quantile(quantile).to_dict()
    return cfg.cache[key]


# ---------------------------------------------------------------- simulation

def simulate(cfg: WorldConfig, seed: int, policy=None, n_machines: int | None = None,
             seasons: tuple[str, ...] | None = None) -> World:
    P = cfg.params
    n = int(n_machines or P["n_machines"])
    seasons = tuple(seasons or P["seasons"])
    machines = _fleet(seed, n, P)
    cal = load_calendar(cfg.calendar_path)
    dates, wx = _weather_arrays(cfg)
    season_lab = _season_of(dates)
    keep_day = np.isin(season_lab, seasons)
    crop_code, seg0, win0 = _segments(seed, machines, cal, dates, keep_day, P)

    pday, pop, pst, psn = P["day"], P["operator"], P["straw"], P["sensors"]
    muni_idx = machines.muni.cat.codes.to_numpy()
    group = machines.group_id.to_numpy()
    axial_all = (machines.architecture == "axial").to_numpy()
    cap_all = machines.cap_kgs.to_numpy()
    width_all = np.stack([machines.width_soy_m.to_numpy(), machines.width_corn_m.to_numpy()], axis=1)
    mid = machines.machine_id.to_numpy()
    crop_p = [P["crops"][c] for c in CROPS]
    rpm_rec = np.array([c["rpm_rec"] for c in crop_p])
    concave_rec = np.array([c["concave_rec"] for c in crop_p])
    fan_rec = np.array([c["fan_rec"] for c in crop_p])
    p_ref = np.array([c["p_ref"] for c in crop_p])

    # forecast of tomorrow's rain, per group and day
    rain_next = np.concatenate([wx["rain_mm"][:, 1:], wx["rain_mm"][:, -1:]], axis=1)

    n_slots = int(round((pday["last_slot_hour"] - pday["first_slot_hour"]) * 6))
    slot_hours = pday["first_slot_hour"] + np.arange(n_slots) / 6.0
    q_cache: dict = {}

    def thr_fn(crop_code_active):
        def f(q):
            if q not in q_cache:
                q_cache[q] = pressure_threshold(cfg, q)
            d = q_cache[q]
            return np.where(crop_code_active == 0, d.get("soy", np.inf), d.get("corn", np.inf))
        return f

    rec: dict[str, list] = {k: [] for k in (
        "machine_id", "operator_id", "d", "slot", "crop", "field_id", "throughput_target", "throughput",
        "ground_speed", "rotor_rpm", "concave_mm", "fan_rpm", "rotor_pressure", "belt_slip",
        "grain_moisture", "rain_forecast", "area_ha", "plug", "after_downtime", "straw_moisture",
        "green_stem", "skill", "capacity_eff", "ratio_eff", "load", "loss_sc", "mog_ratio",
        "yield_sc_ha", "days_into_window", "header_width", "rh_day", "tmax", "tmin", "rain_mm", "rain_prev", "wind")}
    ev: dict[str, list] = {k: [] for k in ("machine_id", "d", "slot", "kind", "downtime_h")}
    season_ids = {s: i for i, s in enumerate(P["seasons"])}

    # operators rotate within their group each season: operator_id = group * 1000 + seat
    op_of = {}
    for s_name, s_i in season_ids.items():
        key = uniform(seed, S.PERM, group, s_i, mid)
        order = np.lexsort((key, group))
        seat = np.empty(n, int)
        seat[order] = np.arange(n) - np.searchsorted(group[order], group[order])
        op_of[s_i] = group * 1000 + seat

    active_days = np.flatnonzero((crop_code >= 0).any(axis=0))
    for d in active_days:
        A = np.flatnonzero(crop_code[:, d] >= 0)
        mu = muni_idx[A]
        rain = wx["rain_mm"][mu, d]
        A = A[rain < pday["rain_stop_mm"]]
        if not len(A):
            continue
        mu = muni_idx[A]
        tmax, tmin, rh, rain, wind = (wx[k][mu, d] for k in ("tmax", "tmin", "rh", "rain_mm", "wind"))
        rain_prev = wx["rain_mm"][mu, d - 1] if d > 0 else np.zeros(len(A))
        cc = crop_code[A, d].astype(int)
        soy = cc == 0
        s_id = season_ids[season_lab[d]]
        operator_id = op_of[s_id][A]
        skill, thr_mult = O.operator_draws(seed, operator_id, pop)
        days_into = d - win0[A, d]
        field_idx = (d - seg0[A, d]) // P["field_days"]
        field_id = (mid[A].astype(np.int64) * 2000 + seg0[A, d]) * 20 + field_idx
        yld, mog = C.field_draws(seed, field_id, soy, P["crops"])
        gs = C.green_stem(seed, field_id, soy, days_into, P["green_stem"])
        straw_off = C.field_straw_offset(seed, field_id, pst["field_sd"]) + C.day_straw_noise(seed, mid[A], d, pst)
        fc_u = uniform(seed, S.FORECAST, group[A], d)
        wet_next = rain_next[mu, d] >= P["forecast"]["threshold_mm"]
        rain_fc = np.where(wet_next, fc_u < P["forecast"]["hit"], fc_u < P["forecast"]["false_alarm"]).astype(float)
        exp_straw = C.expected_straw(slot_hours[None, :], rh[:, None], tmax[:, None], tmin[:, None],
                                     rain_prev[:, None], rain[:, None], wind[:, None], pst)
        start, end, base = O.day_plan(seed, mid[A], d, skill, rain_fc, rain, exp_straw, slot_hours, pday, pop)
        if policy is not None:
            over = policy({"level": "day", "machine_id": mid[A], "crop": cc, "slot_hours": slot_hours,
                           "expected_straw": exp_straw, "rain_forecast": rain_fc, "start_hour": start,
                           "end_hour": end, "target_base": base})
            start = over.get("start_hour", start)
            end = over.get("end_hour", end)
        s_slot = np.ceil((start - pday["first_slot_hour"]) * 6 - 1e-9).astype(int).clip(0, n_slots)
        e_slot = np.floor((end - pday["first_slot_hour"]) * 6 + 1e-9).astype(int).clip(0, n_slots)
        rpm = (rpm_rec[cc] + pop["rpm_sd_season"] * normal(seed, S.RPM, mid[A], s_id, 0)
               + pop["rpm_sd_day"] * normal(seed, S.RPM, mid[A], d, 1))
        concave = concave_rec[cc] + pop["concave_sd"] * normal(seed, S.RPM, mid[A], s_id, 2)
        fan = fan_rec[cc] + pop["fan_sd"] * normal(seed, S.RPM, mid[A], s_id, 3)
        thr_abs = thr_mult * p_ref[cc] * (1.0 + pop["rain_thr"] * rain_fc)
        cap = cap_all[A]
        width = width_all[A, cc]
        axial = axial_all[A]
        u_prev = base.copy()
        p_prev = np.zeros(len(A))
        s_prev = np.zeros(len(A))
        load = np.zeros(len(A))
        down_until = np.zeros(len(A), int)
        after = np.zeros(len(A), bool)
        started = np.zeros(len(A), bool)
        thr_q = thr_fn(cc)
        for j in range(int(s_slot.min()), int(e_slot.max())):
            op = (j >= s_slot) & (j < e_slot) & (j >= down_until)
            if not op.any():
                continue
            i = np.flatnonzero(op)
            m = mid[A][i]
            hour = slot_hours[j]
            first = ~started[i]
            straw = exp_straw[i, j] + straw_off[i]
            dens = 1.0 + P["density_sd"] * normal(seed, S.WIN_DENSITY, m, d, j)
            noise = normal(seed, S.WIN_OPERATOR, m, d, j)
            u = O.natural_target(u_prev[i], base[i], p_prev[i], thr_abs[i], first, after[i], noise, pop)
            if policy is not None:
                over = policy({"level": "window", "machine_id": m, "crop": cc[i], "hour": hour,
                               "throughput_target_lag": u_prev[i], "rotor_pressure_lag": p_prev[i],
                               "belt_slip_lag": s_prev[i], "target_base": base[i], "first": first,
                               "natural": {"throughput_target": u}, "rain_forecast": rain_fc[i],
                               "pressure_threshold": lambda q, _i=i: thr_q(q)[_i]})
                u = np.asarray(over.get("throughput_target", u), float)
            speed = M.speed_for_target(u, cap[i], width[i], yld[i], mog[i], P["speed_kmh"])
            feed = M.mog_feed(speed, width[i], yld[i], mog[i], dens)
            cap_e = M.capacity_eff(cap[i], straw, gs[i], axial[i], P["capacity"])
            ratio = feed / cap_e
            ld = M.next_load(load[i], ratio, P["load"])
            pres = SN.rotor_pressure(ratio, ld, straw, p_ref[cc[i]], normal(seed, S.SENSOR, m, d, j * 4), psn)
            slip = SN.belt_slip(ratio, ld, normal(seed, S.SENSOR, m, d, j * 4 + 1), psn)
            gm = SN.grain_moisture(straw, soy[i], days_into[i], normal(seed, S.SENSOR, m, d, j * 4 + 2), psn)
            rdev = rpm[i] - rpm_rec[cc[i]]
            h = M.plug_hazard(feed / cap[i], ratio, ld, straw, gs[i], rdev, axial[i], skill[i], P["plug"],
                              pop["skill_direct_plug"])
            plug = uniform(seed, S.PLUG, m, d, j) < -np.expm1(-h)
            area = M.area_ha(speed, width[i], 1.0 / 6.0)
            loss = M.loss_pct(ratio, rdev, P["loss"]) / 100.0 * yld[i] * area
            for k, v in (("machine_id", m), ("operator_id", operator_id[i]), ("crop", cc[i]),
                         ("field_id", field_id[i]), ("throughput_target", u), ("throughput", feed),
                         ("ground_speed", speed), ("rotor_rpm", rpm[i]), ("concave_mm", concave[i]),
                         ("fan_rpm", fan[i]), ("rotor_pressure", pres), ("belt_slip", slip),
                         ("grain_moisture", gm), ("rain_forecast", rain_fc[i]), ("area_ha", area),
                         ("plug", plug), ("after_downtime", after[i]), ("straw_moisture", straw),
                         ("green_stem", gs[i]), ("skill", skill[i]), ("capacity_eff", cap_e),
                         ("ratio_eff", ratio), ("load", ld), ("loss_sc", loss), ("mog_ratio", mog[i]),
                         ("yield_sc_ha", yld[i]), ("days_into_window", days_into[i]),
                         ("header_width", width[i]), ("rh_day", rh[i]), ("tmax", tmax[i]),
                         ("tmin", tmin[i]), ("rain_mm", rain[i]), ("rain_prev", rain_prev[i]), ("wind", wind[i])):
                rec[k].append(v)
            rec["d"].append(np.full(len(i), d, np.int32))
            rec["slot"].append(np.full(len(i), j, np.int16))
            started[i] = True
            u_prev[i], p_prev[i], s_prev[i] = u, pres, slip
            load[i] = np.where(plug, 0.0, ld)
            after[i] = plug
            if plug.any():
                ip = i[plug]
                mp = m[plug]
                lo, hi = P["plug"]["downtime_min"]
                dt_h = (lo + uniform(seed, S.PLUG_DOWN, mp, d, j * 3) * (hi - lo)) / 60.0
                brk = uniform(seed, S.PLUG_DOWN, mp, d, j * 3 + 1) < P["plug"]["break_prob"]
                blo, bhi = P["plug"]["break_h"]
                dt_h = dt_h + brk * (blo + uniform(seed, S.PLUG_DOWN, mp, d, j * 3 + 2) * (bhi - blo))
                down_until[ip] = j + 1 + np.ceil(dt_h * 6 - 1e-9).astype(int)
                ev["machine_id"].append(mp)
                ev["d"].append(np.full(len(ip), d, np.int32))
                ev["slot"].append(np.full(len(ip), j, np.int16))
                ev["kind"].append(np.full(len(ip), "plug", object))
                ev["downtime_h"].append(dt_h)

    return _assemble(machines, rec, ev, dates, season_lab, slot_hours, cfg, seed)


def _cat(lst, dtype=None):
    if not lst:
        return np.array([], dtype=dtype or float)
    out = np.concatenate(lst)
    return out.astype(dtype) if dtype else out


def _assemble(machines, rec, ev, dates, season_lab, slot_hours, cfg, seed) -> World:
    d = _cat(rec["d"], np.int64)
    slot = _cat(rec["slot"], np.int64)
    day = dates.values[d] if len(d) else np.array([], "datetime64[ns]")
    ts = day + (slot_hours[slot] * 3600).astype("int64").astype("timedelta64[s]") if len(d) else day
    mid = _cat(rec["machine_id"], np.int64)
    mm = machines.set_index("machine_id")
    f32 = np.float32
    w = pd.DataFrame({
        "machine_id": mid.astype(np.int32),
        "operator_id": _cat(rec["operator_id"], np.int64).astype(np.int32),
        "group_id": mm.group_id.to_numpy()[mid].astype(np.int32),
        "season": pd.Categorical(season_lab[d], categories=sorted(set(season_lab))),
        "ts": pd.to_datetime(ts),
        "date": pd.to_datetime(day),
        "hour": slot_hours[slot].astype(f32),
        "crop": pd.Categorical(np.array(CROPS)[_cat(rec["crop"], np.int64)], categories=CROPS),
        "muni": pd.Categorical(mm.muni.to_numpy()[mid], categories=MUNIS),
        "field_id": _cat(rec["field_id"], np.int64),
        "power_class": mm.power_class.to_numpy()[mid].astype(np.int8),
        "architecture": pd.Categorical(mm.architecture.to_numpy()[mid], categories=("axial", "tangential")),
        "capacity": mm.cap_kgs.to_numpy()[mid].astype(f32),
        "header_width": _cat(rec["header_width"]).astype(f32),
        "yield_sc_ha": _cat(rec["yield_sc_ha"]).astype(f32),
        "days_into_window": _cat(rec["days_into_window"], np.int64).astype(np.int16),
        "rh_day": _cat(rec["rh_day"]).astype(f32),
        "tmax": _cat(rec["tmax"]).astype(f32),
        "tmin": _cat(rec["tmin"]).astype(f32),
        "rain_mm": _cat(rec["rain_mm"]).astype(f32),
        "rain_prev": _cat(rec["rain_prev"]).astype(f32),
        "wind": _cat(rec["wind"]).astype(f32),
        "throughput_target": _cat(rec["throughput_target"]).astype(f32),
        "throughput": _cat(rec["throughput"]).astype(f32),
        "ground_speed": _cat(rec["ground_speed"]).astype(f32),
        "rotor_rpm": _cat(rec["rotor_rpm"]).astype(f32),
        "concave_mm": _cat(rec["concave_mm"]).astype(f32),
        "fan_rpm": _cat(rec["fan_rpm"]).astype(f32),
        "auto_feed": np.zeros(len(d), np.int8),
        "rotor_pressure": _cat(rec["rotor_pressure"]).astype(f32),
        "belt_slip": _cat(rec["belt_slip"]).astype(f32),
        "grain_moisture": _cat(rec["grain_moisture"]).astype(f32),
        "rain_forecast": _cat(rec["rain_forecast"]).astype(np.int8),
        "after_downtime": _cat(rec["after_downtime"], bool).astype(np.int8),
        "area_ha": _cat(rec["area_ha"]).astype(f32),
        "plug": _cat(rec["plug"], bool).astype(np.int8),
        "straw_moisture": _cat(rec["straw_moisture"]).astype(f32),
        "green_stem": _cat(rec["green_stem"]).astype(f32),
        "skill": _cat(rec["skill"]).astype(f32),
        "capacity_eff": _cat(rec["capacity_eff"]).astype(f32),
        "ratio_eff": _cat(rec["ratio_eff"]).astype(f32),
        "load": _cat(rec["load"]).astype(f32),
        "loss_sc": _cat(rec["loss_sc"]).astype(f32),
        "mog_ratio": _cat(rec["mog_ratio"]).astype(f32),
    })
    w = w.sort_values(["machine_id", "ts"], kind="stable").reset_index(drop=True)
    w["throughput_ratio"] = (w.throughput / w.capacity).astype(f32)

    ed = _cat(ev["d"], np.int64)
    eslot = _cat(ev["slot"], np.int64)
    eday = dates.values[ed] if len(ed) else np.array([], "datetime64[ns]")
    events = pd.DataFrame({
        "machine_id": _cat(ev["machine_id"], np.int64).astype(np.int32),
        "ts": pd.to_datetime(eday + (slot_hours[eslot] * 3600).astype("int64").astype("timedelta64[s]")
                             if len(ed) else eday),
        "kind": _cat(ev["kind"], object).astype(str) if len(ed) else np.array([], str),
        "downtime_h": _cat(ev["downtime_h"]).astype(np.float64),
        "repaired_to": np.full(len(ed), np.nan),
    }).sort_values(["machine_id", "ts"], kind="stable").reset_index(drop=True)

    days = (w.groupby(["machine_id", "date", "crop"], observed=True)
             .agg(operating_h=("plug", lambda s: len(s) / 6.0), area_ha=("area_ha", "sum"),
                  loss_sc=("loss_sc", "sum"), plugs=("plug", "sum"), yield_sc_ha=("yield_sc_ha", "mean"))
             .reset_index())
    if len(events):
        dt = events.assign(date=events.ts.dt.normalize()).groupby(["machine_id", "date"]).downtime_h.sum()
        days = days.merge(dt.rename("downtime_h").reset_index(), on=["machine_id", "date"], how="left")
    else:
        days["downtime_h"] = 0.0
    days["downtime_h"] = days.downtime_h.fillna(0.0)
    hidden = frozenset(HIDDEN_WINDOWS + HIDDEN_MACHINES + ("loss_sc",))
    return World(machines, w, events, days, hidden, cfg.scenario, seed)
