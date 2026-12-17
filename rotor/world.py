"""World orchestrator: fleet, calendar, days, 10-minute windows, events.

Loop structure: one pass over calendar days (vectorised over machines), and inside each day one
pass over 10-minute slots (vectorised over the machines working that day). The slot loop is where
the operator reacts to the previous window's rotor pressure, so the decision at t depends on the
state the decision at t-1 produced. Wear moves once a day; the off-season review and the decision to
sell a machine happen between seasons.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, gammaincinv

from . import crop as C
from . import machine as M
from . import operator as O
from . import sensors as SN
from scipy.special import ndtri

from .rng import S, normal, uniform
from .weather import load_calendar, load_weather

ROOT = Path(__file__).resolve().parent.parent
CROPS = ("soy", "corn")
MUNIS = ("sorriso", "rio_verde", "cascavel", "cruz_alta")
WEAR_COLS = tuple(f"wear_{c}" for c in M.COMPONENTS)

HAZARD_COLS = ("haz_plug",) + tuple(f"haz_{k}" for k in M.FAILURES)   # true expected events per window
HIDDEN_WINDOWS = ("straw_moisture", "green_stem", "skill", "capacity_eff", "ratio_eff", "load",
                  "loss_sc", "mog_ratio", "stones", "grain_damage", "clog", "telemetry_gap") + HAZARD_COLS
HIDDEN_MACHINES = ("management",)
HIDDEN_EVENTS = ("repaired_to", "wear_before")
HIDDEN_DAYS = WEAR_COLS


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
        """What a fleet data team receives. Windows lost to telemetry gaps never arrive, and neither do the
        plugs inside them (failures still reach the service records); every hidden column is removed."""
        w, ev, days = self.windows, self.events, self.days
        if "telemetry_gap" in w.columns:
            gap = w.telemetry_gap.to_numpy() == 1
            lost = w.loc[gap & (w.plug.to_numpy() == 1), ["machine_id", "ts"]].assign(_lost=True)
            ev = ev.merge(lost, on=["machine_id", "ts"], how="left")
            ev = ev[~((ev.kind == "plug") & ev._lost.eq(True))].drop(columns="_lost").reset_index(drop=True)
            w = w[~gap].reset_index(drop=True)
            seen = (ev[ev.kind == "plug"].assign(date=lambda e: e.ts.dt.normalize())
                    .groupby(["machine_id", "date"]).size().rename("plugs_seen").reset_index())
            days = days.merge(seen, on=["machine_id", "date"], how="left")
            days["plugs"] = days.pop("plugs_seen").fillna(0).astype(days.plugs.dtype)

        def drop(df):
            return df.drop(columns=[c for c in df.columns if c in self.hidden])
        return World(drop(self.machines), drop(w), drop(ev), drop(days), self.hidden, self.scenario, self.seed, True)


# ---------------------------------------------------------------- fleet and calendar

def _fleet(seed: int, n: int, P: dict) -> pd.DataFrame:
    """Machines with their group. The dealer's distance moves the group type (and, through it, the hidden
    management); the dealer's off-season technician shortage moves only the review choice."""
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
    gid = np.arange(len(sizes))
    gmuni = np.floor(uniform(seed, S.GROUP, gid, 1) * 4).astype(int)
    gsize = np.asarray(sizes)

    pdl, pgt, pmg = P["dealer"], P["group_type"], P["management"]
    dealer_km = pdl["km_median"] * np.exp(pdl["km_logsd"] * normal(seed, S.GROUP, gid, 3))
    z = (pgt["a0"] + pgt["a_size"] * np.log(gsize / 10.0)
         + pgt["a_km"] * np.log(dealer_km / pdl["km_median"]) / pdl["km_logsd"]
         + pgt["sd"] * normal(seed, S.GROUP, gid, 4))
    corporate = z > 0
    management = pmg["z_coef"] * z + pmg["sd"] * normal(seed, S.GROUP, gid, 2)
    shortage = uniform(seed, S.REVIEW, gid, 0) < pdl["shortage_rate"]

    ids = np.arange(n)
    share = np.cumsum(P["power_class"]["share"])
    pc = np.searchsorted(share, uniform(seed, S.MACHINE, ids, 0) * share[-1], side="right")
    pc = np.minimum(pc, len(share) - 1)
    axial = uniform(seed, S.MACHINE, ids, 1) < P["axial_share"]
    pcp, prv, pau = P["power_class"], P["review"], P["automation"]
    p_full = expit(prv["r0"] + prv["r_mgmt"] * management[group] - prv["r_shortage"] * shortage[group])
    p_auto = expit(pau["a0"] + pau["a_size"] * np.log(gsize[group] / 10.0) + pau["a_corp"] * corporate[group])
    return pd.DataFrame({
        "machine_id": ids,
        "group_id": group,
        "group_size": gsize[group],
        "group_type": pd.Categorical(np.where(corporate[group], "corporate", "family"),
                                     categories=("family", "corporate")),
        "muni": pd.Categorical([MUNIS[m] for m in gmuni[group]], categories=MUNIS),
        "power_class": pc + 1,
        "architecture": pd.Categorical(np.where(axial, "axial", "tangential"), categories=("axial", "tangential")),
        "cap_kgs": np.asarray(pcp["cap_kgs"])[pc],
        "width_soy_m": np.asarray(pcp["width_soy_m"])[pc],
        "width_corn_m": np.asarray(pcp["width_corn_m"])[pc],
        "auto_feed_capable": (uniform(seed, S.AUTO, ids, 0, 1) < p_auto).astype(np.int8),
        "review_full": (uniform(seed, S.REVIEW, ids, 1) < p_full).astype(np.int8),
        "dealer_shortage": shortage[group].astype(np.int8),
        "dealer_km": dealer_km[group],
        "left_fleet_ts": pd.Series(pd.NaT, index=ids, dtype="datetime64[ns]"),
        "management": management[group],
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

F32 = ("throughput_target", "throughput", "ground_speed", "rotor_rpm", "concave_mm", "fan_rpm", "rotor_pressure",
       "belt_slip", "grain_moisture", "area_ha", "straw_moisture", "green_stem", "skill", "capacity_eff",
       "ratio_eff", "load", "loss_sc", "mog_ratio", "yield_sc_ha", "header_width", "rh_day", "tmax", "tmin",
       "rain_mm", "rain_prev", "wind", "field_km", "grain_damage", "clog") + tuple(
           c for c in SN.CHANNELS if c != "dtc") + HAZARD_COLS
I8 = ("rain_forecast", "plug", "after_downtime", "auto_feed", "stones", "telemetry_gap")
# Per-window draws, one hash call per slot: the first N_NORMAL columns become standard normals.
SLOT_COLS = ("density", "operator", "pressure", "slip", "grain_moisture") + SN.CHANNELS + (
    "plug",) + tuple(f"fail_{k}" for k in M.FAILURES)
N_NORMAL = 5 + len(SN.CHANNELS)
AGG = ("ratio_eff", "rpm_dev", "speed", "engine_load", "tailings", "hot", "soy", "low_stony")


def _initial_wear(seed, mid, management, pw):
    u = np.clip(uniform(seed, S.WEAR, mid[:, None], 0, 100 + np.arange(len(M.COMPONENTS))[None, :]), 1e-12, 1 - 1e-12)
    return gammaincinv(pw["init_shape"], u) * pw["init_scale"] * np.exp(-pw["init_mgmt"] * management)[:, None]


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
    pw, pf, pcl, ptl, pau, pfl = P["wear"], P["failure"], P["clog"], P["telemetry"], P["automation"], P["fields"]
    muni_idx = machines.muni.cat.codes.to_numpy()
    group = machines.group_id.to_numpy()
    gsize = machines.group_size.to_numpy()
    axial_all = (machines.architecture == "axial").to_numpy()
    cap_all = machines.cap_kgs.to_numpy()
    width_all = np.stack([machines.width_soy_m.to_numpy(), machines.width_corn_m.to_numpy()], axis=1)
    mid = machines.machine_id.to_numpy()
    mgmt = machines.management.to_numpy()
    dealer_km = machines.dealer_km.to_numpy()
    capable = machines.auto_feed_capable.to_numpy().astype(bool)
    fuel_scale = np.asarray(psn["fuel_per_load"])[machines.power_class.to_numpy() - 1]
    crop_p = [P["crops"][c] for c in CROPS]
    rpm_rec = np.array([c["rpm_rec"] for c in crop_p])
    concave_rec = np.array([c["concave_rec"] for c in crop_p])
    fan_rec = np.array([c["fan_rec"] for c in crop_p])
    p_ref = np.array([c["p_ref"] for c in crop_p])
    dry_ref = np.array([psn["dry_ref_soy"], psn["dry_ref_corn"]])
    kinds = ("plug",) + tuple(M.FAILURES)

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

    rec: dict[str, list] = {k: [] for k in ("machine_id", "operator_id", "d", "slot", "crop", "field_id",
                                            "days_into_window", "dtc") + F32 + I8}
    ev: dict[str, list] = {k: [] for k in ("machine_id", "d", "slot", "kind", "downtime_h", "repaired_to",
                                           "wear_before")}
    dayrec: dict[str, list] = {k: [] for k in ("machine_id", "d", "blow_count", "wear")}
    season_ids = {s: i for i, s in enumerate(P["seasons"])}

    # operators rotate within their group each season: operator_id = group * 1000 + seat
    op_of = {}
    for s_name, s_i in season_ids.items():
        key = uniform(seed, S.PERM, group, s_i, mid)
        order = np.lexsort((key, group))
        seat = np.empty(n, int)
        seat[order] = np.arange(n) - np.searchsorted(group[order], group[order])
        op_of[s_i] = group * 1000 + seat

    wear = _initial_wear(seed, mid, mgmt, pw)
    review_full = machines.review_full.to_numpy().astype(bool)
    gone = np.zeros(n, bool)
    left_ts = np.full(n, np.datetime64("NaT", "ns"))
    fails_season = np.zeros(n)
    down_abs = np.full(n, -np.inf)
    cur_season = None

    def season_start(s_name):
        nonlocal review_full, cur_season
        s_i = season_ids[s_name]
        if cur_season is not None and P["exit"]["enabled"]:
            px = P["exit"]
            p_exit = expit(px["x0"] + px["x_wear"] * (wear.mean(axis=1) - 0.5) + px["x_fail"] * fails_season)
            leave = ~gone & (uniform(seed, S.EXIT, mid, s_i) < p_exit)
            gone[leave] = True
            left_ts[leave] = dates.values[int(np.argmax(season_lab == s_name))]
        if policy is not None:
            over = policy({"level": "season", "machine_id": mid, "review_full": review_full.copy()})
            review_full = np.asarray(over.get("review_full", review_full), bool)
        prv = P["review"]
        u = uniform(seed, S.REVIEW, mid[:, None], s_i, 10 + np.arange(len(M.COMPONENTS))[None, :])
        lo_f, hi_f = prv["full_keep"]
        lo_p, hi_p = prv["partial_keep"]
        keep = np.where(review_full[:, None], lo_f + u * (hi_f - lo_f), lo_p + u * (hi_p - lo_p))
        wear[:] = wear * keep
        fails_season[:] = 0.0
        cur_season = s_name

    active_days = np.flatnonzero((crop_code >= 0).any(axis=0))
    for d in active_days:
        if season_lab[d] != cur_season:
            season_start(season_lab[d])
        A = np.flatnonzero((crop_code[:, d] >= 0) & ~gone)
        mu = muni_idx[A]
        rain = wx["rain_mm"][mu, d]
        A = A[rain < pday["rain_stop_mm"]]
        if not len(A):
            continue
        mu = muni_idx[A]
        mA = mid[A]
        tmax, tmin, rh, rain, wind = (wx[k][mu, d] for k in ("tmax", "tmin", "rh", "rain_mm", "wind"))
        rain_prev = wx["rain_mm"][mu, d - 1] if d > 0 else np.zeros(len(A))
        cc = crop_code[A, d].astype(int)
        soy = cc == 0
        s_id = season_ids[season_lab[d]]
        operator_id = op_of[s_id][A]
        skill, thr_mult = O.operator_draws(seed, operator_id, pop)
        days_into = d - win0[A, d]
        field_idx = (d - seg0[A, d]) // P["field_days"]
        field_id = (mA.astype(np.int64) * 2000 + seg0[A, d]) * 20 + field_idx
        yld, mog = C.field_draws(seed, field_id, soy, P["crops"])
        gs = C.green_stem(seed, field_id, soy, days_into, P["green_stem"])
        straw_off = C.field_straw_offset(seed, field_id, pst["field_sd"]) + C.day_straw_noise(seed, mA, d, pst)
        field_km = ((pfl["km_base"] + pfl["km_per_machine"] * gsize[A])
                    * np.exp(pfl["km_logsd"] * normal(seed, S.FIELD, field_id, 5)))
        stones = uniform(seed, S.FIELD, field_id, 6) < pfl["stones_p"]
        fc_u = uniform(seed, S.FORECAST, group[A], d)
        wet_next = rain_next[mu, d] >= P["forecast"]["threshold_mm"]
        rain_fc = np.where(wet_next, fc_u < P["forecast"]["hit"], fc_u < P["forecast"]["false_alarm"]).astype(float)
        exp_straw = C.expected_straw(slot_hours[None, :], rh[:, None], tmax[:, None], tmin[:, None],
                                     rain_prev[:, None], rain[:, None], wind[:, None], pst)
        start, end, base = O.day_plan(seed, mA, d, skill, rain_fc, rain, exp_straw, slot_hours, pday, pop)
        blow_h, header_cm, auto, sieve = O.day_settings(seed, mA, d, s_id, skill, mgmt[A], soy, rain_fc,
                                                        capable[A], pop)
        rpm = (rpm_rec[cc] + pop["rpm_sd_season"] * normal(seed, S.RPM, mA, s_id, 0)
               + pop["rpm_sd_day"] * normal(seed, S.RPM, mA, d, 1))
        if policy is not None:
            over = policy({"level": "day", "machine_id": mA, "crop": cc, "slot_hours": slot_hours,
                           "expected_straw": exp_straw, "rain_forecast": rain_fc, "start_hour": start,
                           "end_hour": end, "target_base": base, "blow_every_h": blow_h, "auto_feed": auto,
                           "auto_feed_capable": capable[A], "rotor_rpm_offset": rpm - rpm_rec[cc],
                           "days_into_window": days_into, "axial": axial_all[A],
                           "power_class": machines.power_class.to_numpy()[A]})
            start = over.get("start_hour", start)
            end = over.get("end_hour", end)
            blow_h = np.asarray(over.get("blow_every_h", blow_h), float)
            auto = np.asarray(over.get("auto_feed", auto), bool)
            if "rotor_rpm_offset" in over:
                rpm = rpm_rec[cc] + np.asarray(over["rotor_rpm_offset"], float)
        s_slot = np.ceil((start - pday["first_slot_hour"]) * 6 - 1e-9).astype(int).clip(0, n_slots)
        e_slot = np.floor((end - pday["first_slot_hour"]) * 6 + 1e-9).astype(int).clip(0, n_slots)
        concave = concave_rec[cc] + pop["concave_sd"] * normal(seed, S.RPM, mA, s_id, 2)
        fan = fan_rec[cc] + pop["fan_sd"] * normal(seed, S.RPM, mA, s_id, 3)
        thr_abs = thr_mult * p_ref[cc] * (1.0 + pop["rain_thr"] * rain_fc)
        setpoint = pau["setpoint"] + pau["rain_setpoint"] * rain_fc
        cap = cap_all[A]
        width = width_all[A, cc]
        axial = axial_all[A]
        day0 = d * 24.0 + pday["first_slot_hour"]
        down_until = np.ceil((down_abs[A] - day0) * 6 - 1e-9).clip(0, 10 ** 6).astype(int)
        u_prev = base.copy()
        p_prev = np.zeros(len(A))
        s_prev = np.zeros(len(A))
        load = np.zeros(len(A))
        clog = np.zeros(len(A))
        since_blow = np.zeros(len(A))
        blows = np.zeros(len(A), int)
        n_ops = np.zeros(len(A))
        agg = {k: np.zeros(len(A)) for k in AGG}
        after = np.zeros(len(A), bool)
        started = np.zeros(len(A), bool)
        thr_q = thr_fn(cc)
        for j in range(int(s_slot.min()), int(e_slot.max())):
            op = (j >= s_slot) & (j < e_slot) & (j >= down_until)
            if not op.any():
                continue
            blowing = op & (since_blow >= blow_h)
            if blowing.any():
                clog[blowing], since_blow[blowing] = 0.0, 0.0
                blows[blowing] += 1
                op &= ~blowing
                if not op.any():
                    continue
            i = np.flatnonzero(op)
            m = mA[i]
            Ai = A[i]
            hour = slot_hours[j]
            first = ~started[i]
            straw = exp_straw[i, j] + straw_off[i]
            draw = uniform(seed, S.SLOT, m[:, None], d, j * 64 + np.arange(len(SLOT_COLS))[None, :])
            z = ndtri(draw[:, :N_NORMAL])
            dens = 1.0 + P["density_sd"] * z[:, 0]
            noise = z[:, 1]
            u = O.natural_target(u_prev[i], base[i], p_prev[i], thr_abs[i], first, after[i], noise, pop)
            u_policy = None
            if policy is not None:
                over = policy({"level": "window", "machine_id": m, "crop": cc[i], "hour": hour,
                               "throughput_target_lag": u_prev[i], "rotor_pressure_lag": p_prev[i],
                               "belt_slip_lag": s_prev[i], "target_base": base[i], "first": first,
                               "natural": {"throughput_target": u}, "rain_forecast": rain_fc[i],
                               "auto_feed": auto[i], "pressure_threshold": lambda q, _i=i: thr_q(q)[_i]})
                if "throughput_target" in over:
                    u_policy = np.asarray(over["throughput_target"], float)
                    u = u_policy
            cap_e = M.capacity_eff(cap[i], straw, gs[i], axial[i], P["capacity"])
            au = auto[i]
            if au.any():
                # the controller holds feed at its setpoint share of the capacity it reads off the rotor load
                u_auto = setpoint[i] * cap_e / cap[i]
                u = np.where(au, u_auto if u_policy is None else np.minimum(u_policy, u_auto), u)
                dens = np.where(au, 1.0 + pau["damp"] * (dens - 1.0), dens)
            speed = M.speed_for_target(u, cap[i], width[i], yld[i], mog[i], P["speed_kmh"])
            feed = M.mog_feed(speed, width[i], yld[i], mog[i], dens)
            ratio = feed / cap_e
            ratio_nom = feed / cap[i]
            ld = M.next_load(load[i], ratio, P["load"])
            w_now = wear[Ai]
            pres = SN.rotor_pressure(ratio, ld, straw, p_ref[cc[i]], z[:, 2], psn,
                                     concave_wear=w_now[:, 5])
            slip = SN.belt_slip(ratio, ld, z[:, 3], psn, belt_wear=w_now[:, 0])
            gm_true = SN.grain_moisture(straw, soy[i], days_into[i], 0.0, psn)
            gm = gm_true + psn["grain_moist_sd"] * z[:, 4]
            rdev = rpm[i] - rpm_rec[cc[i]]
            temp_h = SN.hourly_temp(tmax[i], tmin[i], hour)
            rh_h = C.hourly_rh(rh[i], tmax[i], tmin[i], hour, pst)
            dry_air = np.clip((pcl["rh_ref"] - rh_h) / pcl["rh_span"], 0.0, 1.0)
            clog[i] = np.minimum(clog[i] + pcl["rate"] * np.where(soy[i], 1.0, pcl["corn_factor"])
                                 * (pcl["floor"] + dry_air) * (0.5 + ratio_nom), 100.0)
            dryness = np.clip((dry_ref[cc[i]] - gm_true) / psn["dry_span"], 0.0, 1.0)
            tail, dmg = SN.tailings_and_damage(ratio, w_now[:, 5], dryness, rdev, psn)
            loss_pct = M.loss_pct(ratio, rdev, P["loss"])
            state = {"ratio_nom": ratio_nom, "speed": speed, "wear_dpf": w_now[:, 6], "temp_h": temp_h,
                     "clog": clog[i], "wear_engine": w_now[:, 2], "fuel_scale": fuel_scale[Ai], "sieve_set": sieve[i],
                     "tailings": tail, "loss_rotor_pct": loss_pct - P["loss"]["base_pct"],
                     "loss_shoe_pct": np.full(len(i), P["loss"]["base_pct"]),
                     "grain_kgs": speed / 3.6 * width[i] * yld[i] * 60.0 / 10_000.0, "header_cm": header_cm[i],
                     "wear_hydro": w_now[:, 4]}
            ch = SN.channels(state, z[:, 5:N_NORMAL], psn)
            h_plug = M.plug_hazard(ratio_nom, ratio, ld, straw, gs[i], rdev, axial[i], skill[i], P["plug"],
                                   pop["skill_direct_plug"], concave_wear=w_now[:, 5],
                                   concave_dev=concave[i] - concave_rec[cc[i]])
            haz = M.failure_hazards(w_now, clog[i], temp_h, rh_h, ch["engine_load"], rdev, header_cm[i], stones[i],
                                    speed, ratio, tail, pf)
            H = np.column_stack([h_plug] + [haz[k] for k in M.FAILURES])
            U = draw[:, N_NORMAL:]
            with np.errstate(divide="ignore", invalid="ignore"):
                T = np.nan_to_num(-np.log1p(-U) / H, nan=np.inf)   # time to each event, in windows
            k_first = np.argmin(T, axis=1)
            hit = T[np.arange(len(i)), k_first] < 1.0
            plug = hit & (k_first == 0)
            fail = hit & (k_first > 0)
            area = M.area_ha(speed, width[i], 1.0 / 6.0)
            loss = loss_pct / 100.0 * yld[i] * area
            block = int((hour - pday["first_slot_hour"]) // ptl["block_h"])
            p_gap = np.minimum(ptl["g0"] * np.exp(ptl["g_km"] * field_km[i])
                               * (1.0 + ptl["g_wet"] * np.maximum(straw - 18.0, 0.0)), ptl["max_p"])
            gap = uniform(seed, S.CONNECT, m, d, block) < p_gap
            vals = {"machine_id": m, "operator_id": operator_id[i], "crop": cc[i], "field_id": field_id[i],
                    "days_into_window": days_into[i], "throughput_target": u, "throughput": feed,
                    "ground_speed": speed, "rotor_rpm": rpm[i], "concave_mm": concave[i], "fan_rpm": fan[i],
                    "rotor_pressure": pres, "belt_slip": slip, "grain_moisture": gm, "rain_forecast": rain_fc[i],
                    "area_ha": area, "plug": plug, "after_downtime": after[i], "auto_feed": au,
                    "straw_moisture": straw, "green_stem": gs[i], "skill": skill[i], "capacity_eff": cap_e,
                    "ratio_eff": ratio, "load": ld, "loss_sc": loss, "mog_ratio": mog[i], "yield_sc_ha": yld[i],
                    "header_width": width[i], "rh_day": rh[i], "tmax": tmax[i], "tmin": tmin[i], "rain_mm": rain[i],
                    "rain_prev": rain_prev[i], "wind": wind[i], "field_km": field_km[i], "stones": stones[i],
                    "grain_damage": dmg, "clog": clog[i], "telemetry_gap": gap, "haz_plug": h_plug,
                    **{f"haz_{k}": haz[k] for k in M.FAILURES}, **ch}
            for k, v in vals.items():
                rec[k].append(np.asarray(v, np.float32) if k in F32 else v)
            rec["d"].append(np.full(len(i), d, np.int32))
            rec["slot"].append(np.full(len(i), j, np.int16))

            n_ops[i] += 1
            for k, v in (("ratio_eff", ratio), ("rpm_dev", rdev), ("speed", speed),
                         ("engine_load", ch["engine_load"]), ("tailings", tail),
                         ("hot", np.maximum(temp_h - pf["hot_ref_c"], 0.0)), ("soy", soy[i]),
                         ("low_stony", (header_cm[i] < pf["knife_low_cm"]) & stones[i])):
                agg[k][i] += v
            since_blow[i] += 1.0 / 6.0
            started[i] = True
            u_prev[i], p_prev[i], s_prev[i] = u, pres, slip
            stop = plug | fail
            load[i] = np.where(stop, 0.0, ld)
            after[i] = stop
            if plug.any():
                ip, mp = i[plug], m[plug]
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
                ev["repaired_to"].append(np.full(len(ip), np.nan))
                ev["wear_before"].append(np.full(len(ip), np.nan))
            if fail.any():
                iF, mF, aF = i[fail], m[fail], A[i[fail]]
                kind = np.array(kinds, object)[k_first[fail]]
                lohi = np.array([pf["downtime_h"][k] for k in kind])
                uF = uniform(seed, S.FAIL_DOWN, mF, d, j)
                dt_h = (lohi[:, 0] + uF * (lohi[:, 1] - lohi[:, 0])) * (1.0 + pf["dealer_km_coef"] * dealer_km[aF])
                comp = np.array([-1 if M.FAILURES[k] is None else M.FAILURES[k] for k in kind])
                has = comp >= 0
                before = np.full(len(iF), np.nan)
                after_w = np.full(len(iF), np.nan)
                before[has] = wear[aF[has], comp[has]]
                f = M.repair_factor(uniform(seed, S.REPAIR, mF, d, j), mgmt[aF], pf)
                after_w[has] = before[has] * f[has]
                wear[aF[has], comp[has]] = after_w[has]
                clog[iF[~has]] = 0.0
                fails_season[aF] += 1
                down_until[iF] = j + 1 + np.ceil(dt_h * 6 - 1e-9).astype(int)
                ev["machine_id"].append(mF)
                ev["d"].append(np.full(len(iF), d, np.int32))
                ev["slot"].append(np.full(len(iF), j, np.int16))
                ev["kind"].append(kind)
                ev["downtime_h"].append(dt_h)
                ev["repaired_to"].append(after_w)
                ev["wear_before"].append(before)

        down_abs[A] = np.maximum(down_abs[A], day0 + down_until / 6.0)
        worked = n_ops > 0
        if worked.any():
            wk = np.flatnonzero(worked)
            hours = n_ops[wk] / 6.0
            means = {k: v[wk] / n_ops[wk] for k, v in agg.items()}
            inc = M.wear_increment(seed, mA[wk], d, hours, M.wear_intensity(means, pw), mgmt[A[wk]], pw)
            wear[A[wk]] += inc
            dayrec["machine_id"].append(mA[wk])
            dayrec["d"].append(np.full(len(wk), d, np.int32))
            dayrec["blow_count"].append(blows[wk])
            dayrec["wear"].append(wear[A[wk]].copy())

    machines = machines.copy()
    machines["review_full"] = review_full.astype(np.int8)
    machines["left_fleet_ts"] = pd.to_datetime(left_ts)
    return _assemble(machines, rec, ev, dayrec, dates, season_lab, slot_hours, cfg, seed)


def _cat(lst, dtype=None):
    if not lst:
        return np.array([], dtype=dtype or float)
    out = np.concatenate(lst)
    return out.astype(dtype) if dtype else out


def _ts(dates, d, slot, slot_hours):
    day = dates.values[d] if len(d) else np.array([], "datetime64[ns]")
    if not len(d):
        return day, day
    return day, day + np.rint(slot_hours[slot] * 3600).astype("int64").astype("timedelta64[s]")


def _assemble(machines, rec, ev, dayrec, dates, season_lab, slot_hours, cfg, seed) -> World:
    d = _cat(rec["d"], np.int64)
    slot = _cat(rec["slot"], np.int64)
    day, ts = _ts(dates, d, slot, slot_hours)
    mid = _cat(rec["machine_id"], np.int64)
    mm = machines.set_index("machine_id")
    f32 = np.float32
    cols = {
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
        "days_into_window": _cat(rec["days_into_window"], np.int64).astype(np.int16),
        "dtc": _cat(rec["dtc"], np.int64).astype(np.int16),
    }
    for k in F32:
        cols[k] = _cat(rec[k], f32).astype(f32)
    for k in I8:
        cols[k] = _cat(rec[k], np.float64).astype(np.int8)
    w = pd.DataFrame(cols)
    w = w.sort_values(["machine_id", "ts"], kind="stable").reset_index(drop=True)
    w["throughput_ratio"] = (w.throughput / w.capacity).astype(f32)

    ed = _cat(ev["d"], np.int64)
    _, ets = _ts(dates, ed, _cat(ev["slot"], np.int64), slot_hours)
    events = pd.DataFrame({
        "machine_id": _cat(ev["machine_id"], np.int64).astype(np.int32),
        "ts": pd.to_datetime(ets),
        "kind": _cat(ev["kind"], object).astype(str) if len(ed) else np.array([], str),
        "downtime_h": _cat(ev["downtime_h"]).astype(np.float64),
        "repaired_to": _cat(ev["repaired_to"]).astype(np.float64),
        "wear_before": _cat(ev["wear_before"]).astype(np.float64),
    }).sort_values(["machine_id", "ts"], kind="stable").reset_index(drop=True)

    days = (w.groupby(["machine_id", "date", "crop"], observed=True)
             .agg(operating_h=("plug", lambda s: len(s) / 6.0), area_ha=("area_ha", "sum"),
                  loss_sc=("loss_sc", "sum"), plugs=("plug", "sum"), yield_sc_ha=("yield_sc_ha", "mean"))
             .reset_index())
    dd = _cat(dayrec["d"], np.int64)
    wear = np.concatenate(dayrec["wear"]) if dayrec["wear"] else np.zeros((0, len(WEAR_COLS)))
    dr = pd.DataFrame({"machine_id": _cat(dayrec["machine_id"], np.int64).astype(np.int32),
                       "date": pd.to_datetime(dates.values[dd]) if len(dd) else pd.to_datetime([]),
                       "season": pd.Categorical(season_lab[dd], categories=sorted(set(season_lab))),
                       "blow_count": _cat(dayrec["blow_count"], np.int64).astype(np.int16),
                       **{c: wear[:, k] for k, c in enumerate(WEAR_COLS)}})
    days = days.merge(dr, on=["machine_id", "date"], how="inner")
    if len(events):
        dt = events.assign(date=events.ts.dt.normalize()).groupby(["machine_id", "date"]).downtime_h.sum()
        days = days.merge(dt.rename("downtime_h").reset_index(), on=["machine_id", "date"], how="left")
    else:
        days["downtime_h"] = 0.0
    days["downtime_h"] = days.downtime_h.fillna(0.0)
    days = days.sort_values(["machine_id", "date"], kind="stable").reset_index(drop=True)
    hidden = frozenset(HIDDEN_WINDOWS + HIDDEN_MACHINES + HIDDEN_EVENTS + HIDDEN_DAYS + ("loss_sc",))
    return World(machines, w, events, days, hidden, cfg.scenario, seed)
