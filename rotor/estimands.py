"""Truth by intervention: run each policy on the whole fleet with the same draws and compare.

E1 (signal combinations) is associational, read off the natural course. E2 to E4 come from running
policies, or policies plus changes to the world itself (an `Arm`), with common random numbers. Truth
runs switch off the sale of machines between seasons: the estimand is the fleet had every machine
stayed.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import crop as C
from . import machine as M
from .rules import RuleClass, RulePolicy, best_tree
from .types import OracleResult, Truth
from .world import World, WorldConfig, _merge, simulate

NO_EXIT = {"exit": {"enabled": False}}


@dataclass
class Arm:
    """A policy, optionally run in a changed world (config overrides merged into the parameters)."""
    policy: object = None
    overrides: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"Arm({self.policy!r}, {self.overrides})"


def _arm(a) -> Arm:
    return a if isinstance(a, Arm) else Arm(a, {})


def _cfg_with(cfg: WorldConfig, overrides: dict) -> WorldConfig:
    if not overrides:
        return cfg
    c = copy.copy(cfg)
    c.params = _merge(cfg.params, overrides)
    c.cache = {}
    return c


def _run(cfg, seed, arm, n_machines, seasons, exit_off=True):
    a = _arm(arm)
    over = _merge(NO_EXIT, a.overrides) if exit_off else a.overrides
    return simulate(_cfg_with(cfg, over), seed, a.policy, n_machines, seasons)


# ---------------------------------------------------------------- outcomes

def plugs_per_100h(w: World) -> float:
    win = w.windows
    return 100.0 * float(win.plug.sum()) / max(len(win) / 6.0, 1e-9)


def _season_of_ts(ts: pd.Series) -> np.ndarray:
    y = ts.dt.year - (ts.dt.month < 7)
    return np.array([f"{a}/{(a + 1) % 100:02d}" for a in y])


def ha_per_hour(w: World, cfg: WorldConfig) -> pd.Series:
    """Nominal work rate per machine-day (ha/h): header width for the day's crop x rated speed."""
    m = w.machines.set_index("machine_id")
    ids = w.days.machine_id
    width = np.where(w.days.crop.astype(str).to_numpy() == "soy", m.width_soy_m.reindex(ids).to_numpy(),
                     m.width_corn_m.reindex(ids).to_numpy())
    return pd.Series(width * cfg.params["truth"]["rated_kmh"] / 10.0, index=w.days.index)


def day_ha_equiv(w: World, cfg: WorldConfig) -> pd.Series:
    """Hectare-equivalents per machine-day: area - sacks lost / field yield - downtime hours x nominal ha/h."""
    d = w.days
    return d.area_ha - d.loss_sc / d.yield_sc_ha - d.downtime_h * ha_per_hour(w, cfg)


def outcomes(w: World, cfg: WorldConfig) -> dict:
    """Every E2 outcome of one simulated fleet."""
    win, ev, days = w.windows, w.events, w.days
    hours = max(len(win) / 6.0, 1e-9)
    n_ms = max(len(days[["machine_id", "season"]].drop_duplicates()), 1)
    out = {"plugs_per_100h": 100.0 * float(win.plug.sum()) / hours,
           "downtime_per_100h": 100.0 * float(ev.downtime_h.sum()) / hours,
           "loss_sc_ha": float(days.loss_sc.sum() / max(days.area_ha.sum(), 1e-9)),
           "area_ha_h": float(days.area_ha.sum()) / hours,
           "ha_equiv": float(day_ha_equiv(w, cfg).sum()) / n_ms}
    fails = ev[ev.kind != "plug"].assign(season=lambda e: _season_of_ts(e.ts))
    for k in M.FAILURES:
        hit = fails[fails.kind == k][["machine_id", "season"]].drop_duplicates()
        out[f"p_fail_season_{k}"] = len(hit) / n_ms
    out["rmst_first_failure"] = _rmst(win, fails, cfg.params["truth"]["rmst_tau_h"])
    return out


def km_rmst(t: np.ndarray, event: np.ndarray, tau: float) -> float:
    """Restricted mean survival time up to `tau`: the area under the Kaplan-Meier curve."""
    t, event = np.asarray(t, float), np.asarray(event, bool)
    times, d = np.unique(t[event & (t <= tau)], return_counts=True)
    at_risk = len(t) - np.searchsorted(np.sort(t), times, side="left")
    surv = np.cumprod(1.0 - d / at_risk)
    edges = np.r_[0.0, times, tau]
    return float(np.sum(np.r_[1.0, surv] * np.diff(edges)))


def _rmst(win: pd.DataFrame, fails: pd.DataFrame, tau: float) -> float:
    """Restricted mean operating hours to the first failure of a machine-season; the season's end censors."""
    if not len(win):
        return float("nan")
    clock = pd.DataFrame({"machine_id": win.machine_id.to_numpy(), "season": win.season.astype(str).to_numpy(),
                          "ts": win.ts.to_numpy()})
    clock["h"] = clock.groupby(["machine_id", "season"]).cumcount() / 6.0
    t = (clock.groupby(["machine_id", "season"]).h.max() + 1.0 / 6.0).rename("t")
    event = pd.Series(False, index=t.index)
    if len(fails):
        first = fails.sort_values("ts").groupby(["machine_id", "season"]).ts.first().reset_index()
        at = pd.merge_asof(first.sort_values("ts"), clock.sort_values("ts")[["machine_id", "ts", "h"]],
                           on="ts", by="machine_id", direction="backward").dropna(subset=["h"])
        hit = at.set_index(["machine_id", "season"]).h + 1.0 / 6.0
        hit = hit[hit.index.isin(t.index)]
        t.loc[hit.index] = hit.to_numpy()
        event.loc[hit.index] = True
    return km_rmst(t.to_numpy(), event.to_numpy(), tau)


OUTCOMES: dict[str, Callable[[World], float]] = {"plugs_per_100h": plugs_per_100h}


# ---------------------------------------------------------------- E2: average effects

def _arm_outcomes(cfg, seed, arm, n_machines, seasons):
    return outcomes(_run(cfg, seed, arm, n_machines, seasons), cfg)


def truth_arms(cfg: WorldConfig, seed: int, arms: dict, outcomes_: list[str], n_rep: int = 5,
               n_machines: int | None = None, seasons: tuple[str, ...] | None = None, n_jobs: int = -1) -> pd.DataFrame:
    """Outcome of every arm on fleets seed..seed+n_rep-1 (rows: arm, rep)."""
    keys = list(arms)
    jobs = [(k, r) for r in range(n_rep) for k in keys]
    res = Parallel(n_jobs=n_jobs)(delayed(_arm_outcomes)(cfg, seed + r, arms[k], n_machines, seasons) for k, r in jobs)
    return pd.DataFrame([{"arm": k, "rep": r, **{o: v[o] for o in outcomes_}} for (k, r), v in zip(jobs, res)])


def _mean_se(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"))


def truth_e2(cfg: WorldConfig, seed: int, contrasts: dict, outcomes_: list[str], n_rep: int = 5,
             n_machines: int | None = None, seasons: tuple[str, ...] | None = None, n_jobs: int = -1) -> pd.DataFrame:
    """Mean over fleets of outcome(arm a) - outcome(arm b), with its Monte Carlo SE (paired by seed)."""
    arms, names = {}, {}
    for c, (a, b) in contrasts.items():
        for side, p in (("a", a), ("b", b)):
            key = repr(_arm(p))
            arms[key] = p
            names[(c, side)] = key
    t = truth_arms(cfg, seed, arms, outcomes_, n_rep, n_machines, seasons, n_jobs).set_index(["arm", "rep"])
    rows = []
    for c in contrasts:
        for o in outcomes_:
            d = t.loc[names[(c, "a")], o].to_numpy() - t.loc[names[(c, "b")], o].to_numpy()
            v, se = _mean_se(d)
            rows.append({"contrast": c, "outcome": o, "value": v, "mcse": se, "n_rep": n_rep})
    return pd.DataFrame(rows)


def truth_effect(cfg: WorldConfig, seed: int, policy_a, policy_b, outcome: str, n_machines: int, n_rep: int,
                 seasons: tuple[str, ...] | None = None, n_jobs: int = -1) -> Truth:
    """Mean over `n_rep` fleets of outcome(policy_a) - outcome(policy_b), selling switched off."""
    t = truth_e2(cfg, seed, {"c": (policy_a, policy_b)}, [outcome], n_rep, n_machines, seasons, n_jobs).iloc[0]
    return Truth(float(t.value), float(t.mcse))


def reri_from_arms(t: pd.DataFrame, outcome: str) -> tuple[float, float]:
    """Three-way additive interaction on the risk-ratio scale from eight arms keyed (a, b, c) in {0, 1}^3:
    (p111 - p110 - p101 - p011 + p100 + p010 + p001 - p000) / p000, with its SE over reps."""
    w = t.pivot(index="rep", columns="arm", values=outcome)
    num = sum(((-1) ** (3 - sum(k))) * w[k] for k in product((0, 1), repeat=3))
    return _mean_se((num / w[(0, 0, 0)]).to_numpy())


# ---------------------------------------------------------------- E1: signal combinations

def null_pairs(cfg: WorldConfig) -> list[tuple]:
    return [tuple(p) for p in cfg.params["truth"]["null_pairs"]]


def planted_trios(cfg: WorldConfig) -> dict:
    return {k: tuple(tuple(s) for s in v) for k, v in cfg.params["truth"]["trios"].items()}


def _spec_name(s) -> str:
    return s if isinstance(s, str) else f"{s[0]}>{s[1]:g}"


def pair_name(pair) -> str:
    return " x ".join(_spec_name(s) for s in pair)


def _event_prob(win: pd.DataFrame, kinds: tuple) -> np.ndarray:
    """Probability that a window ends in one of `kinds`, from the true hazards of every competing event."""
    H = sum(win[f"haz_{k}"].to_numpy(float) for k in ("plug",) + tuple(M.FAILURES))
    part = sum(win[f"haz_{k}"].to_numpy(float) for k in kinds)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(H > 0, part / H * -np.expm1(-H), 0.0)


def _horizon(win: pd.DataFrame, ev: pd.DataFrame, horizon: str, cfg: WorldConfig) -> np.ndarray:
    """Risk per window of a plug in this window or the next two (30 minutes of work), or of a failure within
    the next `fail_horizon_h` operating hours of the same machine.

    Rao-Blackwellised: the sum of each reached window's true event probability, stopping at the first event,
    has the same expectation as the event indicator (each term is the indicator's compensator) and a much
    smaller variance. A window is reached when it exists in the realised path; events stop the machine for
    longer than the horizon's spacing, so windows after a plug are not reached within 30 minutes. Windows must
    be sorted by machine and time."""
    mid = win.machine_id.to_numpy()
    n = len(win)
    if horizon == "plug_30min":
        q = _event_prob(win, ("plug",))
        ts = win.ts.to_numpy()
        y = q.copy()
        for k in (1, 2):
            same = (mid[k:] == mid[:-k]) & ((ts[k:] - ts[:-k]) <= np.timedelta64(10 * k, "m"))
            y[:-k] += np.where(same, q[k:], 0.0)
        return y
    if horizon == "fail_50h":
        h = cfg.params["truth"]["fail_horizon_h"]
        q = _event_prob(win, tuple(M.FAILURES))
        rank = np.r_[0, np.cumsum(np.diff(mid) != 0)]
        clock = win.groupby("machine_id").cumcount().to_numpy() / 6.0 + rank * 1e7
        end = np.searchsorted(clock, clock + h, side="left")
        failed = ev[ev.kind != "plug"][["machine_id", "ts"]].assign(_f=True)
        flag = win[["machine_id", "ts"]].merge(failed.drop_duplicates(["machine_id", "ts"]), how="left",
                                               on=["machine_id", "ts"])._f.eq(True).to_numpy()
        pos = np.flatnonzero(flag)
        k = np.searchsorted(pos, np.arange(n), side="left")
        nxt = np.where(k < len(pos), pos[np.minimum(k, len(pos) - 1)] + 1, n)
        stop = np.minimum(end, nxt)
        cs = np.r_[0.0, np.cumsum(q)]
        return cs[stop] - cs[np.arange(n)]
    raise ValueError(f"unknown horizon {horizon!r}")


def _states(win: pd.DataFrame, spec, q: float) -> np.ndarray:
    if isinstance(spec, str):
        x = win[spec].to_numpy(float)
        thr = win.groupby("crop", observed=True)[spec].transform(lambda s: s.quantile(q)).to_numpy(float)
        return x > thr
    return win[spec[0]].to_numpy(float) > float(spec[1])


def _interaction(risk: dict, k: int) -> dict:
    base = risk[(0,) * k]
    rr = {c: risk[c] / base for c in risk}
    top = (1,) * k
    if k == 2:
        reri = rr[(1, 1)] - rr[(1, 0)] - rr[(0, 1)] + 1.0
        mult = rr[(1, 1)] / (rr[(1, 0)] * rr[(0, 1)])
    else:
        reri = sum(((-1) ** (k - sum(c))) * rr[c] for c in risk)
        mult = float(np.prod([rr[c] for c in risk if sum(c) in (1, 3)]) / np.prod([rr[c] for c in risk if sum(c) == 2]))
    return {"rr": rr[top], "rd": risk[top] - base, "reri": reri, "mult_excess": mult}


def _e1_one(cfg, seed, pairs, horizons, n_machines, seasons):
    w = simulate(cfg, seed, None, n_machines, seasons)
    win = w.windows
    q = cfg.params["truth"]["high_quantile"]
    cache: dict = {}
    rows = []
    for horizon, pair in product(horizons, pairs):
        y = cache.setdefault(("y", horizon), _horizon(win, w.events, horizon, cfg))
        st = []
        for s in pair:
            key = _spec_name(s)
            if key not in cache:
                cache[key] = _states(win, s, q)
            st.append(cache[key])
        k = len(pair)
        code = sum(st[i].astype(int) << (k - 1 - i) for i in range(k))
        n = np.bincount(code, minlength=2 ** k)
        e = np.bincount(code, weights=y, minlength=2 ** k)
        idx = {c: int("".join(map(str, c)), 2) for c in product((0, 1), repeat=k)}
        risk = {c: e[i] / max(n[i], 1) for c, i in idx.items()}
        rows.append({"horizon": horizon, "pair": pair_name(pair), **_interaction(risk, k), "n_all": int(n[-1])})
    return pd.DataFrame(rows)


def truth_e1(cfg: WorldConfig, seed: int, pairs: list, horizon, n_rep: int = 10, n_machines: int | None = None,
             seasons: tuple[str, ...] | None = None, n_jobs: int = -1) -> pd.DataFrame:
    """Risk of a plug in 30 minutes or of a failure in 50 hours when two or three states are high together,
    under the observed regime, over `n_rep` fleets. A state is a column name (high above the crop's quantile)
    or (column, threshold). RERI and the multiplicative excess follow Knol and VanderWeele (2012); for three
    states they are the three-way contrasts on the risk-ratio scale. `horizon` is one name or a tuple; the
    fleets are shared across horizons."""
    horizons = (horizon,) if isinstance(horizon, str) else tuple(horizon)
    parts = Parallel(n_jobs=n_jobs)(delayed(_e1_one)(cfg, seed + r, pairs, horizons, n_machines, seasons)
                                    for r in range(n_rep))
    df = pd.concat([p.assign(rep=r) for r, p in enumerate(parts)])
    g = df.groupby(["horizon", "pair"], sort=False)
    out = g[["rr", "rd", "reri", "mult_excess"]].mean()
    out["mcse"] = g.reri.std(ddof=1) / np.sqrt(n_rep)
    out["mcse_rr"] = g.rr.std(ddof=1) / np.sqrt(n_rep)
    out["n_all"] = g.n_all.mean()
    return out.reset_index()


# ---------------------------------------------------------------- E3: conditional effects

BY = ("crop", "straw_tercile", "green_tercile", "architecture", "daypart", "air")


def _cells(win: pd.DataFrame, cfg: WorldConfig) -> pd.DataFrame:
    """Cell labels of each window from weather, field and machine only (nothing a policy moves)."""
    out = pd.DataFrame({"crop": win.crop.astype(str).to_numpy(), "architecture": win.architecture.astype(str).to_numpy()})
    out["straw_tercile"] = (win.groupby("crop", observed=True).straw_moisture
                            .transform(lambda s: pd.qcut(s, 3, labels=False, duplicates="drop")).to_numpy().astype(int) + 1)
    soy = out.crop.to_numpy() == "soy"
    gt = np.zeros(len(win), int)
    if soy.any():
        gt[soy] = pd.qcut(win.green_stem.to_numpy()[soy], 3, labels=False, duplicates="drop") + 1
    out["green_tercile"] = gt
    out["daypart"] = np.where(win.hour.to_numpy() < 12.0, "morning", "afternoon")
    rh_h = C.hourly_rh(win.rh_day.to_numpy(float), win.tmax.to_numpy(float), win.tmin.to_numpy(float),
                       win.hour.to_numpy(float), cfg.params["straw"])
    out["air"] = np.where(rh_h >= 75.0, "humid", np.where(rh_h < 50.0, "dry", "mid"))
    return out


def _e3_one(cfg, seed, contrast, by, outcome, n_machines, seasons):
    a, b = (_run(cfg, seed, p, n_machines, seasons) for p in contrast)
    col = f"haz_{outcome}"
    wb = b.windows
    left = pd.concat([wb[["machine_id", "ts", col]].rename(columns={col: "hb"}).reset_index(drop=True),
                      _cells(wb, cfg)[list(by)]], axis=1)
    j = left.merge(a.windows[["machine_id", "ts", col]].rename(columns={col: "ha"}), on=["machine_id", "ts"])
    j["d"] = 600.0 * (j.ha - j.hb)                      # expected events per 100 operating hours
    return j.groupby(list(by)).agg(value=("d", "mean"), n=("d", "size")).reset_index()


def truth_e3(cfg: WorldConfig, seed: int, contrast: tuple, by: list[str], outcome: str = "plug", n_rep: int = 5,
             n_machines: int | None = None, seasons: tuple[str, ...] | None = None, n_jobs: int = -1) -> pd.DataFrame:
    """Conditional effect of arm a against arm b on the true hazard of `outcome` (plug or a failure kind), in
    expected events per 100 operating hours, by cells of `by` (any of BY), over windows worked under both."""
    bad = set(by) - set(BY)
    if bad:
        raise ValueError(f"unknown cells {bad}")
    parts = Parallel(n_jobs=n_jobs)(delayed(_e3_one)(cfg, seed + r, contrast, by, outcome, n_machines, seasons)
                                    for r in range(n_rep))
    df = pd.concat([p.assign(rep=r) for r, p in enumerate(parts)])
    g = df.groupby(list(by))
    out = g.value.agg(["mean", "std", "count"]).rename(columns={"mean": "value"})
    out["mcse"] = out.pop("std") / np.sqrt(out.pop("count"))
    out["n"] = g.n.mean()
    return out.reset_index()


def knife_arms(fast: float = 1.1, slow: float = 0.6) -> dict:
    """Eight arms for planted combination 5, keyed (low header, stones, fast): header 6 cm against 12 cm in
    soy, every field stony or none, throughput 110% against 60% of capacity."""
    from .policies import StaticThroughput
    arms = {}
    for low, stones, quick in product((0, 1), repeat=3):
        over = {"fields": {"stones_p": float(stones)},
                "operator": {"header_soy_cm": 6.0 if low else 12.0, "header_sd": 0.0, "header_skill": 0.0}}
        arms[(low, stones, quick)] = Arm(StaticThroughput(fast if quick else slow), over)
    return arms


# ---------------------------------------------------------------- planted combination 6

def concave_dry_interaction(w: World, cfg: WorldConfig, n_boot: int = 200) -> dict:
    """Interaction contrast of worn concave (top fifth of wear against the lower two fifths) and dry grain
    (more than a point under the crop's dry reference against more than a point over it) on tailings and
    broken grain: (worn, dry) - (worn, not dry) - (new, dry) + (new, not dry), machine-clustered bootstrap SE."""
    win = w.windows.merge(w.days[["machine_id", "date", "wear_concave"]], on=["machine_id", "date"])
    p = cfg.params["sensors"]
    ref = np.where(win.crop.astype(str).to_numpy() == "soy", p["dry_ref_soy"], p["dry_ref_corn"])
    gm = win.grain_moisture.to_numpy(float)
    dry = np.where(gm < ref - 1.0, 1, np.where(gm > ref + 1.0, 0, -1))
    wc = win.wear_concave.to_numpy(float)
    worn = np.where(wc > np.quantile(wc, 0.8), 1, np.where(wc < np.quantile(wc, 0.4), 0, -1))
    keep = (dry >= 0) & (worn >= 0)
    sub = win.loc[keep, ["machine_id", "tailings", "grain_damage"]].assign(dry=dry[keep], worn=worn[keep])
    rng = np.random.default_rng(0)
    groups = {m: g for m, g in sub.groupby("machine_id")}
    ids = np.array(list(groups))
    out = {}
    for y in ("tailings", "grain_damage"):
        def contrast(df):
            m = df.groupby(["worn", "dry"])[y].mean()
            if len(m) < 4:
                return np.nan
            return float(m[(1, 1)] - m[(1, 0)] - m[(0, 1)] + m[(0, 0)])
        boots = [contrast(pd.concat([groups[i] for i in rng.choice(ids, len(ids))])) for _ in range(n_boot)]
        out[y] = {"interaction": contrast(sub), "se": float(np.nanstd(boots, ddof=1))}
    return out


# ---------------------------------------------------------------- E4: oracle rule

def _day_scores(cfg, seed, arm, n_machines, seasons):
    w = _run(cfg, seed, arm, n_machines, seasons)
    d = w.days[["machine_id", "date"]].copy()
    d["score"] = day_ha_equiv(w, cfg).to_numpy()
    first = w.windows.groupby(["machine_id", "date"], observed=True).head(1)
    f = pd.DataFrame({"machine_id": first.machine_id.to_numpy(), "date": first.date.to_numpy(),
                      "rain_forecast": first.rain_forecast.to_numpy(float),
                      "soy": (first.crop.astype(str) == "soy").to_numpy(float),
                      "straw_10h": C.expected_straw(10.0, first.rh_day.to_numpy(float), first.tmax.to_numpy(float),
                                                    first.tmin.to_numpy(float), first.rain_prev.to_numpy(float),
                                                    first.rain_mm.to_numpy(float), first.wind.to_numpy(float),
                                                    cfg.params["straw"]),
                      "days_into_window": first.days_into_window.to_numpy(float),
                      "axial": (first.architecture.astype(str) == "axial").to_numpy(float),
                      "power_class": first.power_class.to_numpy(float)})
    return d, f


def truth_e4(cfg: WorldConfig, seed: int, rule_class: RuleClass, n_rep: int = 3, n_machines: int | None = None,
             seasons: tuple[str, ...] | None = None, n_jobs: int = -1, depth: int = 2) -> OracleResult:
    """The generator's best depth-2 rule. Every action runs on the whole fleet (common random numbers); each
    machine-day's hectare-equivalents under each action become its scores; an exhaustive tree search picks
    the rule. The rule and every constant action are then simulated on fresh seeds."""
    names = list(rule_class.actions)
    jobs = [(a, r) for r in range(n_rep) for a in names]
    res = Parallel(n_jobs=n_jobs)(delayed(_day_scores)(cfg, seed + r, rule_class.actions[a], n_machines, seasons)
                                  for a, r in jobs)
    key = ["machine_id", "date"]
    tabs = []
    for r in range(n_rep):
        per = {a: res[jobs.index((a, r))] for a in names}
        s = None
        for a in names:
            sa = per[a][0].rename(columns={"score": a})
            s = sa if s is None else s.merge(sa, on=key, how="outer")
        feats = pd.concat([per[a][1] for a in names]).drop_duplicates(key)
        tabs.append(s.fillna(0.0).merge(feats, on=key, how="inner"))
    tab = pd.concat(tabs, ignore_index=True)
    X = {f: tab[f].to_numpy(float) for f in rule_class.features}
    rule, train = best_tree(tab[names].to_numpy(float), X, tuple(names), depth, rule_class.n_cuts)

    arms = {a: rule_class.actions[a] for a in names}
    arms["rule"] = RulePolicy(rule, rule_class)
    keep = ["ha_equiv", "plugs_per_100h", "downtime_per_100h", "loss_sc_ha", "area_ha_h"]
    t = truth_arms(cfg, seed + 10_000, arms, keep, n_rep, n_machines, seasons, n_jobs).set_index(["arm", "rep"])
    const = {a: float(t.loc[a, "ha_equiv"].mean()) for a in names}
    best = max(const, key=const.get)
    _, se = _mean_se(t.loc["rule", "ha_equiv"].to_numpy() - t.loc[best, "ha_equiv"].to_numpy())
    return OracleResult(rule, {k: float(t.loc["rule", k].mean()) for k in keep}, const, se, float(train))
