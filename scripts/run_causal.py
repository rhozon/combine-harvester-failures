"""Causal estimators C1 to C9 on one scenario of the frozen world, against the truth by intervention, with
sensitivity, a learned operating rule and the bias a careless ETL adds. Results are saved after each step.

    python -m scripts.run_causal --world world-v1 --scenario a
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
import warnings

import numpy as np
import pandas as pd

from rotor import crop as C
from rotor.can_raw import DEFECTS, inject_defects, raw_frames, raw_meta, write_raw
from rotor.causal import (C1_CONTROLS, C2_ADJUST, causal_forest, dag_adjusted, dml, e_value, fixed_effects,
                          g_contrast, iv, msm_ipw, naive, pehe, plug_spec, robustness_value, target_trial,
                          window_panel)
from rotor.dag import DAG
from rotor.etl import etl
from rotor.policy import dr_scores, policy_tree, regret, value
from rotor.rules import operation_rules
from rotor.world import load_config, simulate
from scripts.truth import ROOT, SHARED, generator_files

NUMERIC_ADJUST = ["rain_fc", "hour", "hour2", "rh_day", "tdiff", "rain_prev", "dwin", "gm", "p_lag", "slip_lag",
                  "first", "after", "soy", "axial", "yield_n", "cap_n"]
POLICY_FEATURES = ("rain_forecast", "soy", "straw_10h", "days_into_window", "axial", "power_class")
_G = plug_spec()
G_COLUMNS = list(dict.fromkeys([_G.treatment, _G.state, _G.outcome, *_G.covariates]))


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "__dict__") and hasattr(o, "ci"):
        return _clean(dict(o.__dict__))
    return o


def _truth(world, scenario, contrast, outcome):
    sc = SHARED.get(scenario, scenario)
    path = ROOT / "results" / "truth" / world / f"e2_{sc}.json"
    if not path.exists():
        return None
    t = pd.read_json(path)
    row = t[(t.contrast == contrast) & (t.outcome == outcome)]
    return None if row.empty else {"value": float(row.value.iloc[0]), "mcse": float(row.mcse.iloc[0])}


def _row(est, truth):
    out = _clean(est)
    if truth is not None:
        out["truth"] = truth["value"]
        out["bias"] = est.value - truth["value"]
        out["covers"] = est.covers(truth["value"])
    return out


def _machine_seasons(obs) -> pd.DataFrame:
    """One row per machine-season: off-season review, its instruments, and failures and downtime."""
    w = obs.windows
    hours = w.groupby(["machine_id", w.season.astype(str)]).size().rename("hours") / 6.0
    ev = obs.events.merge(w[["machine_id", "ts", "season"]].assign(season=lambda d: d.season.astype(str)),
                          on=["machine_id", "ts"], how="left")
    fail = ev[ev.kind != "plug"].groupby(["machine_id", "season"]).size().rename("failures")
    down = ev.groupby(["machine_id", "season"]).downtime_h.sum().rename("downtime_h")
    d = pd.concat([hours, fail, down], axis=1).fillna(0.0).reset_index()
    d.columns = ["machine_id", "season", "hours", "failures", "downtime_h"]
    d = d[d.hours > 0]
    reg = obs.machines.set_index("machine_id")
    for c in ("review_full", "dealer_shortage", "dealer_km", "cap_kgs", "group_size", "auto_feed_capable"):
        d[c] = reg[c].reindex(d.machine_id).to_numpy(float)
    d["axial"] = (reg.architecture.astype(str).reindex(d.machine_id) == "axial").to_numpy(float)
    d["power_class"] = reg.power_class.reindex(d.machine_id).to_numpy(float)
    d["downtime_per_100h"] = 100.0 * d.downtime_h / d.hours
    d["any_failure"] = (d.failures > 0).astype(int)
    return d.reset_index(drop=True)


def _policy_days(obs, cfg) -> pd.DataFrame:
    """Machine-days with the observed operation classed as push, steady or careful (nearest feed target),
    the day's features known before work, and the observed hectare-equivalents (loss is not observed)."""
    w = obs.windows
    g = w.groupby(["machine_id", "date"], observed=True)
    first = g.head(1).set_index(["machine_id", "date"])
    u = g.throughput_target.mean()
    act = np.abs(u.to_numpy()[:, None] - np.array([0.9, 0.8, 0.7])[None, :]).argmin(axis=1)
    d = obs.days.set_index(["machine_id", "date"]).reindex(u.index)
    m = obs.machines.set_index("machine_id")
    mid = u.index.get_level_values(0)
    width = np.where(d.crop.astype(str).to_numpy() == "soy", m.width_soy_m.reindex(mid).to_numpy(),
                     m.width_corn_m.reindex(mid).to_numpy())
    rate = width * cfg.params["truth"]["rated_kmh"] / 10.0
    f = first.reindex(u.index)
    out = pd.DataFrame({
        "machine_id": mid, "action": act,
        "y": d.area_ha.to_numpy(float) - d.downtime_h.to_numpy(float) * rate,
        "rain_forecast": f.rain_forecast.to_numpy(float), "soy": (f.crop.astype(str) == "soy").to_numpy(float),
        "straw_10h": C.expected_straw(10.0, f.rh_day.to_numpy(float), f.tmax.to_numpy(float), f.tmin.to_numpy(float),
                                      f.rain_prev.to_numpy(float), f.rain_mm.to_numpy(float), f.wind.to_numpy(float),
                                      cfg.params["straw"]),
        "days_into_window": f.days_into_window.to_numpy(float),
        "axial": (f.architecture.astype(str) == "axial").to_numpy(float),
        "power_class": f.power_class.to_numpy(float)})
    return out.dropna().reset_index(drop=True)


def complete_sequences(panel: pd.DataFrame, cols: list, seq: str = "seq") -> pd.DataFrame:
    """Drop every sequence with a missing or infinite value in cols: the g-formula simulates a sequence step by
    step, so a window cannot be dropped from its middle the way the other estimators drop rows."""
    v = panel[cols].to_numpy(float)
    bad = panel.loc[~np.isfinite(v).all(axis=1), seq].unique()
    return panel[~panel[seq].isin(bad)]


def slice_crops(s: pd.DataFrame) -> list:
    """The crops the data-quality slice actually cut, each once."""
    return sorted(set(s.crop.astype(str)))


def _etl_slice(obs, machines, days, careful, seed):
    ids = sorted(obs.windows.machine_id.unique()[:machines].tolist())
    w = obs.windows[obs.windows.machine_id.isin(ids)]
    dates = sorted(w.date.unique())
    span = [str(pd.Timestamp(x).date()) for x in dates[:days]]
    meta = raw_meta(obs, ids, span)
    frames, log = inject_defects(raw_frames(obs, ids, span, seed), {k: 0.05 for k in DEFECTS},
                                 np.random.default_rng(seed), meta=meta)
    d = tempfile.mkdtemp(prefix="etl_bias_")
    write_raw(d, frames, meta)
    return etl(d, careful=careful), log


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="world-v1")
    ap.add_argument("--scenario", default="a")
    ap.add_argument("--machines", type=int, default=400)
    ap.add_argument("--seed", type=int, default=70_000)
    ap.add_argument("--boot", type=int, default=20)
    ap.add_argument("--forest-rows", type=int, default=300_000)
    # 60 machines over 15 days is 323 million raw frames, more than 32 GB of memory holds
    ap.add_argument("--etl-machines", type=int, default=20)
    ap.add_argument("--etl-days", type=int, default=15)
    ap.add_argument("--only", default="c1,c2,c3,c4,c5,c6,c7,c8,c9,sens,policy,etl")
    ap.add_argument("--out", default=None)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    only = set(a.only.split(","))
    files = generator_files()
    out_dir = ROOT / "results" / "causal"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (a.out or f"{a.world}_{a.scenario}.json")
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if res and res.get("files") != files:
        res = {}
    res.update({"world": a.world, "scenario": a.scenario, "machines": a.machines, "seed": a.seed, "files": files})
    res.setdefault("seconds", {})

    def save(key, value, t0):
        res[key] = _clean(value)
        res["seconds"][key] = round(time.time() - t0, 1)
        if generator_files() != files:
            raise SystemExit("generator files changed during the run: rerun")
        path.write_text(json.dumps(_clean(res), indent=1, allow_nan=False), encoding="utf-8", newline="\n")
        print(key, res["seconds"][key], flush=True)

    t0 = time.time()
    cfg = load_config(ROOT / "configs" / "world.yaml", a.scenario)
    obs = simulate(cfg, a.seed, None, a.machines, None).observed()
    panel = window_panel(obs.windows)
    tru = _truth(a.world, a.scenario, "throughput_0.9_vs_0.7", "plugs_per_100h")
    res["truth_throughput_plugs_per_100h"] = tru
    res["adjustment_set"] = DAG().adjustment_set("throughput_target", "plug")
    res["hidden_confounders"] = DAG().hidden_confounders("throughput_target", "plug")
    print("panel", len(panel), round(time.time() - t0, 1), flush=True)

    if "c1" in only:
        t0 = time.time()
        save("C1", _row(naive(panel, "plug", "u", C1_CONTROLS), tru), t0)
    if "c2" in only:
        t0 = time.time()
        c2 = dag_adjusted(panel, "plug", "u", C2_ADJUST)
        save("C2", _row(c2, tru), t0)
    if "c3" in only:
        t0 = time.time()
        save("C3", _row(fixed_effects(panel, "plug", "u", ("machine_id", "operator_id"), NUMERIC_ADJUST), tru), t0)
    if "c4" in only:
        t0 = time.time()
        hist = NUMERIC_ADJUST
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            c4 = msm_ipw(panel, "plug", "u", hist, seq="seq", order="pos")
            c4u = msm_ipw(panel, "plug", "u", hist, seq="seq", order="pos", truncate=(0.0, 1.0))
        save("C4", {"truncated": _row(c4, tru), "untruncated": _row(c4u, tru),
                    "warnings": sorted({str(c.message) for c in caught if issubclass(c.category, UserWarning)})}, t0)
    if "c5" in only:
        t0 = time.time()
        c5 = g_contrast(panel, plug_spec(), lambda st: np.full(st["n"], 0.9), lambda st: np.full(st["n"], 0.7),
                        n_boot=a.boot, seed=a.seed, scale=600.0)
        save("C5", _row(c5, tru), t0)
    if "c6" in only:
        t0 = time.time()
        save("C6", _row(dml(panel, "plug", "u", NUMERIC_ADJUST), tru), t0)
    if "c7" in only:
        t0 = time.time()
        sub = panel.sample(min(a.forest_rows, len(panel)), random_state=a.seed)
        fit = causal_forest(sub, "plug", "u", NUMERIC_ADJUST, ["soy", "axial"])
        cells = fit.frame.assign(effect_per_100h=fit.frame.cate * 0.2 * 600.0).groupby(
            ["soy", "axial"]).effect_per_100h.agg(["mean", "size"]).reset_index()
        e3 = ROOT / "results" / "truth" / a.world / f"e3_{SHARED.get(a.scenario, a.scenario)}.json"
        p, truth_cells = None, None
        if e3.exists():
            t3 = pd.read_json(e3)
            t3 = t3.assign(soy=(t3.crop == "soy").astype(float), axial=(t3.architecture == "axial").astype(float))
            truth_cells = (t3.groupby(["soy", "axial"]).apply(lambda g: np.average(g.value, weights=g.n))
                           .rename("value").reset_index())
            p = pehe(fit, truth_cells, scale=0.2 * 600.0)
        save("C7", {"cells": cells.to_dict(orient="records"), "pehe_per_100h": p, "rows": len(sub),
                    "truth_cells": None if truth_cells is None else truth_cells.to_dict(orient="records"),
                    "note": "cells crop x architecture; the truth averages E3 over straw and green-stem terciles, "
                            "weighted by windows"}, t0)
    ms = _machine_seasons(obs)
    t_rev = _truth(a.world, a.scenario, "review_full_vs_partial", "downtime_per_100h")
    if "c8" in only:
        t0 = time.time()
        c8 = target_trial(ms.assign(review_day=0.0), "downtime_per_100h", ("full", "partial"), grace_days=30,
                          history=["cap_kgs", "group_size", "axial", "power_class", "auto_feed_capable", "dealer_km"],
                          weight="hours")
        save("C8", _row(c8, t_rev), t0)
    if "c9" in only:
        t0 = time.time()
        ctrl = ["axial", "power_class"]          # cap_kgs follows from these two
        save("C9", {
            "valid_2sls": _row(iv(ms, "downtime_per_100h", "review_full", "dealer_shortage", "2sls", ctrl,
                                  levels=(1.0, 0.0)), t_rev),
            "invalid_2sls": _row(iv(ms, "downtime_per_100h", "review_full", "dealer_km", "2sls", ctrl,
                                    levels=(1.0, 0.0)), t_rev),
            "valid_2sri_any_failure": _clean(iv(ms, "any_failure", "review_full", "dealer_shortage", "2sri", ctrl,
                                                levels=(1.0, 0.0))),
            "first_stage_corr": {"dealer_shortage": float(np.corrcoef(ms.dealer_shortage, ms.review_full)[0, 1]),
                                 "dealer_km": float(np.corrcoef(ms.dealer_km, ms.review_full)[0, 1])}}, t0)
    if "sens" in only and "C2" in res:
        t0 = time.time()
        base = 600.0 * panel.plug.mean()                            # plugs per 100 operating hours
        c2 = res["C2"]
        rr = (base + c2["value"]) / base
        lo, hi = ((base + c2["ci"][0]) / base, (base + c2["ci"][1]) / base)
        save("sensitivity", {
            "C2_as_risk_ratio": rr, "e_value": e_value(rr, "RR"),
            "e_value_ci_bound": 1.0 if lo <= 1.0 <= hi else e_value(lo if rr > 1 else hi, "RR"),
            "robustness_value": robustness_value(c2["value"] / c2["se"], panel.machine_id.nunique() - 1),
            "baseline_plugs_per_100h": base,
            "note": "C2 as a risk ratio against the observed plug rate; robustness value with machines as the "
                    "degrees of freedom of the cluster-robust t"}, t0)
    if "policy" in only:
        t0 = time.time()
        days = _policy_days(obs, cfg)
        G = dr_scores(days, "y", "action", list(POLICY_FEATURES), n_actions=3)
        rc = operation_rules()
        rule, train = policy_tree(G, {f: days[f].to_numpy() for f in POLICY_FEATURES}, depth=2,
                                  actions=tuple(rc.actions))
        val = value(rule, rc, cfg, a.seed + 1, n_machines=a.machines)
        e4 = ROOT / "results" / "truth" / a.world / f"e4_{SHARED.get(a.scenario, a.scenario)}.json"
        orc = json.loads(e4.read_text(encoding="utf-8")) if e4.exists() else None
        out = {"rule": rule.describe(), "actions_taken": np.bincount(days.action, minlength=3).tolist(),
               "dr_train_mean_per_day": train, "value": val}
        if orc:
            out["oracle_value_ha_equiv"] = orc["value"].get("ha_equiv") if isinstance(orc["value"], dict) else orc["value"]
            out["best_constant"] = orc["constant_values"]
            if out["oracle_value_ha_equiv"] is not None:
                out["regret_ha_equiv"] = regret(val["ha_equiv"], out["oracle_value_ha_equiv"])
        save("policy", out, t0)
    if "etl" in only:
        t0 = time.time()
        rows, crops = {}, set()
        for careful in (True, False):
            s, log = _etl_slice(obs, a.etl_machines, a.etl_days, careful, a.seed)
            crops.update(slice_crops(s))
            s = s.assign(after_downtime=s.after_downtime.astype(float))
            pnl = window_panel(s)
            rows["careful" if careful else "careless"] = {
                "windows": len(s), "C2": _clean(dag_adjusted(pnl, "plug", "u", C2_ADJUST)),
                "C4": _clean(msm_ipw(pnl, "plug", "u", NUMERIC_ADJUST, seq="seq", order="pos")),
                "C5": _clean(g_contrast(complete_sequences(pnl, G_COLUMNS), plug_spec(),
                                        lambda st: np.full(st["n"], 0.9),
                                        lambda st: np.full(st["n"], 0.7), n_boot=0, seed=a.seed, scale=600.0))}
        rows["careless_minus_careful"] = {k: rows["careless"][k]["value"] - rows["careful"][k]["value"]
                                          for k in ("C2", "C4", "C5")}
        rows["slice"] = {"machines": a.etl_machines, "days": a.etl_days, "defect_rate": 0.05,
                         "crops": sorted(crops)}
        save("etl_bias", rows, t0)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
