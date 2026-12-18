"""Prediction methods P1 to P4 on one scenario of the frozen world, scored on held-out machines in the last
season, with the interactions each method reports checked against the truth by intervention.

    python -m scripts.run_prediction --world world-v1 --scenario a
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from rotor.estimands import null_pairs, pair_name
from rotor.metrics import (calibration_slope, downtime_avoided_h, false_alarms_per_day, integrated_brier,
                           interaction_recovery, lead_time_min, td_auc)
from rotor.predict import (SENSORS, SeparationWarning, ai_norton, alert_rules, cause_specific_cox, discrete_hazard,
                           fine_gray, intervals, lgbm_hazard, make_features, recurrent_cox, reri, shap_pairs)
from rotor.world import load_config, simulate
from scripts.truth import E1_SENSORS, KINDS, ROOT, generator_files

HORIZON_W = 3                      # an alarm looks 30 minutes ahead: this window and the next two
ALARM_RATE = 0.05                  # share of training windows that raise the alarm


def _ahead(w: pd.DataFrame, col: str, k: int) -> np.ndarray:
    """1 if the event happens in this window or one of the next k-1 consecutive windows of the machine."""
    base = w[col].to_numpy(int)
    y = base.copy()
    mid, ts = w.machine_id.to_numpy(), w.ts.to_numpy()
    for j in range(1, k):
        nxt = np.r_[base[j:], np.zeros(j, int)]
        ok = np.r_[(mid[j:] == mid[:-j]) & ((ts[j:] - ts[:-j]) == np.timedelta64(10 * j, "m")), np.zeros(j, bool)]
        y = np.maximum(y, np.where(ok, nxt, 0))
    return y


def _indicators(w: pd.DataFrame, train: np.ndarray, sensors) -> pd.DataFrame:
    """1 when the sensor is above its crop's 0.8 quantile (quantiles from the training windows)."""
    out = {}
    crop = w.crop.astype(str).to_numpy()
    for s in sensors:
        x = w[s].to_numpy(float)
        thr = {c: np.nanquantile(x[train & (crop == c)], 0.8) for c in np.unique(crop)}
        out[f"hi_{s}"] = (x > np.vectorize(thr.get)(crop)).astype(np.int8)
    return pd.DataFrame(out, index=w.index)


MIN_RERI = 0.1                     # an interaction worth a cab rule: at least 0.1 of the baseline risk


def _signed(pair: str, value: float) -> str:
    """Pair name with its sign as a third part, so recovery is scored on direction too."""
    return f"{pair} x [{'+' if value > 0 else '-'}]"


def _truth_set(world: str, scenario: str, horizon: str = "plug_30min"):
    path = ROOT / "results" / "truth" / world / f"e1_{scenario}.json"
    if not path.exists():
        return None, None
    t = pd.read_json(path)
    t = t[t.horizon == horizon]
    reps = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))["args"]["e1_reps"]
    z = stats.t.ppf(1 - 0.025 / len(t), reps - 1)
    keep = (np.abs(t.reri) > z * t.mcse) & (np.abs(t.reri) >= MIN_RERI)
    return {_signed(p, r) for p, r in zip(t.pair[keep], t.reri[keep])}, set(t.pair)


def top_candidate_pairs(ranked: list, candidates: set, k: int = 10) -> list:
    """The first k distinct pairs of a ranking that are among the candidate pairs, in either order, named as the
    candidates name them: the ruler the truth and RERI use."""
    canon = {frozenset(c.split(" x ")): c for c in candidates}
    out = []
    for p in ranked:
        c = canon.get(frozenset(p.split(" x ")))
        if c is not None and c not in out:
            out.append(c)
            if len(out) == k:
                break
    return out


def _alarm_scores(name, p_tr, p_te, win_te, ev_te):
    thr = np.quantile(p_tr, 1 - ALARM_RATE)
    alarm = p_te >= thr
    lead = lead_time_min(win_te, alarm, ev_te[ev_te.kind == "plug"], horizon_min=60)
    days = win_te[["machine_id", "date"]].drop_duplicates().shape[0]
    return {"threshold": float(thr), "alarm_share": float(alarm.mean()),
            "events_warned_10min": float(np.mean(np.nan_to_num(lead, nan=-1) >= 10)),
            "median_lead_min": float(np.nanmedian(lead)) if np.isfinite(lead).any() else None,
            "false_alarms_per_day": false_alarms_per_day(win_te, alarm, ev_te[ev_te.kind == "plug"], 60),
            "downtime_avoided_h_per_100_days_upper": 100 * downtime_avoided_h(
                win_te, alarm, ev_te[ev_te.kind == "plug"], 60, act_min=10, alarm_cost_h=0.1) / max(days, 1)}


def _scores(p1, p3, y1, y3, tag):
    out = {"auc_next_window": td_auc(p1, y1), "auc_30min": td_auc(p3, y3),
           "integrated_brier": integrated_brier(np.column_stack([p1, p3]), np.column_stack([y1, y3])),
           "calibration_slope_30min": calibration_slope(p3, y3)}
    print(tag, {k: round(v, 4) for k, v in out.items()}, flush=True)
    return out


def _clean(o):
    """JSON without NaN or infinity: non-finite numbers become null."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _sensor_of(feature: str) -> str:
    for suf in ("_l1", "_d10", "_m30"):
        if feature.endswith(suf):
            return feature[: -len(suf)]
    return feature


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="world-v1")
    ap.add_argument("--scenario", default="a")
    ap.add_argument("--machines", type=int, default=400)
    ap.add_argument("--seed", type=int, default=60_000)
    ap.add_argument("--cox-machines", type=int, default=120)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    files = generator_files()
    t_start = time.time()
    timings = {}
    cfg = load_config(ROOT / "configs" / "world.yaml", a.scenario)
    obs = simulate(cfg, a.seed, None, a.machines, None).observed()
    w = obs.windows.sort_values(["machine_id", "ts"]).reset_index(drop=True)
    ev = obs.events
    seasons = sorted(w.season.astype(str).unique())
    rng = np.random.default_rng(a.seed)
    ids = np.sort(w.machine_id.unique())
    train_ids = set(rng.choice(ids, size=int(0.7 * len(ids)), replace=False).tolist())
    in_train = w.machine_id.isin(train_ids).to_numpy()
    last = (w.season.astype(str) == seasons[-1]).to_numpy()
    tr, te = in_train & ~last, ~in_train & last
    timings["simulate"] = round(time.time() - t_start, 1)

    t0 = time.time()
    feats = make_features(w, ev)
    w["y1"] = w.plug.to_numpy(int)
    w["y3"] = _ahead(w, "plug", HORIZON_W)
    fcols = [c for c in feats.columns]
    df = pd.concat([w[["machine_id", "season", "ts", "date", "crop", "y1", "y3"]], feats], axis=1)
    timings["features"] = round(time.time() - t0, 1)
    win_te = w.loc[te, ["machine_id", "ts", "date"]].reset_index(drop=True)
    ev_te = ev[ev.machine_id.isin(win_te.machine_id.unique())
               & ev.ts.between(win_te.ts.min(), win_te.ts.max() + pd.Timedelta(minutes=10))]
    res = {"world": a.world, "scenario": a.scenario, "machines": a.machines, "seed": a.seed,
           "train": {"machines": len(train_ids), "seasons": seasons[:-1], "windows": int(tr.sum()),
                     "plugs": int(w.y1[tr].sum())},
           "test": {"machines": len(ids) - len(train_ids), "season": seasons[-1], "windows": int(te.sum()),
                    "plugs": int(w.y1[te].sum())}}

    # ---- P1: discrete-time hazard, pairs fixed in advance, machine frailty
    t0 = time.time()
    lag_pairs = [(f"{x}_l1", f"{y}_l1") for x, y in combinations(E1_SENSORS, 2)]
    p1 = {}
    for link in ("logit", "cloglog"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SeparationWarning)
            fit1 = discrete_hazard(df[tr], "y1", fcols, lag_pairs, link=link, frailty=True)
        h = fit1.predict(df[te])
        p1[link] = {"fit": fit1, "scores": _scores(h, 1 - (1 - h) ** HORIZON_W, w.y1[te], w.y3[te], f"P1 {link}"),
                    "penalized": fit1.penalized, "converged": fit1.converged, "frailty_sd": float(np.sqrt(fit1.sigma2)),
                    "warnings": [str(c.message) for c in caught]}
    fit1 = p1["logit"]["fit"]
    sub = df[tr].sample(min(200_000, int(tr.sum())), random_state=1)
    an = []
    for pa, pb in lag_pairs:
        e = ai_norton(fit1, sub, (pa, pb))
        coef, se_c = fit1.params[f"{pa}:{pb}"], float(np.sqrt(fit1.cov.loc[f"{pa}:{pb}", f"{pa}:{pb}"]))
        an.append({"pair": f"{_sensor_of(pa)} x {_sensor_of(pb)}", "product_coef": float(coef),
                   "product_z": float(coef / se_c), "ai_norton_mean": e.mean, "ai_norton_se": e.se,
                   "share_opposite_sign": e.share_opposite_sign,
                   "sign_disagrees": bool(np.sign(coef) != np.sign(e.mean))})
    timings["p1"] = round(time.time() - t0, 1)

    # ---- the interactions each method reports, on the truth's scale (risk in the next 30 minutes)
    t0 = time.time()
    observed_pairs = list(combinations(E1_SENSORS, 2)) + [tuple(p) for p in null_pairs(cfg)]
    ind = _indicators(w, tr, sorted({s for p in observed_pairs for s in p}))
    dind = pd.concat([w[["machine_id", "y3"]], ind], axis=1)
    m = len(observed_pairs)
    zb = stats.norm.ppf(1 - 0.025 / m)
    sat = []
    for x, y in observed_pairs:
        fx, fy = f"hi_{x}", f"hi_{y}"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SeparationWarning)
            f = discrete_hazard(dind[tr], "y3", [fx, fy], [(fx, fy)], link="logit", frailty=False)
        r = reri(f, dind[tr], (fx, fy))
        k = f"{fx}:{fy}"
        sat.append({"pair": pair_name((x, y)), "product_coef": float(f.params[k]),
                    "product_z": float(f.params[k] / np.sqrt(f.cov.loc[k, k])), "reri": r.value, "reri_se": r.se})
    sat = pd.DataFrame(sat)
    hit = np.abs(sat.product_z) > zb
    found_mult = {_signed(p, v) for p, v in zip(sat.pair[hit], sat.product_coef[hit])}
    hit = (np.abs(sat.reri / sat.reri_se) > zb) & (np.abs(sat.reri) >= MIN_RERI)
    found_add = {_signed(p, v) for p, v in zip(sat.pair[hit], sat.reri[hit])}
    an_df = pd.DataFrame(an)
    hit = np.abs(an_df.ai_norton_mean / an_df.ai_norton_se) > stats.norm.ppf(1 - 0.025 / len(an))
    found_an = {_signed(p, v) for p, v in zip(an_df.pair[hit], an_df.ai_norton_mean[hit])}
    timings["pairs"] = round(time.time() - t0, 1)

    # ---- P3: LightGBM with SHAP interaction pairs
    t0 = time.time()
    g1 = lgbm_hazard(df[tr], fcols, "y1", seed=a.seed)
    g3 = lgbm_hazard(df[tr], fcols, "y3", seed=a.seed)
    p3_scores = _scores(g1.predict(df[te]), g3.predict(df[te]), w.y1[te], w.y3[te], "P3 lgbm")
    sp = shap_pairs(g3, df[tr], top=len(fcols) ** 2, n=3000, seed=a.seed)
    sp["pair"] = [pair_name((_sensor_of(x), _sensor_of(y))) for x, y in zip(sp.a, sp.b)]
    sp = sp[[_sensor_of(x) != _sensor_of(y) for x, y in zip(sp.a, sp.b)]]
    found_shap = set(sp.pair.head(10))
    timings["p3"] = round(time.time() - t0, 1)

    # ---- P4: rules for the cab, from the boosted model, scored on held-out machines
    t0 = time.time()
    sensor_feats = [c for c in fcols if _sensor_of(c) in SENSORS]
    rules = alert_rules(g3, df[tr], max_depth=2, share=ALARM_RATE, features=sensor_feats, n_rules=3)
    rule_eval = []
    dte = df[te].reset_index(drop=True)
    for r in rules:
        mask = np.ones(len(dte), bool)
        for cond in r.split(" and "):
            name, op, val = cond.split(" ")
            x = dte[name].to_numpy(float)
            mask &= (x > float(val)) if op == ">" else (x <= float(val))
        y3 = w.y3[te].to_numpy()
        lead = lead_time_min(win_te, mask, ev_te[ev_te.kind == "plug"], 60)
        rule_eval.append({"rule": r, "alarm_share": float(mask.mean()),
                          "precision_30min": float(y3[mask].mean()) if mask.any() else None,
                          "recall_30min": float(mask[y3 == 1].mean()) if (y3 == 1).any() else None,
                          "events_warned_10min": float(np.mean(np.nan_to_num(lead, nan=-1) >= 10)),
                          "false_alarms_per_day": false_alarms_per_day(win_te, mask, ev_te[ev_te.kind == "plug"], 60)})
    alarms = {"P1_logit": _alarm_scores("P1", fit1.predict(df[tr]), fit1.predict(df[te]), win_te, ev_te),
              "P3_lgbm": _alarm_scores("P3", g3.predict(df[tr]), g3.predict(df[te]), win_te, ev_te)}
    timings["p4"] = round(time.time() - t0, 1)

    # ---- P2: plugs as recurrent events; failures by subsystem (cause-specific and Fine-Gray)
    t0 = time.time()
    cox_ids = set(rng.choice(sorted(train_ids), size=min(a.cox_machines, len(train_ids)), replace=False).tolist())
    cov = ["rotor_pressure_l1", "belt_slip_l1", "throughput_ratio_l1", "grain_moisture_l1", "engine_load_l1",
           "rotor_pressure_d10", "plug_rate_season", "soy", "axial", "hour"]
    pick = tr & w.machine_id.isin(cox_ids).to_numpy()
    iv = intervals(w[pick], feats[pick].reset_index(drop=True), ev, ("plug",), cov, block_windows=6)
    p2 = {}
    for kind in ("AG", "PWP"):
        cf = recurrent_cox(iv, kind, cov)
        ivt = intervals(w[te], feats[te].reset_index(drop=True), ev, ("plug",), cov, block_windows=6)
        risk = cf.model.predict_partial_hazard(ivt[cov]).to_numpy()
        p2[kind] = {"hazard_ratios": {c: float(np.exp(cf.params[c])) for c in cov}, "events": cf.n_events,
                    "auc_hour_block": td_auc(risk, ivt.event.to_numpy())}
    fail_kinds = [k for k in KINDS if (ev.kind == k).sum() >= 5]
    fcov = ["engine_load_m30", "coolant_c_l1", "oil_kpa_l1", "hydro_oil_c_l1", "h_since_failure_f", "axial"]
    feats_f = feats.assign(h_since_failure_f=feats.h_since_failure.fillna(500.0).clip(upper=500.0))
    by_kind = {k: intervals(w[tr], feats_f[tr].reset_index(drop=True), ev, (k,), fcov, block_windows=144)
               for k in fail_kinds}
    cs = cause_specific_cox(by_kind, fcov)
    p2["cause_specific"] = {k: (None if f is None else {"events": f.n_events,
                                                         "hazard_ratios": {c: float(np.exp(f.params[c])) for c in fcov}})
                            for k, f in cs.items()}
    # first failure of each machine-season, on the operating-hour clock, with register covariates
    reg = obs.machines.set_index("machine_id")
    first = []
    for (mid, season), g in w[tr].groupby(["machine_id", w.season.astype(str)[tr]], sort=False):
        e = ev[(ev.machine_id == mid) & (ev.kind != "plug") & ev.ts.between(g.ts.min(), g.ts.max())]
        hours = len(g) * (1 / 6)
        if len(e):
            e = e.sort_values("ts").iloc[0]
            t_ev = (g.ts < e.ts).sum() * (1 / 6) + 1 / 12
            first.append((t_ev, e.kind, mid))
        else:
            first.append((hours, "", mid))
    fg = pd.DataFrame(first, columns=["time", "event", "machine_id"])
    fg["axial"] = (reg.architecture.astype(str).reindex(fg.machine_id) == "axial").to_numpy(float)
    fg["capacity"] = reg.cap_kgs.reindex(fg.machine_id).to_numpy(float)
    fg["review_full"] = reg.review_full.reindex(fg.machine_id).to_numpy(float)
    p2["fine_gray"] = {}
    for k in fail_kinds:
        try:
            f = fine_gray(fg[["time", "event", "axial", "capacity", "review_full"]], k)
            p2["fine_gray"][k] = {"events": f.n_events, "sub_hazard_ratios": {c: float(np.exp(v))
                                                                              for c, v in f.params.items()}}
        except Exception as err:                                  # too few events for this subsystem
            p2["fine_gray"][k] = {"events": int((fg.event == k).sum()), "error": type(err).__name__}
    timings["p2"] = round(time.time() - t0, 1)

    true_set, all_pairs = _truth_set(a.world, a.scenario)
    rec = {}
    if true_set is not None:
        unsigned = {t.rsplit(" x [", 1)[0] for t in true_set}
        found_shap_c = set(top_candidate_pairs(list(sp.pair), all_pairs, k=10))
        for name, found, truth in (("P1_product_coefficient", found_mult, true_set), ("P1_reri", found_add, true_set),
                                   ("P1_ai_norton_lagged", found_an, true_set),
                                   ("P3_shap_top10_unsigned", found_shap, unsigned),
                                   ("P3_shap_top10_candidates", found_shap_c, unsigned)):
            prec, recall = interaction_recovery(found, truth)
            rec[name] = {"found": sorted(found), "precision": prec, "recall": recall}
        rec["true"] = sorted(true_set)
        rec["rule"] = (f"truth: RERI on the next 30 minutes beyond the Bonferroni t band and at least {MIN_RERI} "
                       "in size, with its sign; methods: Bonferroni z, same size floor where on the RERI scale")
    res.update({
        "P1": {link: {k: v for k, v in d.items() if k != "fit"} for link, d in p1.items()},
        "P1_pairs_lagged": an, "pairs_on_truth_scale": sat.to_dict(orient="records"),
        "P2": p2, "P3": {"scores": p3_scores, "shap_pairs": sp.head(10).to_dict(orient="records")},
        "P4": {"rules": rule_eval}, "alarms": alarms, "interaction_recovery": rec,
        "seconds": timings, "files": files})
    if generator_files() != files:
        raise SystemExit("generator files changed during the run: rerun")
    out = ROOT / "results" / "prediction"
    out.mkdir(parents=True, exist_ok=True)
    path = out / (a.out or f"{a.world}_{a.scenario}.json")
    path.write_text(json.dumps(_clean(res), indent=1, allow_nan=False), encoding="utf-8", newline="\n")
    print("wrote", path, timings, flush=True)


if __name__ == "__main__":
    main()
