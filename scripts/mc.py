"""Monte Carlo study: each replication simulates one observed fleet, runs the causal estimators on it and saves
its estimates; performance against the truth by intervention comes at the end.

    python -m scripts.mc --scenario a --reps 100 --heavy-reps 30 --out $COMBINE_DATA/mc --resume
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def run_reps(one, reps, out_dir: Path, n_jobs: int = 1) -> pd.DataFrame:
    """Run `one(rep)` for every rep without a checkpoint in `out_dir`, saving rep_NNNN.json each; return every
    rep's rows (old and new) with a rep column."""
    from joblib import Parallel, delayed
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def path(r):
        return out_dir / f"rep_{r:04d}.json"

    def work(r):
        rows = one(r)
        tmp = path(r).with_suffix(".tmp")
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        tmp.replace(path(r))
        return r

    todo = [r for r in reps if not path(r).exists()]
    if todo:
        Parallel(n_jobs=n_jobs)(delayed(work)(r) for r in todo)
    frames = [pd.DataFrame(json.loads(path(r).read_text(encoding="utf-8"))).assign(rep=r) for r in reps]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


SCENARIOS = ("a", "b", "c", "d", "e", "f", "fire")
SEED0 = {s: 200_000 + 10_000 * i for i, s in enumerate(SCENARIOS)}
FAST = ("C1", "C2", "C3", "C4", "C8", "C9")
HEAVY = ("C5", "C6", "C7")


def _rows(method, estimand, est):
    return {"method": method, "estimand": estimand, "value": float(est.value),
            "lo": float(est.ci[0]), "hi": float(est.ci[1]), "se": float(est.se)}


def timed_fit(name: str, fn, rows: list, secs: dict, warns: dict) -> None:
    """Run one method's fit, time it and keep its warnings: each distinct one once, with a count when repeated.
    A failed fit is a result, kept as a NaN row with the error. The process's warning filters are left as found."""
    import time
    import warnings
    from collections import Counter

    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = fn()
        except Exception as e:
            out = [{"method": name, "estimand": "error", "value": float("nan"), "lo": float("nan"),
                    "hi": float("nan"), "se": float("nan"), "error": repr(e)[:300]}]
    secs[name] = round(time.time() - t0, 1)
    seen = Counter(f"{w.category.__name__}: {str(w.message)[:200]}" for w in caught)
    if seen:
        warns[name] = [m if k == 1 else f"{m} (x{k})" for m, k in seen.items()]
    rows.extend(out)


def one_rep(scenario: str, rep: int, machines: int, heavy: bool, boot: int, forest_rows: int,
            methods: tuple[str, ...] | None = None) -> list[dict]:
    """Every method's estimates on one observed fleet. Fast methods run on every rep, heavy ones when asked."""
    import numpy as np

    from rotor.causal import (C1_CONTROLS, C2_ADJUST, causal_forest, dag_adjusted, dml, fixed_effects, g_contrast,
                              iv, msm_ipw, naive, plug_spec, target_trial, window_panel)
    from rotor.world import load_config, simulate
    from scripts.run_causal import NUMERIC_ADJUST, _machine_seasons
    from scripts.truth import ROOT
    want = set(methods or FAST + (HEAVY if heavy else ()))
    seed = SEED0[scenario] + rep
    cfg = load_config(ROOT / "configs" / "world.yaml", scenario)
    obs = simulate(cfg, seed, None, machines, None).observed()
    panel = window_panel(obs.windows)
    ms = _machine_seasons(obs)
    rows, secs, warns = [], {}, {}

    def timed(name, fn):
        timed_fit(name, fn, rows, secs, warns)

    th = "throughput"
    if "C1" in want:
        timed("C1", lambda: [_rows("C1", th, naive(panel, "plug", "u", C1_CONTROLS))])
    if "C2" in want:
        timed("C2", lambda: [_rows("C2", th, dag_adjusted(panel, "plug", "u", C2_ADJUST))])
    if "C3" in want:
        timed("C3", lambda: [_rows("C3", th, fixed_effects(panel, "plug", "u", ("machine_id", "operator_id"),
                                                           NUMERIC_ADJUST))])
    if "C4" in want:
        timed("C4", lambda: [_rows("C4", th, msm_ipw(panel, "plug", "u", NUMERIC_ADJUST, seq="seq", order="pos")),
                             _rows("C4_untruncated", th, msm_ipw(panel, "plug", "u", NUMERIC_ADJUST, seq="seq",
                                                                 order="pos", truncate=(0.0, 1.0)))])
    hist = ["cap_kgs", "group_size", "axial", "power_class", "auto_feed_capable", "dealer_km"]
    ctrl = ["axial", "power_class"]
    if "C8" in want:
        timed("C8", lambda: [_rows("C8", "review", target_trial(ms.assign(review_day=0.0), "downtime_per_100h",
                                                                ("full", "partial"), 30, hist, weight="hours",
                                                                n_boot=50, seed=seed))])
    if "C9" in want:
        timed("C9", lambda: [
            _rows("C9_valid", "review", iv(ms, "downtime_per_100h", "review_full", "dealer_shortage", "2sls", ctrl,
                                           levels=(1.0, 0.0))),
            _rows("C9_invalid", "review", iv(ms, "downtime_per_100h", "review_full", "dealer_km", "2sls", ctrl,
                                             levels=(1.0, 0.0)))])
    if "C5" in want:
        timed("C5", lambda: [_rows("C5", th, g_contrast(panel, plug_spec(), lambda st: np.full(st["n"], 0.9),
                                                        lambda st: np.full(st["n"], 0.7), n_boot=boot, seed=seed,
                                                        scale=600.0))])
    if "C6" in want:
        timed("C6", lambda: [_rows("C6", th, dml(panel, "plug", "u", NUMERIC_ADJUST, seed=seed))])
    if "C7" in want:
        def c7():
            from rotor.causal import _numeric
            sub = panel.sample(min(forest_rows, len(panel)), random_state=seed)
            fit = causal_forest(sub, "plug", "u", NUMERIC_ADJUST, ["soy", "axial"], seed=seed)
            X = _numeric(fit.frame, ["soy", "axial"])
            lo, hi = fit.model.ate_interval(X, alpha=0.05)
            out = [{"method": "C7", "estimand": th, "value": float(fit.frame.cate.mean() * 120.0),
                    "lo": float(lo * 120.0), "hi": float(hi * 120.0), "se": float("nan")}]
            cells = fit.frame.groupby(["soy", "axial"]).cate.agg(["mean", "size"]).reset_index()
            for c in cells.itertuples():
                out.append({"method": "C7", "estimand": f"cell_soy{int(c.soy)}_axial{int(c.axial)}",
                            "value": float(c.mean * 120.0), "lo": float("nan"), "hi": float("nan"),
                            "se": float("nan"), "n": int(c.size)})
            return out
        timed("C7", c7)
    for r in rows:
        r["seconds"] = secs.get(r["method"].split("_")[0], None)
    rows.append({"method": "_meta", "estimand": "seconds", "value": float("nan"), "lo": float("nan"),
                 "hi": float("nan"), "se": float("nan"), "seconds_by_method": secs, "warnings_by_method": warns,
                 "windows": int(len(panel))})
    return rows


def truth_table(world: str, scenario: str) -> "pd.DataFrame":
    """The E2 truths the estimators target, and the crop x architecture cells of E3 for the forest."""
    import numpy as np

    from scripts.truth import ROOT, SHARED
    sc = SHARED.get(scenario, scenario)
    base = ROOT / "results" / "truth" / world
    t = pd.read_json(base / f"e2_{sc}.json")
    rows = []
    for name, contrast, outcome in (("throughput", "throughput_0.9_vs_0.7", "plugs_per_100h"),
                                    ("review", "review_full_vs_partial", "downtime_per_100h")):
        r = t[(t.contrast == contrast) & (t.outcome == outcome)]
        rows.append({"scenario": scenario, "estimand": name, "value": float(r.value.iloc[0]),
                     "mcse": float(r.mcse.iloc[0])})
    e3 = base / f"e3_{sc}.json"
    if e3.exists():
        t3 = pd.read_json(e3)
        for (crop, arch), g in t3.groupby(["crop", "architecture"]):
            rows.append({"scenario": scenario,
                         "estimand": f"cell_soy{int(crop == 'soy')}_axial{int(arch == 'axial')}",
                         "value": float(np.average(g.value, weights=g.n)),
                         "mcse": float(np.sqrt(np.average(g.mcse ** 2, weights=g.n)))})
    return pd.DataFrame(rows)


def result_name(world: str, scenario: str, machines: int) -> str:
    """The checkpoint folder and result file share one name: world, scenario and fleet per replication."""
    return f"{world}_{scenario}_m{machines}.json"


def main(argv=None):
    import argparse
    import os
    import time

    from rotor.perf import performance
    from scripts.truth import ROOT, generator_files
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="world-v1")
    ap.add_argument("--scenario", required=True, choices=SCENARIOS)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--heavy-reps", type=int, default=30)
    ap.add_argument("--machines", type=int, default=None)
    ap.add_argument("--boot", type=int, default=20)
    ap.add_argument("--forest-rows", type=int, default=300_000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(os.environ.get("COMBINE_DATA", str(ROOT / "data")), "mc"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--results", default=str(ROOT / "results" / "mc"))
    a = ap.parse_args(argv)
    machines = a.machines or (40 if a.scenario == "f" else 400)
    files = generator_files()
    tag = result_name(a.world, a.scenario, machines).removesuffix(".json")
    out = Path(a.out) / tag
    stamp = out / "files.json"
    if out.exists() and not a.resume and any(out.glob("rep_*.json")):
        raise SystemExit(f"{out} holds checkpoints: pass --resume or remove it")
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != files:
        raise SystemExit("generator files differ from the checkpoints' run")
    out.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(files, indent=1), encoding="utf-8")
    t0 = time.time()
    fast = run_reps(lambda r: one_rep(a.scenario, r, machines, r < a.heavy_reps, a.boot, a.forest_rows),
                    range(a.reps), out, n_jobs=a.jobs)
    if generator_files() != files:
        raise SystemExit("generator files changed during the run: rerun")
    est = fast[~fast.method.str.startswith("_") & (fast.estimand != "error")].assign(scenario=a.scenario)
    perf = performance(est, truth_table(a.world, a.scenario))
    meta = fast[fast.method == "_meta"]
    errors = fast[fast.estimand == "error"]
    res = {"world": a.world, "scenario": a.scenario, "machines": machines, "reps": a.reps,
           "heavy_reps": a.heavy_reps, "boot": a.boot, "forest_rows": a.forest_rows, "files": files,
           "performance": json.loads(perf.to_json(orient="records")),
           "errors": json.loads(errors.to_json(orient="records")),
           "seconds_per_rep": json.loads(pd.DataFrame(list(meta.seconds_by_method)).describe().to_json()),
           "wall_seconds": round(time.time() - t0, 1)}
    Path(a.results).mkdir(parents=True, exist_ok=True)
    (Path(a.results) / result_name(a.world, a.scenario, machines)).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(perf.to_string(), flush=True)


if __name__ == "__main__":
    main()
