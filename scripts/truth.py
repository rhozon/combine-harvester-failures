"""Truth by intervention for E1 to E4, per scenario, frozen under results/truth/<world>/.

    python -m scripts.truth --world world-v1

Scenario d changes only which windows reach the data team and scenario f only the fleet size, so both
share scenario a's truth (the estimands are defined on the machines' population, before observation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from rotor.estimands import (concave_dry_interaction, knife_arms, null_pairs, planted_trios, reri_from_arms,
                             truth_arms, truth_e1, truth_e2, truth_e3, truth_e4)
from rotor.policies import (AutoFeed, BlowEvery, Joint, ObservedPolicy, ReduceOnPressure, Review, RotorRpm, StartAt,
                            StaticThroughput, WaitDew)
from rotor.rules import operation_rules
from rotor.world import load_config, simulate

ROOT = Path(__file__).resolve().parent.parent
E1_SENSORS = ("rotor_pressure", "belt_slip", "grain_moisture", "throughput_ratio", "coolant_c", "screen_clog",
              "oil_kpa", "engine_rpm")
KINDS = ("belt", "bearing", "engine_cooling", "knife", "hydrostatic", "concave", "fire")
E2_OUTCOMES = (["plugs_per_100h"] + [f"p_fail_season_{k}" for k in KINDS]
               + ["downtime_per_100h", "loss_sc_ha", "area_ha_h", "rmst_first_failure", "ha_equiv"])
E3_BY = ["crop", "straw_tercile", "green_tercile", "architecture"]
SHARED = {"d": "a", "f": "a"}


def contrasts() -> dict:
    return {
        "throughput_0.9_vs_0.7": (StaticThroughput(0.9), StaticThroughput(0.7)),
        "wait_dew_vs_start_8h": (WaitDew(17.0), StartAt(8.0)),
        "blow_4h_vs_10h": (BlowEvery(4.0), BlowEvery(10.0)),
        "auto_on_vs_off": (AutoFeed(True), AutoFeed(False)),
        "review_full_vs_partial": (Review(True), Review(False)),
        "rotor_rpm_high_vs_low": (RotorRpm(100.0), RotorRpm(-100.0)),
        "joint_vs_observed": (Joint(WaitDew(17.0), StaticThroughput(0.8), AutoFeed(True)), ObservedPolicy()),
        "reduce_on_pressure_vs_observed": (ReduceOnPressure(0.9, 0.2), ObservedPolicy()),
    }


def generator_files() -> dict:
    """The generator and estimand modules this run loads (rotor.* in sys.modules), plus its inputs."""
    mods = [m for n, m in sys.modules.items() if (n == "rotor" or n.startswith("rotor.")) and getattr(m, "__file__", None)]
    files = sorted({Path(m.__file__).resolve() for m in mods}) + [ROOT / "configs" / "world.yaml",
                                                                  ROOT / "configs" / "calendar.yaml",
                                                                  ROOT / "public" / "weather_daily.csv"]
    return {str(f.resolve().relative_to(ROOT.resolve())).replace("\\", "/"):
            hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in files}


def _changed(before: dict, now: dict) -> list[str]:
    return [k for k, v in before.items() if now.get(k) != v]


def _write(df: pd.DataFrame, path: Path):
    path.write_text(df.to_json(orient="records", indent=1, double_precision=10), encoding="utf-8", newline="\n")


def _json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="world-v1")
    ap.add_argument("--scenarios", default="a,b,c,e,fire")
    ap.add_argument("--machines", type=int, default=400)
    ap.add_argument("--e1-reps", type=int, default=10)
    ap.add_argument("--e2-reps", type=int, default=4)
    ap.add_argument("--e3-reps", type=int, default=4)
    ap.add_argument("--e4-reps", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", default="e1,e2,e3,e4,planted")
    ap.add_argument("--resume", action="store_true", help="skip pieces an interrupted run of the same generator wrote")
    a = ap.parse_args(argv)
    out = ROOT / "results" / "truth" / a.world
    out.mkdir(parents=True, exist_ok=True)
    files = generator_files()                       # the generator as it stands when the run starts
    old = json.loads((out / "manifest.json").read_text(encoding="utf-8")) if (out / "manifest.json").exists() else {}
    if old and _changed(old["files"], files):
        raise SystemExit(f"generator files changed since the earlier truth run ({_changed(old['files'], files)}): "
                         "start a new world version")
    only = set(a.only.split(","))
    timings = dict(old.get("seconds", {}))
    done = set(old.get("done", [])) if a.resume else set()
    common = dict(n_machines=a.machines, seasons=None)

    def record(piece: str, seconds: float, complete: bool = False):
        """The manifest after every piece, so an interrupted run can resume with the same generator."""
        timings[piece] = round(seconds, 1)
        done.add(piece)
        _json({"world": a.world, "files": files, "args": vars(a), "seconds": timings, "done": sorted(done),
               "complete": complete, "shared_truth": SHARED, "python": platform.python_version(),
               "numpy": np.__version__, "pandas": pd.__version__}, out / "manifest.json")

    def todo(piece: str, kind: str) -> bool:
        return kind in only and piece not in done

    for sc in a.scenarios.split(","):
        cfg = load_config(ROOT / "configs" / "world.yaml", sc)
        t0 = time.time()
        if todo(f"e1_{sc}", "e1"):
            pairs = list(dict.fromkeys(list(combinations(E1_SENSORS, 2)) + null_pairs(cfg)
                                       + list(planted_trios(cfg).values())))
            e1 = truth_e1(cfg, 10_000, pairs, ("plug_30min", "fail_50h"), n_rep=a.e1_reps, n_jobs=a.jobs, **common)
            _write(e1, out / f"e1_{sc}.json")
            record(f"e1_{sc}", time.time() - t0)
        if todo(f"e2_{sc}", "e2"):
            t0 = time.time()
            e2 = truth_e2(cfg, 20_000, contrasts(), E2_OUTCOMES, n_rep=a.e2_reps, n_jobs=a.jobs, **common)
            _write(e2, out / f"e2_{sc}.json")
            record(f"e2_{sc}", time.time() - t0)
        if todo(f"e3_{sc}", "e3"):
            t0 = time.time()
            c = contrasts()
            jobs3 = min(a.jobs, 3)                     # each job holds two fleets at once
            e3 = truth_e3(cfg, 30_000, c["throughput_0.9_vs_0.7"], E3_BY, "plug", n_rep=a.e3_reps, n_jobs=jobs3,
                          **common)
            _write(e3.assign(contrast="throughput_0.9_vs_0.7", outcome="plug"), out / f"e3_{sc}.json")
            if sc == "a":
                b = truth_e3(cfg, 31_000, c["blow_4h_vs_10h"], ["crop", "daypart", "air"], "engine_cooling",
                             n_rep=a.e3_reps, n_jobs=jobs3, **common)
                _write(b.assign(contrast="blow_4h_vs_10h", outcome="engine_cooling"), out / "e3_a_blow.json")
            record(f"e3_{sc}", time.time() - t0)
        if todo(f"e4_{sc}", "e4"):
            t0 = time.time()
            r = truth_e4(cfg, 40_000, operation_rules(), n_rep=a.e4_reps, n_jobs=a.jobs, **common)
            _json({"rule": r.rule.describe(), "features": list(r.rule.features),
                   "thresholds": [t if np.isfinite(t) else None for t in r.rule.thresholds],
                   "leaves": [int(x) for x in r.rule.leaves], "actions": list(r.rule.actions),
                   "value": r.value, "constant_values": r.constant_values, "mcse": r.mcse,
                   "train_per_machine_day": r.train_per_day}, out / f"e4_{sc}.json")
            record(f"e4_{sc}", time.time() - t0)
        if sc == "a" and todo("planted_a", "planted"):
            t0 = time.time()
            t = truth_arms(cfg, 50_000, knife_arms(), ["p_fail_season_knife"], n_rep=6, n_jobs=a.jobs, **common)
            knife, knife_se = reri_from_arms(t, "p_fail_season_knife")
            cd = concave_dry_interaction(simulate(cfg, 50_500, None, a.machines, None), cfg)
            _json({"knife_low_x_stones_x_fast": {
                       "reri": knife, "mcse": knife_se, "outcome": "p_fail_season_knife",
                       "arms": {str(k): float(v) for k, v in t.groupby("arm").p_fail_season_knife.mean().items()}},
                   "concave_worn_x_dry_grain": cd}, out / "planted_a.json")
            record("planted_a", time.time() - t0)
        print(sc, {k: v for k, v in timings.items() if k.endswith(f"_{sc}")}, flush=True)
    if _changed(files, generator_files()):
        raise SystemExit(f"generator files changed during the run ({_changed(files, generator_files())}): rerun")
    record("end", 0.0, complete=True)


if __name__ == "__main__":
    main()
