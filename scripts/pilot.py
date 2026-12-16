"""Pilot gate: does the naive regression miss the effect of throughput on plugging while the
g-formula covers it? Writes results/pilot.json."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rotor.causal import C1_CONTROLS, C2_ADJUST, dag_adjusted, g_contrast, naive, plug_spec, window_panel
from rotor.estimands import truth_effect
from rotor.policies import StaticThroughput
from rotor.world import load_config, simulate

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", type=int, default=200)
    ap.add_argument("--seasons", type=int, default=1)
    ap.add_argument("--truth-reps", type=int, default=20)
    ap.add_argument("--boot", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    cfg = load_config(ROOT / "configs" / "world.yaml", "a")
    seasons = tuple(cfg.params["seasons"][1:1 + a.seasons])
    t0 = time.time()
    truth = truth_effect(cfg, 1000, StaticThroughput(0.9), StaticThroughput(0.7), "plugs_per_100h",
                         a.machines, a.truth_reps, seasons)
    t_truth = time.time() - t0
    obs = simulate(cfg, a.seed, None, a.machines, seasons).observed()
    panel = window_panel(obs.windows)
    c1 = naive(panel, "plug", "u", C1_CONTROLS)
    c2 = dag_adjusted(panel, "plug", "u", C2_ADJUST)
    t1 = time.time()
    c5 = g_contrast(panel, plug_spec(), lambda st: np.full(st["n"], 0.9), lambda st: np.full(st["n"], 0.7),
                    n_boot=a.boot, seed=a.seed, scale=600.0)
    t_g = time.time() - t1
    gate_c1 = abs(c1.value - truth.value) >= 0.5 * abs(truth.value) or np.sign(c1.value) != np.sign(truth.value)
    gate_c5 = c5.covers(truth.value)
    out = {
        "contrast": "StaticThroughput(0.9) - StaticThroughput(0.7)", "outcome": "plugs_per_100h",
        "machines": a.machines, "seasons": list(seasons), "observed_seed": a.seed,
        "truth": {"value": truth.value, "mcse": truth.mcse, "reps": a.truth_reps},
        "observed_plugs_per_100h": 100 * float(obs.windows.plug.sum()) / (len(obs.windows) / 6),
        "C1": c1.__dict__, "C2": c2.__dict__, "C5": c5.__dict__,
        "gate": {"c1_misses": bool(gate_c1), "c5_covers": bool(gate_c5), "pass": bool(gate_c1 and gate_c5)},
        "runtime_s": {"truth": round(t_truth, 1), "g_formula_with_bootstrap": round(t_g, 1)},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "pilot.json").write_text(json.dumps(out, indent=2, default=list), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("truth", "C1", "C2", "C5", "gate", "runtime_s")}, indent=1, default=list))


if __name__ == "__main__":
    main()
