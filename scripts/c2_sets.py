"""The causal-graph estimate (C2) under several adjustment sets, on the same 400-machine fleet as run_causal:
the set the estimators use, that set plus the observed variables the causal graph also lists, and, as an oracle
no real fleet has, the graph set plus the hidden crop state or the hidden operator and farm-group management.

Writes results/causal/<world>_<scenario>_c2_sets.json.

    python -m scripts.c2_sets --world world-v1 --scenario a
"""
import argparse
import json
import time

import numpy as np

from rotor.causal import C2_ADJUST, dag_adjusted, window_panel
from rotor.world import load_config, simulate
from scripts.run_causal import _clean, _truth
from scripts.truth import ROOT, generator_files

GRAPH_EXTRA = ["auto_feed", "dealer_km", "rain_mm", "yield_n"]     # in the graph's set, left out of C2_ADJUST
CROP_STATE = ["straw_moisture", "green_stem"]                        # hidden
OPERATOR = ["skill", "management"]                                   # hidden


def variants(shipped: list) -> dict:
    def add(base, more):
        return base + [c for c in more if c not in base]

    s = list(shipped)
    g = add(s, GRAPH_EXTRA)
    return {"shipped": s, "auto_feed": add(s, ["auto_feed"]), "graph": g,
            "graph_crop_state": add(g, CROP_STATE), "graph_operator": add(g, OPERATOR),
            "graph_all_hidden": add(g, CROP_STATE + OPERATOR)}


def panel_with_extras(world, obs):
    """window_panel of the observed windows, plus the graph's other observed variables and the hidden state of the
    same windows (joined on machine and time from the full world)."""
    p = window_panel(obs.windows)
    w = obs.windows.sort_values(["machine_id", "ts"]).reset_index(drop=True)
    hidden = world.windows[["machine_id", "ts", "straw_moisture", "green_stem", "skill"]]
    x = w[["machine_id", "ts", "auto_feed", "rain_mm"]].merge(hidden, on=["machine_id", "ts"], how="left")
    if len(x) != len(p) or not np.array_equal(x.machine_id.to_numpy(), p.machine_id.to_numpy()):
        raise SystemExit("observed and full windows do not line up")
    for c in ("auto_feed", "rain_mm", "straw_moisture", "green_stem", "skill"):
        p[c] = x[c].to_numpy(float)
    m = world.machines.set_index("machine_id")
    p["dealer_km"] = p.machine_id.map(m.dealer_km).to_numpy(float)
    p["management"] = p.machine_id.map(m.management).to_numpy(float)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="world-v1")
    ap.add_argument("--scenario", default="a")
    ap.add_argument("--machines", type=int, default=400)
    ap.add_argument("--seed", type=int, default=70_000)            # the seed of run_causal
    a = ap.parse_args(argv)
    t0 = time.time()
    files = generator_files()
    cfg = load_config(ROOT / "configs" / "world.yaml", a.scenario)
    world = simulate(cfg, a.seed, None, a.machines, None)
    p = panel_with_extras(world, world.observed())
    del world
    res = {"world": a.world, "scenario": a.scenario, "machines": a.machines, "seed": a.seed,
           "truth": _truth(a.world, a.scenario, "throughput_0.9_vs_0.7", "plugs_per_100h"), "variants": {}}
    for name, adj in variants(C2_ADJUST).items():
        res["variants"][name] = {"adjust": adj, **_clean(dag_adjusted(p, "plug", "u", adj))}
        print(name, round(res["variants"][name]["value"], 3), flush=True)
    if generator_files() != files:
        raise SystemExit("generator files changed during the run: rerun")
    res["files"] = files
    res["seconds"] = round(time.time() - t0, 1)
    path = ROOT / "results" / "causal" / f"{a.world}_{a.scenario}_c2_sets.json"
    path.write_text(json.dumps(_clean(res), indent=1, allow_nan=False), encoding="utf-8", newline="\n")
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
