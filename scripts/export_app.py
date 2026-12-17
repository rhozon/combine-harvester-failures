"""Write app/data.json and the 20-machine CSV sample from results/. Every number on the page comes from here.

    python -m scripts.export_app [--world world-v1] [--scenario a] [--mc-dir results/mc]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rotor.export import (cab_params, decisions_section, e1_section, methods_section, quality_section,
                          sample_csv, strict_json)
from rotor.world import load_config

ROOT = Path(__file__).resolve().parents[1]
MC_ORDER = ("a", "b", "c", "d", "e", "f", "fire")
SAMPLE_SEASON = "2023/24"                  # one season, gzipped: about 4 MB to download
SAMPLE = "sample-20-machines.csv.gz"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _mc_files(mc_dir: Path, world: str) -> list[dict]:
    out = []
    for sc in MC_ORDER:
        hits = sorted(mc_dir.glob(f"{world}_{sc}_m*.json")) + sorted(mc_dir.glob(f"{sc}.json"))
        if hits:
            out.append(json.loads(hits[0].read_text(encoding="utf-8")))
    return out


def build(world: str, scenario: str, mc_dir: Path, out: Path) -> dict:
    cfg = load_config(ROOT / "configs" / "world.yaml", scenario)
    truth = ROOT / "results" / "truth" / world
    pred = _read(ROOT / "results" / "prediction" / f"{world}_{scenario}.json")
    causal = _read(ROOT / "results" / "causal" / f"{world}_{scenario}.json") or {}
    data = {
        "world": world, "scenario": scenario,
        "cab": cab_params(cfg, ROOT),
        "e1": e1_section(_read(truth / f"e1_{scenario}.json"), pred["pairs_on_truth_scale"],
                         pred["interaction_recovery"]["true"]),
        "decisions": decisions_section(_read(truth / f"e2_{scenario}.json"), _read(truth / f"e4_{scenario}.json"),
                                       causal.get("policy")),
        "methods": methods_section(_mc_files(mc_dir, world)),
        "quality": quality_section(causal.get("etl_bias")),
        "sample": SAMPLE,
    }
    out.mkdir(parents=True, exist_ok=True)
    sample_csv(cfg, out / SAMPLE, seasons=(SAMPLE_SEASON,))
    (out / "data.json").write_text(strict_json(data), encoding="utf-8", newline="\n")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="world-v1")
    ap.add_argument("--scenario", default="a")
    ap.add_argument("--mc-dir", default=str(ROOT / "results" / "mc"))
    ap.add_argument("--out", default=str(ROOT / "app"))
    a = ap.parse_args(argv)
    d = build(a.world, a.scenario, Path(a.mc_dir), Path(a.out))
    print("pairs", len(d["e1"]["pairs"]), "rules", len(d["decisions"]["rules"]),
          "mc rows", len(d["methods"]["rows"]), "quality rows", len(d["quality"]["rows"]))


if __name__ == "__main__":
    main()
