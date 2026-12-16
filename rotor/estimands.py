"""Truth by intervention: run each policy on the whole fleet with the same draws and compare."""
from __future__ import annotations

from typing import Callable

import numpy as np
from joblib import Parallel, delayed

from .types import Truth
from .world import World, WorldConfig, simulate


def plugs_per_100h(w: World) -> float:
    win = w.windows
    return 100.0 * float(win.plug.sum()) / max(len(win) / 6.0, 1e-9)


OUTCOMES: dict[str, Callable[[World], float]] = {"plugs_per_100h": plugs_per_100h}


def _one(cfg, s, pa, pb, outcome, n_machines, seasons):
    f = OUTCOMES[outcome]
    return f(simulate(cfg, s, pa, n_machines, seasons)) - f(simulate(cfg, s, pb, n_machines, seasons))


def truth_effect(cfg: WorldConfig, seed: int, policy_a, policy_b, outcome: str, n_machines: int, n_rep: int,
                 seasons: tuple[str, ...] | None = None, n_jobs: int = -1) -> Truth:
    """Mean over `n_rep` fleets (seeds seed..seed+n_rep-1) of outcome(policy_a) - outcome(policy_b)."""
    diffs = Parallel(n_jobs=n_jobs)(delayed(_one)(cfg, seed + r, policy_a, policy_b, outcome, n_machines, seasons)
                                    for r in range(n_rep))
    d = np.asarray(diffs, float)
    return Truth(float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"))
