"""Day-level operating rules: a menu of actions, the features a rule may read, exhaustive depth-2 trees."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .policies import Joint, StartAt, StaticThroughput, WaitDew
from .types import Rule

FEATURES = ("rain_forecast", "soy", "straw_10h", "days_into_window", "axial", "power_class")


@dataclass
class RuleClass:
    """The actions a rule chooses among, as policies, and the day features it may split on."""
    actions: dict
    features: tuple = FEATURES
    n_cuts: int = 8
    name: str = "operation"
    meta: dict = field(default_factory=dict)


def operation_rules() -> RuleClass:
    """Start and feed choices for the day: push (08:00, 90% of capacity), steady and careful (wait for the
    dew, 80% or 70%)."""
    return RuleClass({"push": Joint(StartAt(8.0), StaticThroughput(0.9)),
                      "steady": Joint(WaitDew(17.0), StaticThroughput(0.8)),
                      "careful": Joint(WaitDew(17.0), StaticThroughput(0.7))})


def day_features(state: dict, slot_hours: np.ndarray) -> dict:
    """Features of each machine-day known before work starts, from the day-level policy state."""
    j10 = int(np.argmin(np.abs(slot_hours - 10.0)))
    return {"rain_forecast": np.asarray(state["rain_forecast"], float),
            "soy": (np.asarray(state["crop"]) == 0).astype(float),
            "straw_10h": np.asarray(state["expected_straw"])[:, j10],
            "days_into_window": np.asarray(state["days_into_window"], float),
            "axial": np.asarray(state["axial"], float),
            "power_class": np.asarray(state["power_class"], float)}


_SHARED_AXES = ("slot_hours",)          # indexed by time slot, not by machine


def _subset(state: dict, idx: np.ndarray, n: int) -> dict:
    out = {}
    for k, v in state.items():
        if k in _SHARED_AXES:
            out[k] = v
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            out[k] = v[idx]
        elif isinstance(v, dict):
            out[k] = _subset(v, idx, n)
        elif callable(v):
            out[k] = (lambda f: (lambda q: np.asarray(f(q))[idx]))(v)
        else:
            out[k] = v
    return out


class RulePolicy:
    """Apply a rule: each machine-day takes the action its features point to, for the whole day."""

    def __init__(self, rule: Rule, rule_class: RuleClass):
        self.rule, self.rc = rule, rule_class
        self.policies = [rule_class.actions[a] for a in rule.actions]
        self._act = np.zeros(0, int)

    def _dispatch(self, state: dict, act: np.ndarray, defaults: dict) -> dict:
        n = len(act)
        out: dict = {}
        for a in np.unique(act):
            idx = np.flatnonzero(act == a)
            over = self.policies[a](_subset(state, idx, n))
            for k, v in over.items():
                if k not in out:
                    base = defaults.get(k, state.get(k))
                    out[k] = np.array(base, float, copy=True) if base is not None else np.full(n, np.nan)
                out[k][idx] = v
        return out

    def __call__(self, state: dict) -> dict:
        if state["level"] == "day":
            mid = np.asarray(state["machine_id"])
            act = self.rule.assign(day_features(state, state["slot_hours"]))
            if len(self._act) <= mid.max():
                self._act = np.concatenate([self._act, np.zeros(mid.max() + 1 - len(self._act), int)])
            self._act[mid] = act
            return self._dispatch(state, act, {})
        if state["level"] == "window":
            act = self._act[np.asarray(state["machine_id"])]
            return self._dispatch(state, act, {"throughput_target": state["natural"]["throughput_target"]})
        return {}

    def __repr__(self) -> str:
        return f"RulePolicy({self.rule.describe()})"


def _cuts(x: np.ndarray, n_cuts: int) -> np.ndarray:
    u = np.unique(x)
    if len(u) <= n_cuts + 1:
        return u[:-1]
    return np.unique(np.quantile(x, np.arange(1, n_cuts + 1) / (n_cuts + 1)))


def best_tree(scores: np.ndarray, X: dict, actions: tuple, depth: int = 2, n_cuts: int = 8) -> tuple[Rule, float]:
    """Exhaustive search for the depth-1 or depth-2 tree that maximises the summed score of the chosen action.

    `scores` is n x actions (higher is better). Returns the rule and its in-sample mean score."""
    scores = np.asarray(scores, float)
    splits = [(f, t, np.asarray(X[f], float) <= t) for f in X for t in _cuts(np.asarray(X[f], float), n_cuts)]

    def best_leaf(mask):
        s = scores[mask].sum(axis=0)
        return int(np.argmax(s)), float(s.max()) if mask.any() else 0.0

    def best_child(mask):
        a, v = best_leaf(mask)
        best = (splits[0][0], np.inf, a, a, v)
        if depth < 2:
            return best
        for f, t, m in splits:
            al, vl = best_leaf(mask & m)
            ar, vr = best_leaf(mask & ~m)
            if vl + vr > best[4] + 1e-12:
                best = (f, t, al, ar, vl + vr)
        return best

    top = None
    for f, t, m in splits:
        L, R = best_child(m), best_child(~m)
        v = L[4] + R[4]
        if top is None or v > top[0] + 1e-12:
            top = (v, Rule((f, L[0], R[0]), (float(t), float(L[1]), float(R[1])), (L[2], L[3], R[2], R[3]),
                           tuple(actions)))
    a, v = best_leaf(np.ones(len(scores), bool))
    if top is None or v >= top[0] - 1e-12:
        f = next(iter(X))
        return Rule((f, f, f), (np.inf, np.inf, np.inf), (a, a, a, a), tuple(actions)), v / len(scores)
    return top[1], top[0] / len(scores)
