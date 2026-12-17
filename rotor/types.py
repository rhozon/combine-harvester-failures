"""Result containers shared by estimands and estimators."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Truth:
    value: float
    mcse: float


@dataclass
class Est:
    value: float
    se: float
    ci: tuple[float, float]
    note: str = ""

    def covers(self, truth: float) -> bool:
        return bool(self.ci[0] <= truth <= self.ci[1])


@dataclass
class GModels:
    """Fitted pieces of the parametric g-formula: outcome model, state model and its residuals."""
    spec: object
    beta_y: np.ndarray
    beta_l: np.ndarray
    resid_l: np.ndarray
    family: str
    columns: list = field(default_factory=list)
    state_range: tuple = (float("-inf"), float("inf"))   # simulated state is kept inside it


@dataclass
class Rule:
    """A depth-2 decision tree over day-level features: the root splits on features[0] <= thresholds[0];
    the left child on features[1], the right child on features[2]. leaves = actions for left-left,
    left-right, right-left, right-right (a depth-1 rule repeats the root split in both children)."""
    features: tuple
    thresholds: tuple
    leaves: tuple
    actions: tuple

    def assign(self, X: dict) -> np.ndarray:
        f, t, lv = self.features, self.thresholds, np.asarray(self.leaves)
        root = np.asarray(X[f[0]], float) <= t[0]
        left = np.asarray(X[f[1]], float) <= t[1]
        right = np.asarray(X[f[2]], float) <= t[2]
        return np.where(root, np.where(left, lv[0], lv[1]), np.where(right, lv[2], lv[3]))

    def describe(self) -> str:
        a = self.actions
        return (f"if {self.features[0]} <= {self.thresholds[0]:g}: "
                f"({self.features[1]} <= {self.thresholds[1]:g} ? {a[self.leaves[0]]} : {a[self.leaves[1]]}) "
                f"else: ({self.features[2]} <= {self.thresholds[2]:g} ? {a[self.leaves[2]]} : {a[self.leaves[3]]})")


@dataclass
class OracleResult:
    """Best depth-2 rule found on the generator's own per machine-day outcomes, and its simulated value."""
    rule: Rule
    value: dict                      # outcome -> value of the rule, simulated on fresh seeds
    constant_values: dict            # action -> hectare-equivalents when every machine-day takes it
    mcse: float                      # Monte Carlo SE of (rule - best constant) in hectare-equivalents
    train_per_day: float = float("nan")   # in-sample mean hectare-equivalents per machine-day
