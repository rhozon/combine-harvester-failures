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
