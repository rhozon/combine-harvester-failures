"""Policy learning: doubly robust scores per action, an exhaustive depth-2 rule on them (Athey and Wager
2021), the rule's value in the generator, and its regret against the oracle rule."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .estimands import _run, outcomes
from .rules import RulePolicy, best_tree
from .types import Rule


def dr_scores(df: pd.DataFrame, outcome: str, action: str, covariates: list[str], n_actions: int,
              groups: str = "machine_id", folds: int = 5, clip: float = 0.02, seed: int = 0) -> np.ndarray:
    """n x actions doubly robust scores mu_a(x) + 1{A=a}(y - mu_a(x)) / pi_a(x), with outcome and action
    models (LightGBM) cross-fitted over folds of machines."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    X = df[covariates].to_numpy(float)
    A = df[action].to_numpy(int)
    y = df[outcome].to_numpy(float)
    mu = np.zeros((len(df), n_actions))
    pi = np.zeros((len(df), n_actions))
    kw = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, random_state=seed,
              n_jobs=4, verbose=-1)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, df[groups].to_numpy()):
        clf = lgb.LGBMClassifier(**kw).fit(X[tr], A[tr])
        p = np.zeros((len(te), n_actions))
        p[:, clf.classes_] = clf.predict_proba(X[te])
        pi[te] = p
        for a in range(n_actions):
            m = A[tr] == a
            reg = lgb.LGBMRegressor(**kw).fit(X[tr][m], y[tr][m])
            mu[te, a] = reg.predict(X[te])
    pi = np.clip(pi, clip, 1.0)
    G = mu.copy()
    G[np.arange(len(df)), A] += (y - mu[np.arange(len(df)), A]) / pi[np.arange(len(df)), A]
    return G


def policy_tree(scores: np.ndarray, X: dict, depth: int = 2, actions: tuple | None = None,
                n_cuts: int = 8) -> tuple[Rule, float]:
    """The depth-`depth` rule with the highest mean score (exhaustive over `n_cuts` quantile cuts)."""
    actions = actions or tuple(str(a) for a in range(np.asarray(scores).shape[1]))
    return best_tree(scores, X, actions, depth=depth, n_cuts=n_cuts)


def rule_value_on(rule: Rule, X: dict, mean: np.ndarray) -> float:
    """Mean of the true per-row outcome under the rule, when every action's mean is known (toy data)."""
    a = rule.assign(X)
    return float(np.mean(mean[np.arange(len(a)), a]))


def value(rule: Rule, rule_class, cfg, seed: int, n_machines: int | None = None,
          seasons: tuple[str, ...] | None = None) -> dict:
    """The rule run in the generator: hours stopped, sacks lost, hectares per hour and hectare-equivalents."""
    w = _run(cfg, seed, RulePolicy(rule, rule_class), n_machines, seasons)
    return outcomes(w, cfg)


def regret(rule_value: float, oracle_value: float) -> float:
    """How much the oracle rule gains over the learned one (same units, higher is better)."""
    return float(oracle_value - rule_value)
