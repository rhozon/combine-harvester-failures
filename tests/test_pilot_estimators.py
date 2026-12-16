import numpy as np
import pandas as pd

from rotor.causal import GSpec, dag_adjusted, fit_gmodels, g_contrast, g_simulate, naive


def toy_panel(n=20000, seed=3):
    """Two windows per unit. L is a time-varying confounder moved by past treatment:
    L_k = 0.5 L_{k-1} + 0.5 A_k + 0.5 X_k + e, Y_k = 0.2 A_k + 0.4 L_{k-1} + 0.3 X_k + e,
    and A_k depends on L_{k-1}. Always-treat minus never-treat, averaged over k: 0.2 + 0.4*0.5/2 = 0.30."""
    rng = np.random.default_rng(seed)
    rows = []
    L_prev = rng.normal(size=n)
    for k in range(2):
        X = rng.normal(size=n)
        A = (0.8 * L_prev + 0.5 * X + rng.normal(size=n) > 0).astype(float)
        Y = 0.2 * A + 0.4 * L_prev + 0.3 * X + rng.normal(scale=0.5, size=n)
        L = 0.5 * L_prev + 0.5 * A + 0.5 * X + rng.normal(scale=0.5, size=n)
        rows.append(pd.DataFrame({"id": np.arange(n), "k": k, "A": A, "X": X, "Y": Y, "L": L, "L_lag": L_prev}))
        L_prev = L
    return pd.concat(rows, ignore_index=True)


TOY_SPEC = GSpec(seq_id="id", order="k", treatment="A", state="L", outcome="Y", outcome_family="gaussian",
                 covariates=["X"], interactions=[], squares=[], lag_cols={"L_lag": "L"}, cluster="id")


def test_g_formula_recovers_known_effect_on_toy_dgp():
    df = toy_panel()
    est = g_contrast(df, TOY_SPEC, lambda st: np.ones(st["n"]), lambda st: np.zeros(st["n"]),
                     n_boot=20, seed=1)
    assert abs(est.value - 0.30) < 0.05
    assert est.ci[0] < 0.30 < est.ci[1]


def test_naive_and_point_adjustment_miss_on_toy():
    df = toy_panel()
    c1 = naive(df, "Y", "A", ["L", "L_lag", "X"], levels=(1.0, 0.0), scale=1.0, cluster="id")
    c2 = dag_adjusted(df, "Y", "A", ["L_lag", "X"], levels=(1.0, 0.0), scale=1.0, cluster="id")
    assert abs(c2.value - 0.20) < 0.03          # blocks the path through L: short-term effect only
    assert abs(c1.value - 0.30) > 0.05


def test_simulated_state_stays_inside_the_observed_range():
    """A state model with a positive square on its own lag explodes over long sequences unless the simulated
    state is kept inside the range seen in the data (as the R package gfoRmula does)."""
    rng = np.random.default_rng(5)
    n, K = 500, 40
    L_prev = rng.normal(size=n)
    rows = []
    for k in range(K):
        A = (L_prev + rng.normal(size=n) > 0).astype(float)
        L = 0.5 * L_prev + 0.3 * A + rng.normal(scale=0.5, size=n)
        Y = 0.2 * A + 0.3 * L_prev + rng.normal(scale=0.5, size=n)
        rows.append(pd.DataFrame({"id": np.arange(n), "k": k, "A": A, "X": rng.normal(size=n), "Y": Y, "L": L,
                                  "L_lag": L_prev}))
        L_prev = L
    df = pd.concat(rows, ignore_index=True)
    spec = GSpec(seq_id="id", order="k", treatment="A", state="L", outcome="Y", outcome_family="gaussian",
                 covariates=["X"], squares=["L_lag"], lag_cols={"L_lag": "L"}, cluster="id")
    m = fit_gmodels(df, spec)
    m.beta_l[-1] = 5.0                                   # explosive: L_k grows with L_{k-1}^2
    with np.errstate(over="raise", invalid="raise"):
        y = g_simulate(df, m, lambda st: np.ones(st["n"]), seed=0)
    bound = 0.2 + 0.3 * np.abs(df.L).max() + 1.0
    assert np.isfinite(y) and abs(y) < bound
