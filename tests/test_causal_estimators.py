"""Toy data with a known effect for each causal estimator, plus the graph, sensitivity and policy pieces."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from rotor.causal import (causal_forest, dml, e_value, fixed_effects, iv, msm_ipw, naive, pehe,
                          robustness_value, target_trial)
from rotor.dag import DAG
from rotor.policy import dr_scores, policy_tree, rule_value_on, regret
from rotor.types import Est


def test_adjustment_set_includes_rain_forecast_excludes_rotor_pressure():
    s = DAG().adjustment_set("throughput_target", "plug")
    assert "rain_forecast" in s
    assert "rotor_pressure" not in s and "belt_slip" not in s


def _panel(n_m=200, per=60, seed=0, theta=-2.0):
    rng = np.random.default_rng(seed)
    m = np.repeat(np.arange(n_m), per)
    alpha = rng.normal(0, 1, n_m)[m]                            # fixed trait of the machine and its crew
    a = 0.8 * alpha + rng.normal(0, 1, len(m))
    y = theta * a + 3.0 * alpha + rng.normal(0, 1, len(m))
    return pd.DataFrame({"machine_id": m, "operator_id": m, "a": a, "y": y})


def test_fixed_effects_removes_fixed_confounding():
    df = _panel()
    fe = fixed_effects(df, "y", "a", levels=(1.0, 0.0), scale=1.0)
    nv = naive(df, "y", "a", [], levels=(1.0, 0.0), scale=1.0)
    assert fe.covers(-2.0)
    assert not nv.covers(-2.0)


def _confounded(n=40_000, seed=1, theta=0.5, strength=1.0):
    rng = np.random.default_rng(seed)
    L = rng.normal(0, 1, n)
    a = 0.8 + 0.1 * strength * L + rng.normal(0, 0.1, n)
    y = theta * a + 0.4 * L + rng.normal(0, 0.5, n)
    return pd.DataFrame({"machine_id": rng.integers(0, 300, n), "L": L, "a": a, "y": y})


def test_msm_ipw_recovers_effect_and_reports_ess():
    df = _confounded(strength=0.4)
    est = msm_ipw(df, "y", "a", history=["L"], censor_history=[], truncate=(0.0, 1.0), levels=(1.0, 0.0), scale=1.0)
    assert est.covers(0.5)
    # truncating at the 1st and 99th percentiles trades bias for variance: it keeps part of the confounding
    cut = msm_ipw(df, "y", "a", history=["L"], censor_history=[], levels=(1.0, 0.0), scale=1.0)
    assert 0.5 < cut.value < naive(df, "y", "a", [], levels=(1.0, 0.0), scale=1.0).value
    assert "ESS" in est.note
    assert not naive(df, "y", "a", [], levels=(1.0, 0.0), scale=1.0).covers(0.5)


def test_ipw_reports_ess_and_warns_on_extreme_weights():
    df = _confounded(strength=9.0, seed=2)                        # little overlap: the decision follows L
    with pytest.warns(UserWarning, match="weights"):
        est = msm_ipw(df, "y", "a", history=["L"], censor_history=[], levels=(1.0, 0.0), scale=1.0)
    assert math.isfinite(est.value) and math.isfinite(est.se)
    ess = float(est.note.split("ESS")[1].split()[0].strip("=:,"))
    assert 0 < ess < len(df)


def test_dml_recovers_partially_linear_effect():
    rng = np.random.default_rng(3)
    n = 6_000
    X = rng.normal(size=(n, 3))
    a = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.normal(0, 1, n)
    y = 1.5 * a + np.cos(X[:, 0]) * 2 + X[:, 2] ** 2 + rng.normal(0, 1, n)
    df = pd.DataFrame(X, columns=["x0", "x1", "x2"]).assign(a=a, y=y, machine_id=rng.integers(0, 150, n))
    est = dml(df, "y", "a", ["x0", "x1", "x2"], levels=(1.0, 0.0), scale=1.0)
    assert abs(est.value - 1.5) < 0.1 and est.covers(1.5)


def test_causal_forest_pehe_small_on_toy():
    rng = np.random.default_rng(4)
    n = 6_000
    g = rng.integers(0, 2, n)
    x = rng.normal(size=n)
    a = 0.5 * x + rng.normal(0, 1, n)
    y = (1.0 + g) * a + x + rng.normal(0, 1, n)
    df = pd.DataFrame({"g": g, "x": x, "a": a, "y": y, "machine_id": rng.integers(0, 150, n)})
    fit = causal_forest(df, "y", "a", ["x"], ["g"])
    truth = pd.DataFrame({"g": [0, 1], "value": [1.0, 2.0]})
    assert pehe(fit, truth) < 0.25


def test_target_trial_clone_censor_weight():
    rng = np.random.default_rng(5)
    n = 20_000
    L = rng.normal(size=n)
    full = rng.random(n) < expit(1.2 * L)                        # worn machines get the full review more often
    day = np.where(full, rng.integers(0, 20, n), np.nan)        # days before the season it was done
    y = 2.0 - 0.6 * full + 1.0 * L + rng.normal(0, 1, n)
    df = pd.DataFrame({"machine_id": np.arange(n), "L": L, "review_full": full.astype(int), "review_day": day,
                       "y": y})
    est = target_trial(df, "y", ("full", "partial"), grace_days=30, history=["L"])
    assert est.covers(-0.6)
    crude = df[df.review_full == 1].y.mean() - df[df.review_full == 0].y.mean()
    assert abs(crude + 0.6) > 0.5


def test_iv_valid_close_invalid_biased():
    rng = np.random.default_rng(6)
    n = 30_000
    u = rng.normal(size=n)
    z_ok, z_bad = rng.normal(size=n), rng.normal(size=n)
    a = 0.6 * z_ok + 0.6 * z_bad + u + rng.normal(size=n)
    y = 0.4 * a + 1.0 * u + 0.5 * z_bad + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "a": a, "z_ok": z_ok, "z_bad": z_bad, "machine_id": rng.integers(0, 300, n),
                       "yb": (rng.random(n) < expit(-1 + 0.4 * a + u)).astype(int)})
    good = iv(df, "y", "a", "z_ok", kind="2sls", levels=(1.0, 0.0), scale=1.0)
    bad = iv(df, "y", "a", "z_bad", kind="2sls", levels=(1.0, 0.0), scale=1.0)
    assert good.covers(0.4)
    assert abs(bad.value - 0.4) > 0.3
    cf = iv(df, "yb", "a", "z_ok", kind="2sri", levels=(1.0, 0.0), scale=1.0)
    assert math.isfinite(cf.value) and cf.value > 0


def test_e_value_formula():
    assert e_value(Est(2.0, 0.1, (1.8, 2.2)), "RR") == pytest.approx(2.0 + math.sqrt(2.0))
    assert e_value(Est(0.5, 0.1, (0.4, 0.6)), "RR") == pytest.approx(2.0 + math.sqrt(2.0))
    assert e_value(Est(4.0, 0.1, (3.0, 5.0)), "OR") == pytest.approx(2.0 + math.sqrt(2.0))
    assert e_value(Est(1.0, 0.1, (0.9, 1.1)), "RR") == pytest.approx(1.0)


def test_robustness_value_formula():
    f = 4.0 / math.sqrt(100)
    assert robustness_value(4.0, 100) == pytest.approx(0.5 * (math.sqrt(f ** 4 + 4 * f ** 2) - f ** 2))


def test_policy_tree_beats_constant_on_toy():
    rng = np.random.default_rng(7)
    n = 20_000
    x = rng.normal(size=(n, 2))
    pi = expit(0.8 * x[:, 0])                                   # action 1 is taken more where x0 is high
    act = (rng.random(n) < pi).astype(int)
    mean = np.column_stack([np.zeros(n), np.where(x[:, 1] > 0, 1.0, -1.0)])   # action 1 pays only when x1 > 0
    y = mean[np.arange(n), act] + rng.normal(0, 1, n)
    df = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "act": act, "y": y, "machine_id": rng.integers(0, 200, n)})
    G = dr_scores(df, "y", "act", ["x0", "x1"], n_actions=2)
    rule, _ = policy_tree(G, {"x0": df.x0.to_numpy(), "x1": df.x1.to_numpy()}, depth=2)
    v = rule_value_on(rule, {"x0": df.x0.to_numpy(), "x1": df.x1.to_numpy()}, mean)
    best_constant = mean.mean(axis=0).max()
    assert v > best_constant + 0.3
    assert regret(v, mean.max(axis=1).mean()) < 0.1


def _feedback(n_seq=6000, T=4, seed=3):
    """Sequences where the readings L follow the last decision and move the next one (feedback): per unit of a
    sustained decision, Y rises 1.0 now and 0.4 more from the second window on, through L."""
    rng = np.random.default_rng(seed)
    rows, a_prev = [], np.zeros(n_seq)
    for t in range(T):
        L = 0.5 * a_prev + rng.normal(0, 0.5, n_seq)
        a = 0.6 * a_prev + 0.8 * L + rng.normal(0, 0.5, n_seq)
        y = 1.0 * a + 0.8 * L + rng.normal(0, 0.5, n_seq)
        rows.append(pd.DataFrame({"seq": np.arange(n_seq), "pos": t, "a": a, "L": L, "y": y,
                                  "machine_id": np.arange(n_seq) // 10}))
        a_prev = a
    return pd.concat(rows, ignore_index=True), 1.0 + 0.4 * (T - 1) / T


def test_msm_sequential_weights_recover_sustained_effect_under_feedback():
    df, truth = _feedback()
    est = msm_ipw(df, "y", "a", history=["L"], seq="seq", order="pos", truncate=(0.0, 1.0), levels=(1.0, 0.0),
                  scale=1.0)
    assert abs(est.value - truth) < 0.1, est
    ess = float(est.note.split("ESS=")[1].split(" ")[0])
    assert ess > 0.05 * len(df)
    adjusted = naive(df, "y", "a", ["L"], levels=(1.0, 0.0), scale=1.0)       # conditioning on L blocks 0.4
    assert abs(adjusted.value - truth) > 0.2


@pytest.mark.slow
def test_world_v1_scenario_a_large():
    """The design's acceptance test on the full world: on 400 machines the naive regression misses the E2 effect
    of feeding at 90% against 70% of capacity by half or more, the graph-adjusted regression gets closer but not
    onto it (the hidden crop state, straw moisture and green stem, stays unblocked, and C2_ADJUST leaves out some
    observed variables of the graph's set; scripts/c2_sets.py measures each), and the MSM and the g-formula are
    estimated (reported, not required to cover)."""
    from pathlib import Path

    from rotor.causal import C1_CONTROLS, C2_ADJUST, dag_adjusted, g_contrast, plug_spec, window_panel
    from rotor.world import load_config, simulate
    from scripts.run_causal import NUMERIC_ADJUST
    root = Path(__file__).resolve().parent.parent
    t = pd.read_json(root / "results" / "truth" / "world-v1" / "e2_a.json")
    truth = float(t[(t.contrast == "throughput_0.9_vs_0.7") & (t.outcome == "plugs_per_100h")].value.iloc[0])
    cfg = load_config(root / "configs" / "world.yaml", "a")
    panel = window_panel(simulate(cfg, 70_000, None, 400, None).observed().windows)
    c1 = naive(panel, "plug", "u", C1_CONTROLS)
    c2 = dag_adjusted(panel, "plug", "u", C2_ADJUST)
    assert abs(c1.value - truth) >= 0.5 * abs(truth) or np.sign(c1.value) != np.sign(truth)
    assert abs(c2.value - truth) < abs(c1.value - truth)
    c4 = msm_ipw(panel, "plug", "u", NUMERIC_ADJUST, seq="seq", order="pos")
    c5 = g_contrast(panel, plug_spec(), lambda st: np.full(st["n"], 0.9), lambda st: np.full(st["n"], 0.7),
                    n_boot=0, scale=600.0)
    assert np.isfinite(c4.value) and np.isfinite(c5.value)


def test_msm_drops_interval_when_weights_rest_on_few_machines():
    """Near-deterministic reactions make cumulative weights collapse onto a handful of machines; a cluster
    sandwich on one effective cluster is close to zero, so no interval is reported."""
    rng = np.random.default_rng(5)
    n_seq, T = 400, 100
    seq = np.repeat(np.arange(n_seq), T)
    L = rng.normal(size=n_seq * T)
    a = L + rng.normal(scale=0.02, size=n_seq * T)
    y = 0.3 * a + 0.5 * L + rng.normal(size=n_seq * T)
    df = pd.DataFrame({"y": y, "a": a, "L": L, "seq": seq, "pos": np.tile(np.arange(T), n_seq),
                       "machine_id": seq // 4})
    with pytest.warns(UserWarning, match="extreme weights"):
        est = msm_ipw(df, "y", "a", ["L"], seq="seq", order="pos", truncate=(0.0, 1.0), levels=(1.0, 0.0), scale=1.0)
    assert np.isfinite(est.value)
    assert np.isnan(est.se) and np.isnan(est.ci[0]) and np.isnan(est.ci[1])
    assert "effective machines" in est.note


def test_two_way_demeaning_equals_dummy_regression_residuals():
    """Removing machine and operator effects leaves the residuals of a regression on both sets of dummies."""
    from rotor.causal import _demean
    rng = np.random.default_rng(11)
    n = 3000
    machine = rng.integers(0, 25, n)
    operator = (machine * 2 + rng.integers(0, 3, n)) % 40          # operators drive up to three machines
    df = pd.DataFrame({"machine_id": machine, "operator_id": operator, "y": rng.normal(size=n) + machine * 0.3,
                       "x": rng.normal(size=n) + operator * 0.1})
    D = np.column_stack([pd.get_dummies(df.machine_id).to_numpy(float), pd.get_dummies(df.operator_id).to_numpy(float)])
    V = df[["y", "x"]].to_numpy(float)
    expect = V - D @ np.linalg.lstsq(D, V, rcond=None)[0]
    got = _demean(df, ["y", "x"], ("machine_id", "operator_id"))
    assert np.allclose(got, expect, atol=1e-8)



def test_msm_weights_survive_products_beyond_float_range():
    """A rare decision far from what the history predicts gives a weight beyond the float range once multiplied
    along the sequence; the weighted fit does not depend on a common scale, so the estimate stays finite."""
    rng = np.random.default_rng(9)
    n_seq, T = 400, 20
    seq = np.repeat(np.arange(n_seq), T)
    L = rng.normal(size=n_seq * T)
    jump = np.zeros(n_seq * T, bool)
    jump[[105, 3007, 6011]] = True                       # three decisions far off what the history predicts
    a = L + rng.normal(scale=0.01, size=n_seq * T) + np.where(jump, 3.0, 0.0)
    y = 0.3 * a + 0.5 * L + rng.normal(size=n_seq * T)
    df = pd.DataFrame({"y": y, "a": a, "L": L, "seq": seq, "pos": np.tile(np.arange(T), n_seq),
                       "machine_id": seq // 4})
    with pytest.warns(UserWarning, match="extreme weights"):
        est = msm_ipw(df, "y", "a", ["L"], seq="seq", order="pos", truncate=(0.0, 1.0), levels=(1.0, 0.0),
                      scale=1.0)
    assert np.isfinite(est.value)


def test_msm_truncation_keeps_the_bulk_of_the_weights_when_one_is_extreme():
    """The percentile cut must act on the weights as they are, not after a rescale by the largest one: with a
    single weight far beyond the rest, rescaling first sends the 1% and 99% percentiles to zero."""
    rng = np.random.default_rng(9)
    n_seq, T = 400, 20
    seq = np.repeat(np.arange(n_seq), T)
    L = rng.normal(size=n_seq * T)
    jump = np.zeros(n_seq * T, bool)
    jump[[105, 3007, 6011]] = True
    a = L + rng.normal(scale=0.01, size=n_seq * T) + np.where(jump, 3.0, 0.0)
    y = 0.3 * a + 0.5 * L + rng.normal(size=n_seq * T)
    df = pd.DataFrame({"y": y, "a": a, "L": L, "seq": seq, "pos": np.tile(np.arange(T), n_seq),
                       "machine_id": seq // 4})
    with pytest.warns(UserWarning, match="extreme weights"):
        est = msm_ipw(df, "y", "a", ["L"], seq="seq", order="pos", levels=(1.0, 0.0), scale=1.0)
    assert np.isfinite(est.value) and np.isfinite(est.se)
    assert "nan" not in est.note
