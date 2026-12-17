import numpy as np
import pytest
from scipy.stats import t as student

from rotor.estimands import (Arm, concave_dry_interaction, null_pairs, planted_trios, reri_from_arms, truth_arms,
                             truth_e1, truth_e2, truth_e3, truth_e4)
from rotor.policies import BlowEvery, ObservedPolicy, RotorRpm, StaticThroughput
from rotor.rules import operation_rules
from rotor.world import simulate

SEASON = ("2023/24",)
SMALL = dict(n_machines=120, seasons=SEASON, n_jobs=6)
E1_REPS = 6


@pytest.fixture(scope="module")
def e1_plug(cfg):
    pairs = [("belt_slip", "rotor_pressure")] + null_pairs(cfg) + list(planted_trios(cfg).values())
    return truth_e1(cfg, 100, pairs, "plug_30min", n_rep=E1_REPS, **SMALL).set_index("pair")


def test_combo1_super_additive(e1_plug):
    r = e1_plug.loc["throughput_ratio>0.9 x straw_moisture>22 x green_stem>0.2"]
    assert r.reri - student.ppf(0.975, E1_REPS - 1) * r.mcse > 0
    assert r.mult_excess > 1.5


def test_null_pairs_null(cfg, e1_plug):
    names = [" x ".join(p) for p in null_pairs(cfg)]
    z = student.ppf(1 - 0.025 / len(names), E1_REPS - 1)   # family-wise 5% over the null pairs
    rows = e1_plug.loc[names]
    assert (rows.reri.abs() < z * rows.mcse).all(), rows[["reri", "mcse"]]


def test_sign_flip(cfg):
    t = truth_e2(cfg, 200, {"rpm": (RotorRpm(100.0), RotorRpm(-100.0))},
                 ["plugs_per_100h", "p_fail_season_bearing"], n_rep=4, **SMALL).set_index("outcome")
    assert t.loc["plugs_per_100h", "value"] < -2 * t.loc["plugs_per_100h", "mcse"]
    assert t.loc["p_fail_season_bearing", "value"] > 2 * t.loc["p_fail_season_bearing", "mcse"]


def test_blow_effect_depends_on_condition(cfg):
    t = truth_e3(cfg, 300, (BlowEvery(4.0), BlowEvery(10.0)), ["crop", "daypart", "air"],
                 outcome="engine_cooling", n_rep=3, **SMALL).set_index(["crop", "daypart", "air"])
    soy, corn = t.loc[("soy", "afternoon", "dry"), "value"], t.loc[("corn", "morning", "humid"), "value"]
    assert soy < 0
    assert abs(soy) >= 3 * abs(corn)


def test_patinacao_signal_not_lever(cfg, e1_plug):
    assert e1_plug.loc["belt_slip x rotor_pressure", "rr"] > 2
    t = truth_e2(cfg, 400, {"slip_noise_off": (Arm(ObservedPolicy(), {"sensors": {"slip_sd": 0.0}}), ObservedPolicy())},
                 ["plugs_per_100h", "downtime_per_100h"], n_rep=2, **SMALL)
    assert (t.value.abs() < 1e-12).all()


def test_knife_combo(cfg):
    arms = {}
    for low in (0, 1):
        for stones in (0, 1):
            for fast in (0, 1):
                over = {"fields": {"stones_p": float(stones)},
                        "operator": {"header_soy_cm": 6.0 if low else 12.0, "header_sd": 0.0, "header_skill": 0.0}}
                arms[(low, stones, fast)] = Arm(StaticThroughput(1.1 if fast else 0.6), over)
    t = truth_arms(cfg, 500, arms, ["p_fail_season_knife"], n_rep=3, **SMALL)
    reri, mcse = reri_from_arms(t, "p_fail_season_knife")
    assert reri - 1.96 * mcse > 0


def test_concave_wear_dry_grain(cfg):
    w = simulate(cfg, 600, n_machines=200, seasons=SEASON)
    out = concave_dry_interaction(w, cfg)
    for y in ("tailings", "grain_damage"):
        assert out[y]["interaction"] - 1.96 * out[y]["se"] > 0, (y, out[y])


def test_truth_stable_across_seeds(cfg):
    c = {"throughput": (StaticThroughput(0.9), StaticThroughput(0.7))}
    a, b = (truth_e2(cfg, s, c, ["plugs_per_100h"], n_rep=4, **SMALL).iloc[0] for s in (700, 800))
    assert abs(a.value - b.value) < 3 * np.hypot(a.mcse, b.mcse)


def test_oracle_rule_not_worse_than_best_constant(cfg):
    r = truth_e4(cfg, 900, operation_rules(), n_rep=2, n_machines=60, seasons=SEASON, n_jobs=6)
    best = max(r.constant_values.values())
    assert r.value["ha_equiv"] >= best - 2 * r.mcse


def test_event_probabilities_match_event_counts(cfg):
    """E1 risks are sums of true event probabilities (compensators): over fleets they must match the counts."""
    from rotor import machine as M
    from rotor.estimands import _event_prob
    n, q = {"plug": 0, "fail": 0}, {"plug": 0.0, "fail": 0.0}
    for seed in (41, 42):
        w = simulate(cfg, seed, n_machines=120, seasons=SEASON)
        n["plug"] += int(w.windows.plug.sum())
        n["fail"] += int((w.events.kind != "plug").sum())
        q["plug"] += float(_event_prob(w.windows, ("plug",)).sum())
        q["fail"] += float(_event_prob(w.windows, tuple(M.FAILURES)).sum())
    for k in n:
        assert abs(n[k] - q[k]) < 3.5 * np.sqrt(q[k]), (k, n[k], q[k])


def test_telemetry_scenario_shares_scenario_a_truth():
    """Scenario d changes only which windows arrive, so its truth is scenario a's (the run reuses it)."""
    import pandas as pd
    from tests.conftest import base_cfg
    a = simulate(base_cfg("a"), 7, n_machines=30, seasons=SEASON).windows
    d = simulate(base_cfg("d"), 7, n_machines=30, seasons=SEASON).windows
    assert (a.telemetry_gap.to_numpy() != d.telemetry_gap.to_numpy()).any()
    pd.testing.assert_frame_equal(a.drop(columns="telemetry_gap"), d.drop(columns="telemetry_gap"))


def test_rmst_is_kaplan_meier_restricted_mean():
    """Season end censors the time to first failure; the restricted mean must not read exposure as survival."""
    from lifelines import KaplanMeierFitter
    from lifelines.utils import restricted_mean_survival_time
    from rotor.estimands import km_rmst
    rng = np.random.default_rng(3)
    t_fail = rng.exponential(300.0, 400)
    t_cens = rng.uniform(100.0, 600.0, 400)
    t, e = np.minimum(t_fail, t_cens), t_fail <= t_cens
    km = KaplanMeierFitter().fit(t, e)
    assert abs(km_rmst(t, e, 250.0) - restricted_mean_survival_time(km, t=250.0)) < 1e-6
    assert abs(km_rmst(t_fail, np.ones(400, bool), 250.0) - np.minimum(t_fail, 250.0).mean()) < 1e-9


@pytest.mark.slow                                   # three small truth runs, about ten minutes
def test_truth_script_resumes_without_recomputing():
    import json
    import shutil

    from scripts.truth import ROOT, main
    out = ROOT / "results" / "truth" / "resume-check"
    args = ["--world", "resume-check", "--scenarios", "a", "--machines", "6", "--only", "e2", "--e2-reps", "1",
            "--jobs", "2"]
    try:
        main(args)
        first = (out / "e2_a.json").stat().st_mtime_ns
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["complete"] and "e2_a" in manifest["done"]
        main(args + ["--resume"])
        assert (out / "e2_a.json").stat().st_mtime_ns == first
        main(args)
        assert (out / "e2_a.json").stat().st_mtime_ns > first
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_rule_policy_keeps_slot_hours_when_fleet_size_equals_slot_count():
    """A day group with as many machines as daily time slots must not cut the slot axis."""
    from rotor.rules import RulePolicy
    from rotor.types import Rule
    hours = np.linspace(5.0, 22.75, 72)
    n = len(hours)
    straw = np.full((n, n), 30.0)
    straw[:, 20:] = 10.0                                 # dry enough from the 21st slot on
    state = {"level": "day", "machine_id": np.arange(n), "crop": np.zeros(n, int), "slot_hours": hours,
             "expected_straw": straw, "rain_forecast": np.r_[np.zeros(n // 2), np.ones(n - n // 2)],
             "start_hour": np.full(n, 7.0), "days_into_window": np.zeros(n), "axial": np.ones(n),
             "power_class": np.ones(n)}
    rule = Rule(("rain_forecast", "rain_forecast", "rain_forecast"), (0.5, 0.5, 0.5), (0, 0, 1, 1),
                ("push", "steady"))
    over = RulePolicy(rule, operation_rules())(state)
    start = over["start_hour"]
    assert np.allclose(start[: n // 2], 8.0)
    assert np.allclose(start[n // 2:], hours[20])
