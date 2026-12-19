import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from rotor.metrics import (calibration_slope, downtime_avoided_h, false_alarms_per_day, interaction_recovery,
                           lead_time_min)
from rotor.predict import (SeparationWarning, ai_norton, alert_rules, discrete_hazard, fine_gray, lgbm_hazard,
                           make_features, reri, shap_pairs)
from rotor.world import load_config, simulate

R_CHECK = Path(__file__).parent / "r" / "finegray_check.R"


def _toy(n=40_000, seed=0, b=(-1.0, 0.8, -0.6, 0.5), scale=1.0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(0, scale, n), rng.normal(0, scale, n)
    y = (rng.random(n) < expit(b[0] + b[1] * x1 + b[2] * x2 + b[3] * x1 * x2)).astype(np.int8)
    return pd.DataFrame({"machine_id": rng.integers(0, 50, n), "x1": x1, "x2": x2, "y": y})


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_ai_norton_matches_finite_difference(link):
    df = _toy()
    fit = discrete_hazard(df, "y", ["x1", "x2"], [("x1", "x2")], link=link, frailty=False)
    eff = ai_norton(fit, df, ("x1", "x2"))
    h = 1e-3

    def p(d1, d2):
        return fit.predict(df.assign(x1=df.x1 + d1, x2=df.x2 + d2))

    fd = float(np.mean((p(h, h) - p(h, -h) - p(-h, h) + p(-h, -h)) / (4 * h * h)))
    assert abs(eff.mean - fd) < 1e-3
    assert eff.se > 0


def test_ai_norton_fills_missing_lags_like_the_fit():
    df = _toy(seed=5)
    df.loc[df.index[::20], "x2"] = np.nan          # the first window of each machine has no lag
    fit = discrete_hazard(df, "y", ["x1", "x2"], [("x1", "x2")], link="logit", frailty=False)
    eff = ai_norton(fit, df, ("x1", "x2"))
    same = ai_norton(fit, df.fillna({"x2": fit.fill["x2"]}), ("x1", "x2"))
    assert np.isfinite(eff.mean) and np.isfinite(eff.se)
    assert abs(eff.mean - same.mean) < 1e-5        # design fills a missing product with fill x fill


def test_ai_norton_can_flip_sign():
    df = _toy(b=(0.0, 2.0, 2.0, 0.3), scale=1.5, seed=3)
    fit = discrete_hazard(df, "y", ["x1", "x2"], [("x1", "x2")], link="logit", frailty=False)
    assert fit.params["x1:x2"] > 0
    assert ai_norton(fit, df, ("x1", "x2")).share_opposite_sign > 0.05


def test_reri_formula():
    rng = np.random.default_rng(1)
    n = 60_000
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    y = (rng.random(n) < expit(-3.0 + 0.7 * a + 0.5 * b + 0.9 * a * b)).astype(np.int8)
    df = pd.DataFrame({"machine_id": rng.integers(0, 50, n), "a": a, "b": b, "y": y})
    fit = discrete_hazard(df, "y", ["a", "b"], [("a", "b")], link="logit", frailty=False)
    k = fit.params
    p = {(i, j): expit(k["const"] + i * k["a"] + j * k["b"] + i * j * k["a:b"]) for i in (0, 1) for j in (0, 1)}
    want = (p[1, 1] - p[1, 0] - p[0, 1] + p[0, 0]) / p[0, 0]
    est = reri(fit, df, ("a", "b"))
    assert est.value == pytest.approx(want, abs=1e-9)
    assert est.se > 0 and est.ci[0] < est.value < est.ci[1]


def test_rare_subsystem_finite():
    rng = np.random.default_rng(2)
    n = 8_000
    x = rng.normal(size=n)
    z = rng.integers(0, 2, n)
    y = np.zeros(n, np.int8)
    y[np.flatnonzero((x > 2.0) & (z == 1))[:2]] = 1          # two events, both where x is high and z is on
    df = pd.DataFrame({"machine_id": rng.integers(0, 40, n), "x": x, "z": z, "y": y,
                       "x_hi": (x > 2.0).astype(np.int8)})
    with pytest.warns(SeparationWarning):
        fit = discrete_hazard(df, "y", ["x_hi", "z"], [("x_hi", "z")], link="logit", frailty=True)
    assert fit.penalized
    assert np.isfinite(fit.params.to_numpy()).all()
    assert np.isfinite(fit.predict(df)).all()
    eff = ai_norton(fit, df, ("x_hi", "z"))
    assert math.isfinite(eff.mean) and math.isfinite(eff.se)


def _rare(k: int, seed: int = 2, n: int = 8_000) -> pd.DataFrame:
    """A subsystem with k events, all where x is high and z is on (knife in corn, fire)."""
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=n), rng.integers(0, 2, n)
    y = np.zeros(n, np.int8)
    y[np.flatnonzero((x > 2.0) & (z == 1))[:k]] = 1
    return pd.DataFrame({"machine_id": rng.integers(0, 40, n), "x_hi": (x > 2.0).astype(np.int8), "z": z, "y": y})


@pytest.mark.parametrize("link", ["logit", "cloglog"])
@pytest.mark.parametrize("frailty", [False, True])
def test_rare_subsystem_gives_finite_interactions_on_both_links(link, frailty):     # Review Focus 2, deeper
    df = _rare(2)
    with pytest.warns(SeparationWarning, match=r"\(2 events\)"):
        fit = discrete_hazard(df, "y", ["x_hi", "z"], [("x_hi", "z")], link=link, frailty=frailty)
    assert fit.penalized and fit.n_events == 2
    assert np.isfinite(fit.params.to_numpy()).all() and np.isfinite(fit.predict(df)).all()
    r = reri(fit, df, ("x_hi", "z"))
    assert r.note == "penalized"
    assert all(math.isfinite(v) for v in (r.value, r.se, *r.ci))
    eff = ai_norton(fit, df, ("x_hi", "z"))
    assert math.isfinite(eff.mean) and math.isfinite(eff.se)


def test_subsystem_without_events_gives_no_estimate_instead_of_crashing():
    df = _rare(0)
    with pytest.warns(SeparationWarning, match=r"\(0 events\)"):
        fit = discrete_hazard(df, "y", ["x_hi", "z"], [("x_hi", "z")], link="logit", frailty=True)
    assert np.isfinite(fit.predict(df)).all()
    r = reri(fit, df, ("x_hi", "z"))
    assert r.note == "no events"
    assert math.isnan(r.value) and math.isnan(r.se)


@pytest.fixture(scope="module")
def small_world():
    cfg = load_config("configs/world.yaml", "a")
    return simulate(cfg, 11, None, 12, ("2023/24",)).observed()


def test_features_use_only_past(small_world):
    w, ev = small_world.windows, small_world.events
    base = make_features(w, ev)
    t0 = w.ts.quantile(0.5)
    later = w.ts >= t0
    sensors = ["rotor_pressure", "belt_slip", "grain_moisture", "throughput_ratio", "coolant_c", "engine_load"]
    w2 = w.copy()
    w2.loc[later, sensors] = w2.loc[later, sensors] * 3.0 + 7.0
    w2.loc[later, "plug"] = 1 - w2.loc[later, "plug"]
    ev2 = ev.copy()
    ev2.loc[ev2.ts >= t0, "ts"] = ev2.loc[ev2.ts >= t0, "ts"] - pd.Timedelta(minutes=10)
    shifted = make_features(w2, ev2)
    past = (~later).to_numpy()
    pd.testing.assert_frame_equal(base[past].reset_index(drop=True), shifted[past].reset_index(drop=True))


def test_shap_pairs_rank_true_pair_first():
    rng = np.random.default_rng(4)
    n = 30_000
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    y = (rng.random(n) < expit(-2.5 + 1.6 * (X.a > 0.5) * (X.b > 0.5) + 0.6 * X.c)).astype(np.int8)
    df = X.assign(y=y, machine_id=rng.integers(0, 40, n))
    fit = lgbm_hazard(df, ["a", "b", "c", "d"], "y")
    top = shap_pairs(fit, df, top=3)
    assert {top.iloc[0].a, top.iloc[0].b} == {"a", "b"}
    rules = alert_rules(fit, df, max_depth=2)
    assert rules and all(isinstance(r, str) for r in rules)
    assert any("a" in r.split() and "b" in r.split() for r in rules)


def test_interaction_recovery_known():
    found = {"a x b", "d x c"}
    true = {"b x a", "c x d", "e x f", "g x h"}
    assert interaction_recovery(found, true) == (1.0, 0.5)
    assert interaction_recovery({"a x b", "x x y"}, true) == (0.5, 0.25)
    p, r = interaction_recovery(set(), true)
    assert math.isnan(p) and r == 0.0


def test_alarm_metrics_on_constructed_series():
    ts = pd.date_range("2024-02-01 08:00", periods=36, freq="10min")
    win = pd.DataFrame({"machine_id": 1, "ts": ts, "date": ts.normalize()})
    alarm = np.zeros(36, bool)
    alarm[[3, 4, 20]] = True                                   # onset at 08:30, held to 08:40; onset at 11:20
    events = pd.DataFrame({"machine_id": [1, 1], "ts": [ts[7], ts[30]], "kind": ["plug", "plug"],
                           "downtime_h": [0.5, 0.8]})
    lead = lead_time_min(win, alarm, events, horizon_min=60)
    assert lead.tolist()[0] == pytest.approx(40.0)
    assert math.isnan(lead.tolist()[1])                        # 11:20 is 100 minutes before 13:00
    assert false_alarms_per_day(win, alarm, events, horizon_min=60) == pytest.approx(1.0)
    got = downtime_avoided_h(win, alarm, events, horizon_min=60, act_min=10, alarm_cost_h=0.1)
    assert got == pytest.approx(0.5 - 0.1)


def test_calibration_slope_is_one_when_calibrated():
    rng = np.random.default_rng(6)
    p = rng.uniform(0.01, 0.6, 50_000)
    y = (rng.random(p.size) < p).astype(int)
    assert calibration_slope(p, y) == pytest.approx(1.0, abs=0.06)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not on PATH")
def test_fine_gray_matches_r(tmp_path):
    rng = np.random.default_rng(8)
    n = 400
    x, g = rng.normal(size=n), rng.integers(0, 2, n)
    t1 = rng.exponential(1.0 / (0.10 * np.exp(0.5 * x + 0.4 * g)))
    t2 = rng.exponential(1.0 / (0.08 * np.exp(-0.3 * x)))
    c = rng.uniform(0.0, 25.0, n)
    time = np.minimum.reduce([t1, t2, c])
    event = np.where(time == t1, "a", np.where(time == t2, "b", "censor"))
    df = pd.DataFrame({"time": np.round(time, 6), "event": event, "x": x, "g": g})
    src = tmp_path / "fg.csv"
    out = tmp_path / "fg_coef.csv"
    df.to_csv(src, index=False)
    done = subprocess.run(["Rscript", str(R_CHECK), str(src), str(out)], capture_output=True, text=True)
    if done.returncode != 0 and "there is no package called" in done.stderr:
        pytest.skip("R package survival is missing")
    assert done.returncode == 0, done.stderr
    want = pd.read_csv(out).set_index("term").coef
    fit = fine_gray(df.assign(event=df.event.replace("censor", "")), "a", covariates=["x", "g"])
    for term in ("x", "g"):
        assert fit.params[term] == pytest.approx(want[term], abs=1e-3)


def test_calibration_slope_is_undefined_for_constant_risks():
    """Risks with no spread have no recalibration slope: NaN, not a crash."""
    y = np.r_[np.zeros(990), np.ones(10)]
    assert np.isnan(calibration_slope(np.full(1000, 0.01), y))
    assert np.isnan(calibration_slope(np.full(1000, 1e-9), y))


def test_cloglog_frailty_hazard_converges_on_the_world(small_world):
    """The grouped proportional-hazards fit (cloglog link, machine frailty) on the full feature set converges and,
    with events this rare, gives risks close to the logit fit."""
    from itertools import combinations
    from scripts.truth import E1_SENSORS
    w = small_world.windows.sort_values(["machine_id", "ts"]).reset_index(drop=True)
    feats = make_features(w, small_world.events)
    df = pd.concat([w[["machine_id"]], feats], axis=1).assign(y1=w.plug.to_numpy(int))
    pairs = [(f"{x}_l1", f"{y}_l1") for x, y in combinations(E1_SENSORS, 2)]
    fits = {link: discrete_hazard(df, "y1", list(feats.columns), pairs, link=link, frailty=True)
            for link in ("logit", "cloglog")}
    assert fits["cloglog"].converged
    assert all(f.converged and 0 <= f.sigma2 < 10 for f in fits.values())
    h = {k: f.predict(df) for k, f in fits.items()}
    assert np.isfinite(h["cloglog"]).all() and h["cloglog"].std() > 0
    from scipy.stats import spearmanr
    assert spearmanr(h["cloglog"], h["logit"])[0] > 0.95


def test_top_candidate_pairs_matches_either_order_and_skips_outsiders():
    from scripts.run_prediction import top_candidate_pairs
    ranked = ["hour x rain_forecast", "belt_slip x rotor_pressure", "rotor_pressure x belt_slip",
              "grain_moisture x coolant_c", "oil_kpa x engine_rpm"]
    cands = {"rotor_pressure x belt_slip", "coolant_c x grain_moisture", "oil_kpa x engine_rpm"}
    assert top_candidate_pairs(ranked, cands, k=2) == ["rotor_pressure x belt_slip", "coolant_c x grain_moisture"]
