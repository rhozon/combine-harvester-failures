"""Performance measures of the simulation study (Morris, White and Crowther 2019) and the resumable runner."""
import json

import numpy as np
import pandas as pd
import pytest

from rotor.perf import performance


def test_performance_on_known_numbers():
    est = pd.DataFrame({"scenario": "a", "method": "C2", "estimand": "throughput",
                        "rep": [0, 1, 2, 3], "value": [1.0, 2.0, 3.0, 4.0],
                        "lo": [0.0, 1.5, 2.0, 3.5], "hi": [2.0, 2.5, 4.0, 5.0]})
    truth = pd.DataFrame({"scenario": ["a"], "estimand": ["throughput"], "value": [2.0], "mcse": [0.0]})
    p = performance(est, truth).iloc[0]
    assert p.n == 4
    assert p.bias == pytest.approx(0.5)                       # mean 2.5 against 2
    sd = np.std([1.0, 2.0, 3.0, 4.0], ddof=1)
    assert p.emp_se == pytest.approx(sd)
    assert p.mcse_bias == pytest.approx(sd / 2.0)
    assert p.rmse == pytest.approx(np.sqrt(np.mean([1.0, 0.0, 1.0, 4.0])))
    assert p.coverage == pytest.approx(0.75)                  # reps 0, 1 and 2 cover 2 (closed intervals)
    assert p.mcse_coverage == pytest.approx(np.sqrt(0.75 * 0.25 / 4))
    assert p.width == pytest.approx(np.mean([2.0, 1.0, 2.0, 1.5]))
    sq = np.array([1.0, 0.0, 1.0, 4.0])
    mse = sq.mean()
    assert p.mcse_rmse == pytest.approx(np.sqrt(np.sum((sq - mse) ** 2) / (4 * 3)) / (2 * np.sqrt(mse)))


def test_performance_adds_truth_error_to_bias_error():
    est = pd.DataFrame({"scenario": "a", "method": "C1", "estimand": "x", "rep": [0, 1],
                        "value": [1.0, 3.0], "lo": [0.0, 2.0], "hi": [2.0, 4.0]})
    truth = pd.DataFrame({"scenario": ["a"], "estimand": ["x"], "value": [2.0], "mcse": [0.3]})
    p = performance(est, truth).iloc[0]
    assert p.mcse_bias == pytest.approx(np.sqrt(np.var([1.0, 3.0], ddof=1) / 2 + 0.09))


def test_resume_skips_done_reps(tmp_path):
    from scripts.mc import run_reps
    calls = []

    def one(rep):
        calls.append(rep)
        return [{"method": "C1", "estimand": "x", "value": float(rep), "lo": 0.0, "hi": 1.0}]

    run_reps(one, range(3), tmp_path, n_jobs=1)
    assert sorted(calls) == [0, 1, 2]
    assert sorted(f.name for f in tmp_path.glob("rep_*.json")) == ["rep_0000.json", "rep_0001.json", "rep_0002.json"]
    calls.clear()
    out = run_reps(one, range(5), tmp_path, n_jobs=1)
    assert sorted(calls) == [3, 4]
    assert sorted(out.rep.unique()) == [0, 1, 2, 3, 4]
    assert json.loads((tmp_path / "rep_0004.json").read_text())[0]["value"] == 4.0


def test_result_name_always_carries_world_scenario_and_fleet():
    from scripts.mc import result_name
    assert result_name("world-v1", "f", 40) == "world-v1_f_m40.json"
    assert result_name("world-v1", "a", 400) == "world-v1_a_m400.json"
    assert result_name("world-v1", "a", 100) == "world-v1_a_m100.json"


def test_timed_fit_keeps_warnings_and_leaves_the_filters_alone():
    import warnings

    from scripts.mc import timed_fit
    rows, secs, warns = [], {}, {}

    def fit():
        warnings.warn("perfect separation in the first stage", RuntimeWarning)
        warnings.warn("perfect separation in the first stage", RuntimeWarning)
        return [{"method": "C9", "estimand": "review", "value": 1.0}]

    before = list(warnings.filters)
    timed_fit("C9", fit, rows, secs, warns)
    assert warnings.filters == before
    assert warns["C9"] == ["RuntimeWarning: perfect separation in the first stage (x2)"]
    assert rows == [{"method": "C9", "estimand": "review", "value": 1.0}]
    assert "C9" in secs


def test_timed_fit_turns_a_failed_fit_into_a_nan_row_with_its_warnings():
    import math
    import warnings

    from scripts.mc import timed_fit
    rows, secs, warns = [], {}, {}

    def fit():
        warnings.warn("weights exploded", UserWarning)
        raise ValueError("singular matrix")

    timed_fit("C4", fit, rows, secs, warns)
    assert rows[0]["estimand"] == "error" and math.isnan(rows[0]["value"]) and "singular" in rows[0]["error"]
    assert warns["C4"] == ["UserWarning: weights exploded"]


@pytest.mark.slow
def test_one_rep_reports_warnings_by_method_in_its_meta_row():
    from scripts.mc import one_rep
    rows = one_rep("a", 0, 3, False, 0, 0, methods=("C1",))
    meta = rows[-1]
    assert meta["method"] == "_meta"
    assert set(meta["warnings_by_method"]) <= {"C1"}
    assert all(isinstance(w, str) for ws in meta["warnings_by_method"].values() for w in ws)
