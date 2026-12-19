import pandas as pd
import pytest

from conftest import RAIN_DAY, cfg_with_rain_day, next_window_throughput_change_after_high_pressure
from rotor.policies import ObservedPolicy
from rotor.world import simulate

SEASON = ("2023/24",)


@pytest.fixture(scope="module")
def big(cfg):
    return simulate(cfg, 7, n_machines=200, seasons=SEASON)


def test_same_seed_same_world(cfg):
    a, b = simulate(cfg, 7, n_machines=20, seasons=SEASON), simulate(cfg, 7, n_machines=20, seasons=SEASON)
    pd.testing.assert_frame_equal(a.windows, b.windows)


def test_observed_policy_equals_no_policy(cfg):
    pd.testing.assert_frame_equal(simulate(cfg, 7, ObservedPolicy(), n_machines=20, seasons=SEASON).windows,
                                  simulate(cfg, 7, None, n_machines=20, seasons=SEASON).windows)


def test_rain_pressure_confounds(big):
    # first window of each machine-day: the operator's decision before the pressure feedback has acted
    # (automatic feed sets its own speed from the capacity it reads, so those machines are left out)
    w = big.windows.groupby(["machine_id", "date"]).head(1)
    w = w[w.auto_feed == 0]
    assert w.ground_speed.corr(w.straw_moisture) > 0.10     # straw_moisture is hidden


def test_feedback_cuts_next_window(big):
    assert next_window_throughput_change_after_high_pressure(big.windows) < 0


@pytest.fixture(scope="module")
def rained():
    cfg = cfg_with_rain_day()
    return cfg, simulate(cfg, 7, n_machines=5, seasons=SEASON)


def test_rain_all_day_gives_zero_exposure(rained):          # Review Focus 1
    w = rained[1].windows
    assert w[w.date == RAIN_DAY].empty and w.notna().all().all()


def test_rained_out_day_leaves_no_day_rows_events_or_nan(rained):    # Review Focus 1, deeper
    w = rained[1]
    assert w.days[w.days.date == RAIN_DAY].empty
    assert w.events[w.events.ts.dt.normalize() == RAIN_DAY].empty
    assert w.days.select_dtypes("number").notna().all().all()


def test_a_day_of_rain_alone_gives_zero_rates_not_nan(rained):
    import dataclasses
    import math

    from rotor.estimands import outcomes
    cfg, w = rained
    day = dataclasses.replace(w, windows=w.windows[w.windows.date == RAIN_DAY], days=w.days[w.days.date == RAIN_DAY],
                              events=w.events[w.events.ts.dt.normalize() == RAIN_DAY])
    o = outcomes(day, cfg)
    for k in ("plugs_per_100h", "downtime_per_100h", "loss_sc_ha", "area_ha_h", "ha_equiv"):
        assert o[k] == 0.0, k
    assert all(math.isfinite(v) for k, v in o.items() if k.startswith("p_fail_season_"))
    assert math.isnan(o["rmst_first_failure"])         # no operating hours: a restricted mean is undefined, not zero


def test_machine_seasons_skip_zero_exposure(rained):
    import dataclasses

    import numpy as np

    from scripts.run_causal import _machine_seasons
    _, w = rained
    obs = w.observed()
    full = _machine_seasons(obs)
    assert (full.hours > 0).all() and np.isfinite(full.downtime_per_100h).all()
    none = dataclasses.replace(obs, windows=obs.windows[obs.windows.date == RAIN_DAY],
                               events=obs.events[obs.events.ts.dt.normalize() == RAIN_DAY])
    assert _machine_seasons(none).empty


def test_dry_rain_day_has_exposure_without_override(cfg):
    w = simulate(cfg, 7, n_machines=5, seasons=SEASON).windows
    assert not w[w.date == RAIN_DAY].empty


def test_observed_drops_hidden(cfg):
    o = simulate(cfg, 7, n_machines=5, seasons=SEASON).observed()
    assert o.hidden and not (set(o.windows.columns) & o.hidden)
    assert not (set(o.machines.columns) & o.hidden)


def test_plug_rate_plausible(big):
    w = big.windows
    rate = 100 * w.plug.sum() / (len(w) / 6)
    assert 1.0 < rate < 8.0
