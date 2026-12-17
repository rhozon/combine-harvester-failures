import copy

import numpy as np
import pandas as pd
import pytest

from conftest import base_cfg
from rotor.machine import failure_hazards
from rotor.policies import AutoFeed, BlowEvery, Review, RotorRpm
from rotor.world import _fleet, simulate

SEASONS = ("2022/23", "2023/24")
COMP = {"belt": "wear_belt", "bearing": "wear_bearing", "engine_cooling": "wear_engine", "knife": "wear_knife",
        "hydrostatic": "wear_hydro", "concave": "wear_concave"}
WEAR_COLS = list(COMP.values()) + ["wear_dpf"]


@pytest.fixture(scope="module")
def world(cfg):
    return simulate(cfg, 11, n_machines=120, seasons=SEASONS)


def test_wear_monotone_between_repairs(world):
    d = world.days.sort_values(["machine_id", "date"]).reset_index(drop=True)
    ev = world.events.assign(date=world.events.ts.dt.normalize())
    for kind, col in list(COMP.items()) + [(None, "wear_dpf")]:
        step = d.groupby(["machine_id", "season"], observed=True)[col].diff()
        fixed = ev[ev.kind == kind][["machine_id", "date"]].drop_duplicates().assign(rep=True)
        rep = d[["machine_id", "date"]].merge(fixed, how="left", on=["machine_id", "date"]).rep.eq(True)
        ok = step.notna() & ~rep.to_numpy()
        assert ok.sum() > 100
        assert (step[ok] >= -1e-6).all(), col


def test_repair_imperfect(world):
    e = world.events[world.events.kind.isin(COMP)]
    assert len(e) > 20
    assert ((e.repaired_to > 0) & (e.repaired_to < e.wear_before)).all()


def test_first_failure_stops_machine(world):
    e = world.events[world.events.kind != "plug"].sort_values("ts")
    w = world.windows[["machine_id", "ts"]].sort_values("ts").rename(columns={"ts": "next_ts"})
    nxt = pd.merge_asof(e, w, left_on="ts", right_on="next_ts", by="machine_id", direction="forward",
                        allow_exact_matches=False)
    gap_h = (nxt.next_ts - nxt.ts).dt.total_seconds() / 3600.0
    assert len(e) > 20
    assert (gap_h.dropna() >= nxt.downtime_h[gap_h.notna()] - 1e-6).all()


def test_rotor_pressure_tracks_concave_wear_at_fixed_throughput(world):
    w = world.windows.merge(world.days[["machine_id", "date", "wear_concave"]], on=["machine_id", "date"])
    for crop, g in w.groupby("crop", observed=True):
        X = np.column_stack([np.ones(len(g)), g.throughput_ratio, g.throughput_ratio ** 2])
        r_p = g.rotor_pressure - X @ np.linalg.lstsq(X, g.rotor_pressure, rcond=None)[0]
        r_w = g.wear_concave - X @ np.linalg.lstsq(X, g.wear_concave, rcond=None)[0]
        assert np.corrcoef(r_p, r_w)[0, 1] > 0.2, crop


def test_gaps_not_at_random(world):
    w = world.windows
    near, far = w.telemetry_gap[w.field_km < 10].mean(), w.telemetry_gap[w.field_km > 25].mean()
    assert near > 0 and far >= 1.5 * near


def test_exit_is_informative(world):
    m = world.machines
    left = m[m.left_fleet_ts.notna()]
    assert len(left) >= 3
    end = world.days[world.days.season == SEASONS[0]].sort_values("date").groupby("machine_id").tail(1)
    wear = end.set_index("machine_id")[WEAR_COLS].mean(axis=1)
    leavers = wear.index.isin(left.machine_id)
    assert wear[leavers].mean() > wear[~leavers].mean()
    later = world.windows.merge(left[["machine_id", "left_fleet_ts"]], on="machine_id")
    assert (later.ts < later.left_fleet_ts).all()


def _with_shortage(cfg, rate):
    c = copy.deepcopy(cfg)
    c.cache = {}
    c.params["dealer"]["shortage_rate"] = rate
    return c


def test_valid_instrument_has_no_direct_path(cfg):
    runs = [simulate(_with_shortage(cfg, s), 4, Review(True), n_machines=30, seasons=("2023/24",))
            for s in (0, 1)]
    assert (runs[0].machines.dealer_shortage == 0).all() and (runs[1].machines.dealer_shortage == 1).all()
    pd.testing.assert_frame_equal(runs[0].events, runs[1].events)
    pd.testing.assert_frame_equal(runs[0].windows, runs[1].windows)


def test_valid_instrument_moves_review(cfg):
    m = _fleet(4, 6000, cfg.params)
    assert m.review_full[m.dealer_shortage == 0].mean() > m.review_full[m.dealer_shortage == 1].mean() + 0.2


def test_invalid_instrument_moves_group_type(cfg):
    g = _fleet(4, 10000, cfg.params).drop_duplicates("group_id")
    corporate = (g.group_type == "corporate").astype(float)
    assert abs(np.corrcoef(g.dealer_km, corporate)[0, 1]) > 0.25
    assert abs(np.corrcoef(g.dealer_shortage, corporate)[0, 1]) < 0.12


def test_automation_more_likely_in_big_groups(cfg):
    m = _fleet(4, 10000, cfg.params)
    assert m.auto_feed_capable[m.group_size >= 30].mean() > 2 * m.auto_feed_capable[m.group_size <= 10].mean()


def test_auto_feed_keeps_feed_under_effective_capacity(cfg):
    w = simulate(cfg, 5, AutoFeed(True), n_machines=30, seasons=("2023/24",)).windows
    assert (w.auto_feed == 1).all() and w.ratio_eff.quantile(0.99) < 1.0


def test_rotor_rpm_policy_sets_offset(cfg):
    w = simulate(cfg, 5, RotorRpm(80.0), n_machines=10, seasons=("2023/24",)).windows
    rec = w.crop.map({c: cfg.params["crops"][c]["rpm_rec"] for c in ("soy", "corn")}).astype(float)
    assert np.allclose(w.rotor_rpm - rec, 80.0, atol=1e-3)


def test_blowing_more_often_means_more_blows(cfg):
    often, rare = (simulate(cfg, 5, BlowEvery(h), n_machines=20, seasons=("2023/24",)).days.blow_count.sum()
                   for h in (4.0, 10.0))
    assert often > 1.8 * rare


def test_review_policy_fixes_review(cfg):
    assert (simulate(cfg, 5, Review(False), n_machines=10, seasons=("2023/24",)).machines.review_full == 0).all()


def test_fire_only_in_fire_scenario():
    n = 4
    args = dict(wear=np.full((n, 7), 0.3), clog=np.full(n, 60.0), temp_h=np.full(n, 34.0), rh_h=np.full(n, 30.0),
                engine_load=np.full(n, 90.0), rpm_dev=np.zeros(n), header_cm=np.full(n, 12.0),
                stones=np.zeros(n, bool), speed=np.full(n, 6.0), ratio_eff=np.full(n, 0.8),
                tailings=np.full(n, 8.0))
    assert (failure_hazards(p=base_cfg("a").params["failure"], **args)["fire"] == 0).all()
    assert (failure_hazards(p=base_cfg("fire").params["failure"], **args)["fire"] > 0).all()


def test_knife_combination_is_super_additive():
    p = base_cfg("a").params["failure"]
    n = 1
    base = dict(wear=np.full((n, 7), 0.3), clog=np.zeros(n), temp_h=np.full(n, 25.0), rh_h=np.full(n, 60.0),
                engine_load=np.full(n, 60.0), rpm_dev=np.zeros(n), ratio_eff=np.full(n, 0.8),
                tailings=np.full(n, 8.0))

    def k(low, stones, fast):
        return failure_hazards(p=p, header_cm=np.full(n, 6.0 if low else 12.0), stones=np.full(n, stones),
                               speed=np.full(n, 8.5 if fast else 5.0), **base)["knife"][0]
    h0 = k(False, False, False)
    excess = k(True, True, True) - h0
    singles = sum(k(*f) - h0 for f in ((True, False, False), (False, True, False), (False, False, True)))
    assert excess > 2 * singles


@pytest.mark.slow
def test_full_world_size(cfg):
    n = len(simulate(cfg, 3, n_machines=400).windows)
    assert 2.8e6 <= n <= 4.2e6


def test_window_timestamps_on_ten_minute_grid(cfg):
    from rotor.world import simulate
    w = simulate(cfg, 3, n_machines=10, seasons=("2023/24",))
    ts = w.windows.ts
    assert (ts == ts.dt.floor("10min")).all()
    assert (w.events.ts == w.events.ts.dt.floor("10min")).all()
