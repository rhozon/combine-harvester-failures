import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

from rotor.can_raw import DEFECTS, inject_defects, raw_frames, raw_meta, write_raw
from rotor.etl import MOG_REF, SENSOR_CHANNELS, SummarySchema, etl
from rotor.quality import quality_report
from rotor.world import simulate

N_MACHINES, N_DAYS, RATE = 20, 3, 0.05


@pytest.fixture(scope="module")
def world(cfg):
    return simulate(cfg, 77, None, 40, ("2023/24",)).observed()


@pytest.fixture(scope="module")
def picked(world):
    """Twenty machines that work on each of three consecutive days."""
    w = world.windows
    dates = np.sort(w.date.unique())
    for k in range(len(dates) - N_DAYS + 1):
        days = dates[k:k + N_DAYS]
        if (np.diff(days) != np.timedelta64(1, "D")).any():
            continue
        block = w[w.date.isin(days)]
        on = block.groupby("machine_id").date.nunique()
        ids = on[on == N_DAYS].index.to_numpy()
        coded = block[block.dtc > 0].groupby("machine_id").date.nunique().reindex(ids, fill_value=0)
        ids = coded.sort_values(ascending=False, kind="stable").index.to_numpy()[:N_MACHINES]
        if len(ids) == N_MACHINES and coded[ids].sum() >= 3:        # trouble codes to clear
            return sorted(ids.tolist()), [str(pd.Timestamp(d).date()) for d in days]
    raise AssertionError("no three consecutive days with twenty working machines and trouble codes")


@pytest.fixture(scope="module")
def clean(world, picked, tmp_path_factory):
    ids, days = picked
    d = tmp_path_factory.mktemp("clean")
    write_raw(d, raw_frames(world, ids, days, seed=1), raw_meta(world, ids, days))
    return etl(d, careful=True)


@pytest.fixture(scope="module")
def dirty(world, picked, tmp_path_factory):
    ids, days = picked
    d = tmp_path_factory.mktemp("dirty")
    meta = raw_meta(world, ids, days)
    frames, log = inject_defects(raw_frames(world, ids, days, seed=1), {k: RATE for k in DEFECTS},
                                 np.random.default_rng(5), meta=meta)
    write_raw(d, frames, meta)
    careful, careless = etl(d, careful=True), etl(d, careful=False)
    return log, careful, careless, quality_report(log, careful)


def test_clean_etl_reproduces_windows(world, picked, clean):
    ids, days = picked
    w = world.windows
    w = w[w.machine_id.isin(ids) & w.date.isin(pd.to_datetime(days))].sort_values(["machine_id", "ts"])
    c = clean.sort_values(["machine_id", "ts"])
    assert len(c) == len(w)
    assert (c.ts.to_numpy() == w.ts.to_numpy()).all()
    for ch in SENSOR_CHANNELS:
        np.testing.assert_allclose(c[ch].to_numpy(float), w[ch].to_numpy(float), rtol=2e-4, atol=2e-3, err_msg=ch)
    assert (c.dtc.to_numpy() == w.dtc.to_numpy()).all()
    assert (c.plug.to_numpy() == w.plug.to_numpy()).all()
    assert set(c["flags"].unique()) <= {"", "gap_before"}          # telemetry blocks the world already lost
    # the straw-to-grain ratio of each field is hidden, so the ETL derives feed with the crop's reference ratio
    mog = w.crop.astype(str).map(MOG_REF).to_numpy(float)
    want = w.ground_speed / 3.6 * w.header_width * w.yield_sc_ha * 60.0 / 10_000.0 * mog / w.capacity
    np.testing.assert_allclose(c.throughput_target, want, rtol=1e-4)
    np.testing.assert_allclose(c.throughput, w.mass_flow * mog, rtol=1e-4)


@pytest.mark.parametrize("defect", DEFECTS)
def test_detects(defect, dirty):
    report = dirty[3]
    assert report["defects"][defect]["injected"] > 0
    assert report["defects"][defect]["recovery"] >= 0.95, report["defects"][defect]


def test_stale_header_width_fixed_from_crop_map(dirty):
    log, careful, careless, _ = dirty
    swap = log[log.defect == "header_swap"][["machine_id", "date"]].drop_duplicates()
    on = lambda df: df.merge(swap, on=["machine_id", "date"])       # noqa: E731
    assert (careful.header_width - careful.width_map).abs().max() < 1e-3
    assert on(careful)["flags"].str.contains("stale_width").all()
    stale = on(careless)
    assert len(stale) and ((stale.header_width - stale.width_map).abs() > 0.3).all()


def test_careless_etl_differs(dirty):
    log, careful, careless, _ = dirty
    assert len(careless) < len(careful)
    gap_days = careful.loc[careful["flags"].str.contains("gap"), ["machine_id", "date"]].drop_duplicates()
    assert len(gap_days)
    assert len(careless.merge(gap_days, on=["machine_id", "date"])) == 0
    swap = log[log.defect == "header_swap"][["machine_id", "date"]].drop_duplicates()
    a = careful.merge(swap, on=["machine_id", "date"]).set_index(["machine_id", "ts"]).throughput_target
    b = careless.merge(swap, on=["machine_id", "date"]).set_index(["machine_id", "ts"]).throughput_target
    common = a.index.intersection(b.index)
    assert len(common) and (a[common] - b[common]).abs().min() > 0.01


def test_schema_accepts_careful_and_rejects_stale_width(dirty):
    _, careful, careless, report = dirty
    SummarySchema.validate(careful)
    with pytest.raises(pa.errors.SchemaErrors) as err:
        SummarySchema.validate(careless, lazy=True)
    assert "width_matches_crop" in str(err.value)
    assert report["schema"]["passed"]
