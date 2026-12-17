"""ETL from raw CAN frames to 10-minute summaries, with the checks a careful data team runs.

DuckDB reads the Parquet frames, drops duplicates and out-of-range readings, counts frames that arrived
out of order, finds stuck sensors, and averages each channel over its 10-minute window. The summaries
are then joined to the farm records and the service log, and checked against the scale tickets and the
machine register. `careful=False` is the ETL many teams run: it throws away every day with a hole in the
telemetry and trusts the header width typed in the monitor.
"""
from __future__ import annotations

import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pandera.pandas as pa

from .can_raw import CHANNELS, DAY_COLS, DYNAMIC, LOSS, STUCK_MIN, WINDOW_S

SENSOR_CHANNELS = tuple(c for c in CHANNELS if c != "hour_meter")
MOG_REF = {"soy": 1.3, "corn": 0.8}      # straw and chaff per kg of grain the team assumes for each crop
SACK_KG = 60.0
COVERAGE_MIN = 0.9
JUMP_MIN = 60                            # minutes without frames, not after a stop, that mark lost telemetry
MASSFLOW_TOL = math.log(1.12)
LOSS_TOL = math.log(2.0)
MOISTURE_TOL = 1.0                       # points of moisture between the sensor's day mean and the ticket
WIDTH_TOL = 0.05


def _frames_sql(con, raw_dir: Path) -> None:
    """Frames in arrival order (file, row), each flagged: out of range, duplicate (a later copy of a frame
    already received), late (older than a frame received before it), and stuck (part of a run of
    identical in-range readings of a dynamic channel)."""
    files = sorted((Path(raw_dir) / "frames").glob("*.parquet"))
    ranges = pd.DataFrame({"channel": list(CHANNELS), "lo": [c.lo for c in CHANNELS.values()],
                           "hi": [c.hi for c in CHANNELS.values()],
                           "dynamic": [c in DYNAMIC for c in CHANNELS]})
    con.register("ranges", ranges)
    union = " UNION ALL ".join(
        f"SELECT machine_id, ts, channel, value, {i} AS fi, file_row_number AS rn "
        f"FROM read_parquet('{f.as_posix()}', file_row_number = true)" for i, f in enumerate(files))
    con.execute(f"""
        CREATE TEMP TABLE t AS
        SELECT CAST(r.machine_id AS INTEGER) AS machine_id, CAST(r.ts AS TIMESTAMP) AS ts,
               CAST(r.channel AS VARCHAR) AS channel, CAST(r.value AS DOUBLE) AS value, r.fi, r.rn,
               time_bucket(INTERVAL '10 minutes', CAST(r.ts AS TIMESTAMP)) AS wts,
               coalesce(r.value < g.lo OR r.value > g.hi, false) AS oor,
               coalesce(g.dynamic, false) AS dynamic
        FROM ({union}) r LEFT JOIN ranges g ON CAST(r.channel AS VARCHAR) = g.channel""")
    con.execute("""
        CREATE TEMP TABLE a AS
        SELECT *, coalesce(ts < max(ts) OVER (PARTITION BY machine_id, channel ORDER BY fi, rn
                                              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), false) AS late
        FROM t""")
    con.execute(f"""
        CREATE TEMP TABLE f AS
        WITH d AS (
            SELECT *, coalesce(lag(ts) OVER w = ts, false) AS dup
            FROM a WINDOW w AS (PARTITION BY machine_id, channel ORDER BY ts, fi, rn)),
        v AS (SELECT *, CASE WHEN oor OR dup THEN NULL ELSE value END AS v FROM d),
        c AS (
            SELECT *, CASE WHEN v IS NULL THEN 0 WHEN v = lag(v IGNORE NULLS) OVER w THEN 0 ELSE 1 END AS chg
            FROM v WINDOW w AS (PARTITION BY machine_id, channel ORDER BY ts, fi, rn)),
        r AS (
            SELECT *, sum(chg) OVER (PARTITION BY machine_id, channel ORDER BY ts, fi, rn
                                     ROWS UNBOUNDED PRECEDING) AS run FROM c)
        SELECT machine_id, ts, channel, wts, oor, dup, late, v,
               dynamic AND v IS NOT NULL AND count(v) OVER (PARTITION BY machine_id, channel, run) >= {STUCK_MIN}
                   AS stuck
        FROM r""")


def _window_tables(con) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    per = con.execute("""
        SELECT machine_id, wts, channel,
               avg(v) FILTER (WHERE NOT stuck) AS mean, max(v) AS vmax,
               sum(CAST(stuck AS INTEGER)) AS n_stuck
        FROM f GROUP BY ALL""").df()
    counts = con.execute(f"""
        SELECT machine_id, wts,
               sum(CAST(dup AS INTEGER)) AS n_dup,
               sum(CAST(late AND NOT dup AS INTEGER)) AS n_ooo,
               sum(CAST(oor AND NOT dup AS INTEGER)) AS n_oor,
               count(DISTINCT ts) FILTER (WHERE channel = 'engine_rpm') / {WINDOW_S}.0 AS coverage
        FROM f GROUP BY ALL""").df()
    clears = con.execute("""
        SELECT machine_id, CAST(date_trunc('day', ts) AS TIMESTAMP) AS date, min(ts) AS t_clear
        FROM f WHERE channel = 'dtc_clear' AND NOT dup GROUP BY ALL""").df()
    return per, counts, clears


def _wide(per: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    key = ["machine_id", "wts"]
    mean = per.pivot_table(index=key, columns="channel", values="mean", aggfunc="first")
    vmax = per.pivot_table(index=key, columns="channel", values="vmax", aggfunc="first")
    stuck = per.pivot_table(index=key, columns="channel", values="n_stuck", aggfunc="first").fillna(0)
    out = counts.set_index(key)
    for c in SENSOR_CHANNELS:
        out[c] = mean[c].reindex(out.index) if c in mean else np.nan
    out["hour_meter"] = vmax["hour_meter"].reindex(out.index) if "hour_meter" in vmax else np.nan
    out["dtc"] = vmax["dtc"].reindex(out.index).fillna(0.0) if "dtc" in vmax else 0.0
    out["auto_feed"] = out.auto_feed.round()
    stuck_flags = pd.Series("", index=out.index)
    for c in DYNAMIC:
        if c in stuck:
            hit = stuck[c].reindex(out.index).fillna(0) > 0
            stuck_flags = stuck_flags.where(~hit, stuck_flags + f";stuck:{c}")
    out["_stuck"] = stuck_flags
    out = out.reset_index().rename(columns={"wts": "ts"})
    out["ts"] = pd.to_datetime(out.ts).astype("datetime64[ns]")
    return out.sort_values(["machine_id", "ts"]).reset_index(drop=True)


_CACHE: dict = {}


def _aggregate(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The DuckDB stage, kept for the same files so a careful and a careless run share it."""
    files = sorted((raw_dir / "frames").glob("*.parquet"))
    key = (str(raw_dir.resolve()), tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files))
    if key not in _CACHE:
        con = duckdb.connect()
        try:
            _frames_sql(con, raw_dir)
            per, counts, clears = _window_tables(con)
        finally:
            con.close()
        _CACHE.clear()
        _CACHE[key] = (_wide(per, counts), clears)
    w, clears = _CACHE[key]
    return w.copy(), clears.copy()


def _add_flag(flags: pd.Series, hit, tag: str) -> pd.Series:
    hit = np.asarray(hit, bool)
    return flags.where(~hit, flags + ";" + tag)


def _loss_design(w: pd.DataFrame) -> np.ndarray:
    soy = (w.crop.astype(str) == "soy").to_numpy(float)
    p = w.rotor_pressure.to_numpy(float)
    return np.column_stack([np.ones(len(w)), soy, p, p * p, soy * p,
                            np.log(np.clip(w.mass_flow.to_numpy(float), 0.1, None)),
                            w.engine_load.to_numpy(float), w.ground_speed.to_numpy(float),
                            (w.architecture.astype(str) == "axial").to_numpy(float)])


def _loss_gain_shift(w: pd.DataFrame, channel: str) -> np.ndarray:
    """Per window, the log shift of its machine-day: the day's median residual from a fleet regression of the
    log loss reading on load, flow and speed, minus the mean of the machine's other days. A wrong sensor gain
    moves every reading of the day by the same factor; the fleet model is refitted without the days it finds."""
    X = _loss_design(w)
    y = np.log(np.clip(w[channel].to_numpy(float), 1e-3, None))
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    key = [w.machine_id.to_numpy(), w.date.to_numpy()]
    d = np.zeros(len(w))
    for _ in range(2):
        fit = ok & (np.abs(d) <= LOSS_TOL)
        b, *_ = np.linalg.lstsq(X[fit], y[fit], rcond=None)
        r = np.where(ok, y - X @ b, np.nan)
        day = pd.Series(r).groupby(key).median().rename("e").reset_index()
        day.columns = ["machine_id", "date", "e"]
        tot = day.groupby("machine_id").e.transform("sum")
        cnt = day.groupby("machine_id").e.transform("count")
        day["d"] = np.where(cnt > 1, day.e - (tot - day.e) / (cnt - 1).clip(lower=1), 0.0)
        d = w[["machine_id", "date"]].merge(day[["machine_id", "date", "d"]], on=["machine_id", "date"],
                                            how="left").d.fillna(0.0).to_numpy()
    return d


def etl(raw_dir: Path, careful: bool = True) -> pd.DataFrame:
    """10-minute summaries with the windows schema, plus `width_map`, `coverage`, frame-fault counts
    (`n_oor`, `n_dup`, `n_ooo`), `hour_meter` and `flags` (semicolon-separated)."""
    raw_dir = Path(raw_dir)
    w, clears = _aggregate(raw_dir)
    machines = pd.read_parquet(raw_dir / "machines.parquet")
    days = pd.read_parquet(raw_dir / "days.parquet")
    events = pd.read_parquet(raw_dir / "events.parquet")
    days["date"] = pd.to_datetime(days.date).astype("datetime64[ns]")
    events["ts"] = pd.to_datetime(events.ts).astype("datetime64[ns]")
    w["date"] = w.ts.dt.normalize()
    w["hour"] = ((w.ts - w.date).dt.total_seconds() / 3600.0).astype(np.float32)
    w = w.merge(days, on=["machine_id", "date"], how="left", validate="many_to_one")
    w = w.merge(machines[["machine_id", "width_soy_m", "width_corn_m"]], on="machine_id", how="left")
    soy = w.crop.astype(str).to_numpy() == "soy"
    w["width_map"] = np.where(soy, w.width_soy_m, w.width_corn_m)
    flags = w.pop("_stuck").astype(str)

    # service log: the plug window, and the first window after any stop
    ev = events[["machine_id", "ts", "kind"]]
    plug_at = pd.MultiIndex.from_frame(ev[ev.kind == "plug"][["machine_id", "ts"]])
    any_at = pd.MultiIndex.from_frame(ev[["machine_id", "ts"]])
    here = pd.MultiIndex.from_frame(w[["machine_id", "ts"]])
    w["plug"] = here.isin(plug_at).astype(np.int8)
    prev = w.groupby("machine_id").ts.shift(1)
    w["after_downtime"] = pd.MultiIndex.from_arrays([w.machine_id, prev]).isin(any_at).astype(np.int8)

    # telemetry: windows that arrived in part, and long silences that no stop explains
    flags = _add_flag(flags, w.coverage < COVERAGE_MIN, "gap")
    same_day = prev.dt.normalize() == w.date
    jump = (w.ts - prev).dt.total_seconds() / 60.0
    flags = _add_flag(flags, same_day & (jump >= JUMP_MIN) & (w.after_downtime == 0), "gap_before")

    # trouble codes cleared at the dealer: the history before the clear is unknown
    if len(clears):
        c = clears.assign(date=pd.to_datetime(clears.date).astype("datetime64[ns]"),
                          t_clear=pd.to_datetime(clears.t_clear).astype("datetime64[ns]"))
        t_clear = w[["machine_id", "date"]].merge(c, on=["machine_id", "date"], how="left").t_clear
        lost = (w.ts < t_clear).to_numpy()
        flags = _add_flag(flags, lost, "dtc_cleared")
        if careful:
            w.loc[lost, "dtc"] = -1.0

    # header width against the register for the crop being cut
    stale = (w.header_width - w.width_map).abs().to_numpy() > WIDTH_TOL
    flags = _add_flag(flags, stale, "stale_width")
    if careful:
        w["header_width"] = w.width_map

    # mass flow against the scale tickets
    md = ["machine_id", "date"]
    sacks = (w.mass_flow * WINDOW_S / SACK_KG).groupby([w.machine_id, w.date]).sum(min_count=1)
    ratio = (sacks / days.set_index(md).delivered_sc.reindex(sacks.index)).rename("_ratio")
    w = w.merge(ratio.reset_index(), on=md, how="left")
    off = (np.abs(np.log(w._ratio)) > MASSFLOW_TOL).to_numpy()
    flags = _add_flag(flags, off, "massflow_uncal")
    if careful:
        w.loc[off, "mass_flow"] = w.mass_flow[off] / w._ratio[off]

    # grain moisture against the moisture on the tickets
    day_mean = w.groupby(md).grain_moisture.transform("mean")
    drift = (np.abs(day_mean - w.delivered_moisture) > MOISTURE_TOL).to_numpy()
    flags = _add_flag(flags, drift, "moisture_drift")
    if careful:
        w.loc[drift, "grain_moisture"] = np.nan

    # loss sensor gain: the day's residual from the fleet's loss model, far from the machine's other days
    for c in LOSS:
        d = _loss_gain_shift(w, c)
        hit = np.abs(d) > LOSS_TOL
        flags = _add_flag(flags, hit, f"loss_gain:{c}")
        if careful:
            w.loc[hit, c] = w[c][hit] / np.exp(d[hit])

    w["flags"] = flags.str.lstrip(";").to_numpy()
    w["area_ha"] = w.ground_speed * w.header_width / 10.0 / 6.0
    mog = w.crop.astype(str).map(MOG_REF).to_numpy(float)
    w["throughput"] = w.mass_flow * mog
    w["throughput_ratio"] = w.throughput / w.capacity
    w["throughput_target"] = (w.ground_speed / 3.6 * w.header_width * w.yield_sc_ha * SACK_KG / 10_000.0 * mog
                              / w.capacity)
    if not careful:
        bad = w["flags"].str.contains("gap")
        bad_days = pd.MultiIndex.from_frame(w.loc[bad, md].drop_duplicates())
        w = w[~pd.MultiIndex.from_frame(w[md]).isin(bad_days)]
    lead = ["machine_id", "operator_id", "group_id", "season", "ts", "date", "hour", "crop", "muni", "field_id",
            "power_class", "architecture", "capacity", "days_into_window", "dtc", "throughput_target", "throughput",
            "throughput_ratio", "area_ha", "plug", "after_downtime"]
    rest = [c for c in SENSOR_CHANNELS if c not in lead] + [c for c in DAY_COLS if c not in lead]
    tail = ["width_map", "coverage", "n_oor", "n_dup", "n_ooo", "hour_meter", "flags", "delivered_sc",
            "delivered_moisture"]
    out = w[lead + rest + tail].reset_index(drop=True)
    out["dtc"] = out.dtc.astype(np.int16)
    out["auto_feed"] = out.auto_feed.astype("Int8")
    return out


# ---------------------------------------------------------------- schema

def _width_ok(df: pd.DataFrame) -> pd.Series:
    return (df.header_width - df.width_map).abs() < WIDTH_TOL


def _hour_meter_rises(df: pd.DataFrame) -> pd.Series:
    s = df.sort_values(["machine_id", "ts"])
    ok = s.groupby("machine_id").hour_meter.diff().fillna(0.0) >= -1e-6
    return ok.reindex(df.index)


def _gaps_flagged(df: pd.DataFrame) -> pd.Series:
    return ~(df.coverage < COVERAGE_MIN) | df["flags"].str.contains("gap")


SummarySchema = pa.DataFrameSchema(
    columns={
        "machine_id": pa.Column(checks=pa.Check.ge(0)),
        "ts": pa.Column("datetime64[ns]"),
        "coverage": pa.Column(checks=pa.Check.in_range(0.0, 1.0)),
        "header_width": pa.Column(checks=pa.Check.in_range(3.0, 15.0)),
        "flags": pa.Column(str),
        **{c: pa.Column(checks=pa.Check.in_range(CHANNELS[c].lo, CHANNELS[c].hi), nullable=True)
           for c in SENSOR_CHANNELS if c != "header_width"},
    },
    checks=[pa.Check(_width_ok, name="width_matches_crop"),
            pa.Check(_hour_meter_rises, name="hour_meter_rises"),
            pa.Check(_gaps_flagged, name="gaps_flagged")],
    name="summary",
)
