"""Machine physics: effective capacity, rotor load, plugging and failure hazards, wear, grain loss, work rate."""
from __future__ import annotations

import numpy as np
from scipy.special import gammaincinv

from .rng import S, uniform

# Wear components, in the column order of the wear arrays. DPF soot has no failure of its own.
COMPONENTS = ("belt", "bearing", "engine", "knife", "hydro", "concave", "dpf")
# Failure kinds that end a window, with the component each one repairs (None: no single component).
FAILURES = {"belt": 0, "bearing": 1, "engine_cooling": 2, "knife": 3, "hydrostatic": 4, "concave": 5,
            "fire": None}


def capacity_eff(cap_nom, straw, green, axial, p):
    """MOG capacity left after straw moisture and green stem (kg/s)."""
    coef = np.where(axial, p["moist_coef_axial"], p["moist_coef_tangential"])
    wet = np.exp(-coef * np.maximum(straw - p["moist_ref"], 0.0))
    return cap_nom * wet * (1.0 - p["green_coef"] * green)


def next_load(load, ratio, p):
    """Material that builds up in the rotor when feed passes the comfortable share of capacity."""
    return p["decay"] * load + np.maximum(ratio - p["thresh"], 0.0)


def plug_hazard(ratio_nom, ratio_eff, load, straw, green, rpm_dev, axial, skill, p, skill_direct=0.0,
                concave_wear=0.0, concave_dev=0.0):
    """Plugging hazard per 10-minute window (expected events).

    "loglinear": log risk is additive in the feed over nominal capacity, straw moisture (bounded) and green
    stem, so wet straw raises the risk by the same factor at any feed.
    "threshold": risk steps with the feed over effective capacity and grows with built-up material, up to a
    ceiling; wet straw acts through the lost capacity.
    Both forms rise with worn concave bars and with a concave set tighter than recommended (`concave_dev` < 0)."""
    if p["form"] == "threshold":
        ratio = ratio_eff
        base = np.where(ratio < 0.95, 0.6, np.where(ratio < 1.15, 2.5, 6.0)) * p["h0"]
        base = base * np.minimum(1.0 + p["load_coef"] * load, 2.5)
        base = base * np.where((~axial) & (straw > p["tangential_wet_straw"]), p["tangential_wet_mult"], 1.0)
    else:
        ratio = ratio_nom
        wet_coef = np.where(axial, p["wet_coef_axial"], p["wet_coef_tangential"])
        wet = np.clip(straw - p["wet_ref"], 0.0, p["wet_span"])
        base = p["h0"] * np.exp(p["ratio_coef"] * (ratio - p["ratio_ref"]) + wet_coef * wet
                                + p["green_coef"] * green)
    combo = (ratio > p["combo_ratio"]) & (straw > p["combo_straw"]) & (green > p["combo_green"])
    h = base * np.where(combo, p["combo_mult"], 1.0)
    h = h * np.exp(-p["rpm_coef"] * rpm_dev)
    h = h * np.exp(p["concave_wear_coef"] * concave_wear - p["concave_gap_coef"] * concave_dev)
    return h * np.exp(skill_direct * -skill)


def loss_pct(ratio, rpm_dev, p):
    """Separation and shoe loss, percent of yield."""
    curve = p["curve_pct"] * np.exp(p["curve_k"] * (ratio - 1.0)) * np.exp(-p["rpm_coef"] * rpm_dev)
    return p["base_pct"] + curve


def speed_for_target(target, cap_nom, width_m, yield_sc_ha, mog_ratio, lo_hi):
    """Ground speed (km/h) that feeds `target` x nominal capacity of MOG."""
    kg_m2 = yield_sc_ha * 60.0 / 10_000.0
    v_ms = target * cap_nom / (width_m * kg_m2 * mog_ratio)
    return np.clip(v_ms * 3.6, lo_hi[0], lo_hi[1])


def mog_feed(speed_kmh, width_m, yield_sc_ha, mog_ratio, density):
    kg_m2 = yield_sc_ha * 60.0 / 10_000.0
    return speed_kmh / 3.6 * width_m * kg_m2 * mog_ratio * density


def area_ha(speed_kmh, width_m, hours):
    return speed_kmh * width_m / 10.0 * hours


def failure_hazards(wear, clog, temp_h, rh_h, engine_load, rpm_dev, header_cm, stones, speed, ratio_eff,
                    tailings, p):
    """Hazard of each failure kind per 10-minute window, given the wear (n x 7) and the window's conditions.

    Planted structure: a faster rotor wears belts and bearings; a clogged screen in hot air overheats the
    engine; a low cutterbar in stony ground at high speed breaks knife sections far beyond the sum of the
    three; heavy tailings load the bearings. Fire exists only where `fire_on` is set."""
    w = np.asarray(wear, float)
    beta = p["wear_coef"]
    per_h = {}
    rpm = np.asarray(rpm_dev, float) / 100.0
    over = np.maximum(np.asarray(ratio_eff, float) - 1.0, 0.0)
    hot = np.maximum(np.asarray(temp_h, float) - p["hot_ref_c"], 0.0)
    per_h["belt"] = p["belt_h0"] * np.exp(beta * w[:, 0] + p["belt_rpm"] * rpm) * (1.0 + p["belt_over"] * over)
    per_h["bearing"] = (p["bearing_h0"] * np.exp(beta * w[:, 1] + p["bearing_rpm"] * rpm)
                        * (1.0 + p["bearing_tailings"] * np.maximum(np.asarray(tailings, float) - p["tailings_ref"], 0.0)))
    per_h["engine_cooling"] = (p["engine_h0"] * np.exp(beta * w[:, 2] + p["engine_hot"] * hot)
                               * (1.0 + p["engine_clog"] * np.asarray(clog, float))
                               * (1.0 + p["engine_load"] * np.maximum(np.asarray(engine_load, float) - 80.0, 0.0)))
    low = np.asarray(header_cm, float) < p["knife_low_cm"]
    st = np.asarray(stones, bool)
    fast = np.asarray(speed, float) > p["knife_fast_kmh"]
    platform = np.where(np.asarray(header_cm, float) < p["cutterbar_max_cm"], 1.0, p["knife_corn_head"])
    combo = 1.0 + p["knife_single"] * (low + st + fast) + p["knife_triple"] * (low & st & fast)
    per_h["knife"] = p["knife_h0"] * np.exp(beta * w[:, 3]) * platform * combo
    per_h["hydrostatic"] = (p["hydro_h0"] * np.exp(beta * w[:, 4] + p["hydro_hot"] * hot)
                            * (1.0 + p["hydro_speed"] * np.maximum(np.asarray(speed, float) - 8.0, 0.0)))
    per_h["concave"] = p["concave_h0"] * np.exp(beta * w[:, 5]) * (1.0 + p["concave_over"] * over)
    dry_air = np.clip((p["fire_rh_ref"] - np.asarray(rh_h, float)) / 30.0, 0.0, 1.0)
    per_h["fire"] = (float(p["fire_on"]) * p["fire_h0"] * (np.asarray(clog, float) / 50.0) ** 2
                     * np.exp(p["fire_hot"] * hot) * dry_air)
    return {k: v / 6.0 for k, v in per_h.items()}


def wear_intensity(agg, p):
    """Daily wear intensity per component (n x 7), from the day's operating aggregates.

    `agg` holds per-machine means over the day's windows: ratio_eff, rpm_dev, speed, engine_load, tailings,
    hot (degrees over the hot reference), soy (share of windows in soy), low_stony (share of windows cutting
    low in stony ground)."""
    rpm = agg["rpm_dev"] / 100.0
    over = np.maximum(agg["ratio_eff"] - 0.9, 0.0)
    out = np.stack([
        np.exp(p["belt_rpm"] * rpm) * (1.0 + p["over"] * over),
        np.exp(p["bearing_rpm"] * rpm) * (1.0 + p["tailings"] * np.maximum(agg["tailings"] - 10.0, 0.0)),
        (1.0 + p["engine_load"] * np.maximum(agg["engine_load"] - 60.0, 0.0)) * np.exp(p["hot"] * agg["hot"]),
        (p["knife_corn"] + (1.0 - p["knife_corn"]) * agg["soy"]) * (1.0 + p["knife_low_stony"] * agg["low_stony"]),
        (1.0 + p["hydro_speed"] * np.maximum(agg["speed"] - 7.0, 0.0)) * np.exp(p["hot"] * agg["hot"]),
        1.0 + p["over"] * over,
        1.0 + p["dpf_load"] * np.maximum(agg["engine_load"] - 50.0, 0.0),
    ], axis=1)
    return out * np.asarray(p["rate"])[None, :]


def wear_increment(seed, machine, day, hours, intensity, management, p):
    """Gamma-process increments for one day (n x 7): shape grows with operating hours and intensity, so wear
    only rises, in jumps. Better-managed groups wear more slowly."""
    shape = hours[:, None] * intensity * np.exp(-p["mgmt_coef"] * management)[:, None] / p["scale"]
    u = uniform(seed, S.WEAR, machine[:, None], day, np.arange(len(COMPONENTS))[None, :])
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    inc = np.where(shape > 0, gammaincinv(np.maximum(shape, 1e-12), u), 0.0) * p["scale"]
    return np.nan_to_num(inc, nan=0.0, posinf=0.0)


def repair_factor(u, management, p):
    """Share of the pre-failure wear left after a field repair: always above zero and below one."""
    f = p["repair_lo"] + u * (p["repair_hi"] - p["repair_lo"]) - p["repair_mgmt"] * management
    return np.clip(f, 0.05, 0.9)
