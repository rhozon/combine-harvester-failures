"""Machine physics: effective capacity, rotor load, plugging hazard, grain loss, work rate."""
from __future__ import annotations

import numpy as np


def capacity_eff(cap_nom, straw, green, axial, p):
    """MOG capacity left after straw moisture and green stem (kg/s)."""
    coef = np.where(axial, p["moist_coef_axial"], p["moist_coef_tangential"])
    wet = np.exp(-coef * np.maximum(straw - p["moist_ref"], 0.0))
    return cap_nom * wet * (1.0 - p["green_coef"] * green)


def next_load(load, ratio, p):
    """Material that builds up in the rotor when feed passes the comfortable share of capacity."""
    return p["decay"] * load + np.maximum(ratio - p["thresh"], 0.0)


def plug_hazard(ratio_nom, ratio_eff, load, straw, green, rpm_dev, axial, skill, p, skill_direct=0.0):
    """Plugging hazard per 10-minute window (expected events).

    "loglinear": log risk is additive in the feed over nominal capacity, straw moisture (bounded) and green
    stem, so wet straw raises the risk by the same factor at any feed.
    "threshold": risk steps with the feed over effective capacity and grows with built-up material, up to a
    ceiling; wet straw acts through the lost capacity."""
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
