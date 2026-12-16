"""Sensor readings: each mixes operation, wear and noise, as on a real CAN bus."""
from __future__ import annotations

import numpy as np


def rotor_pressure(ratio, load, straw, p_ref, noise, p, concave_wear=0.0):
    """Rotor drive pressure (bar): rises with feed, with built-up material, wet straw and a worn concave."""
    wet = 1.0 + p["pressure_wet_coef"] * np.maximum(straw - 15.0, 0.0)
    val = (p_ref * (0.3 + 0.7 * ratio) * (1.0 + p["pressure_load_coef"] * load) * wet
           * (1.0 + p["pressure_wear_coef"] * concave_wear))
    return val + p["pressure_sd"] * noise


def belt_slip(ratio, load, noise, p, belt_wear=0.0):
    """Drive belt slip (%), driver over driven pulley speed."""
    val = (p["slip_base"] + p["slip_ratio_coef"] * np.maximum(ratio - 0.9, 0.0)
           + p["slip_load_coef"] * load + 4.0 * belt_wear)
    return np.maximum(val + p["slip_sd"] * noise, 0.0)


def grain_moisture(straw, crop_is_soy, days_into_window, noise, p):
    """Grain moisture sensor (%): tracks the straw partly, dries along the harvest window."""
    soy = 12.0 + 0.22 * (straw - 14.0) + np.maximum(2.0 - 0.08 * days_into_window, 0.0)
    corn = 15.0 + 0.12 * (straw - 14.0) + np.maximum(7.0 - 0.12 * days_into_window, 0.0)
    return np.where(crop_is_soy, soy, corn) + p["grain_moist_sd"] * noise


# Extra channels, in the column order of the noise matrix drawn once per window.
CHANNELS = ("engine_rpm", "engine_load", "coolant_c", "oil_kpa", "dpf_soot", "fuel_lph", "feeder_rpm",
            "sieve_mm", "tailings", "loss_rotor", "loss_shoe", "mass_flow", "header_height", "hydro_oil_c",
            "hydro_charge_kpa", "screen_clog", "dtc")


def hourly_temp(tmax, tmin, hour):
    """Air temperature at a given hour: cosine cycle with the minimum near 03:00 and the maximum at 15:00."""
    return tmin + (tmax - tmin) * (0.5 + 0.5 * np.cos(2 * np.pi * (hour - 15.0) / 24.0))


def tailings_and_damage(ratio_eff, concave_wear, grain_dryness, rpm_dev, p):
    """Tailings volume (% of the return elevator) and broken grain (%).

    Worn concave bars and dry grain each add a little; together they add much more (planted combination 6).
    A faster rotor breaks more grain (combination 2)."""
    both = concave_wear * grain_dryness
    tail = (p["tail_base"] + p["tail_ratio"] * ratio_eff + p["tail_wear"] * concave_wear
            + p["tail_dry"] * grain_dryness + p["tail_both"] * both)
    dmg = (p["dmg_base"] + p["dmg_wear"] * concave_wear + p["dmg_dry"] * grain_dryness + p["dmg_both"] * both
           + p["dmg_rpm"] * np.maximum(rpm_dev, 0.0) / 100.0)
    return tail, dmg


def channels(state, z, p):
    """Every extra CAN channel for one window. `state` carries the true operating state, `z` the
    standard-normal noise matrix (n x len(CHANNELS)). Each reading mixes use, wear and noise.
    `dtc` is the active code: SPN 110 coolant, 100 oil pressure, 3719 soot, 1 hydrostatic charge
    (machine-specific), 0 none."""
    k = {c: z[:, i] for i, c in enumerate(CHANNELS)}
    load_pct = np.clip(p["eload_base"] + p["eload_ratio"] * state["ratio_nom"] + p["eload_speed"] * state["speed"]
                       + p["eload_dpf"] * state["wear_dpf"] + p["eload_sd"] * k["engine_load"], 15.0, 100.0)
    erpm = p["erpm_rated"] - p["erpm_droop"] * np.maximum(load_pct - 70.0, 0.0) + p["erpm_sd"] * k["engine_rpm"]
    coolant = (p["cool_base"] + p["cool_load"] * load_pct + p["cool_air"] * np.maximum(state["temp_h"] - 25.0, 0.0)
               + p["cool_clog"] * state["clog"] + p["cool_wear"] * state["wear_engine"] + p["cool_sd"] * k["coolant_c"])
    oil = (p["oil_base"] - p["oil_wear"] * state["wear_engine"] - p["oil_temp"] * np.maximum(coolant - 90.0, 0.0)
           + p["oil_sd"] * k["oil_kpa"])
    soot = np.clip(p["soot_base"] + p["soot_wear"] * state["wear_dpf"] + p["soot_sd"] * k["dpf_soot"], 0.0, 100.0)
    fuel = np.maximum(state["fuel_scale"] * load_pct + p["fuel_sd"] * k["fuel_lph"], 0.0)
    feeder = p["feeder_ratio"] * erpm + p["feeder_sd"] * k["feeder_rpm"]
    sieve = state["sieve_set"] + p["sieve_sd"] * k["sieve_mm"]
    tail = np.maximum(state["tailings"] * (1.0 + p["tail_noise"] * k["tailings"]), 0.0)
    loss_r = np.maximum(state["loss_rotor_pct"] * p["loss_gain"] * (1.0 + p["loss_noise"] * k["loss_rotor"]), 0.0)
    loss_s = np.maximum(state["loss_shoe_pct"] * p["loss_gain"] * (1.0 + p["loss_noise"] * k["loss_shoe"]), 0.0)
    flow = np.maximum(state["grain_kgs"] * (1.0 + p["flow_noise"] * k["mass_flow"]), 0.0)
    header = np.maximum(state["header_cm"] + p["header_sd"] * k["header_height"], 0.0)
    hydro_t = (p["hyd_base"] + p["hyd_air"] * np.maximum(state["temp_h"] - 20.0, 0.0) + p["hyd_wear"] * state["wear_hydro"]
               + p["hyd_speed"] * state["speed"] + p["hyd_sd"] * k["hydro_oil_c"])
    charge = p["chg_base"] - p["chg_wear"] * state["wear_hydro"] + p["chg_sd"] * k["hydro_charge_kpa"]
    clog = np.clip(state["clog"] + p["clog_sd"] * k["screen_clog"], 0.0, 100.0)
    dtc = np.where(coolant > p["dtc_coolant_c"], 110,
                   np.where(oil < p["dtc_oil_kpa"], 100,
                            np.where(soot > p["dtc_soot"], 3719,
                                     np.where(charge < p["dtc_charge_kpa"], 1, 0))))
    return {"engine_rpm": erpm, "engine_load": load_pct, "coolant_c": coolant, "oil_kpa": oil, "dpf_soot": soot,
            "fuel_lph": fuel, "feeder_rpm": feeder, "sieve_mm": sieve, "tailings": tail, "loss_rotor": loss_r,
            "loss_shoe": loss_s, "mass_flow": flow, "header_height": header, "hydro_oil_c": hydro_t,
            "hydro_charge_kpa": charge, "screen_clog": clog, "dtc": dtc.astype(np.int16)}
