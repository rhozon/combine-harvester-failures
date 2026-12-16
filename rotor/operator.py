"""Operator behaviour: day plan, throughput target with rain rush, and feedback on rotor pressure."""
from __future__ import annotations

import numpy as np

from .rng import S, normal


def operator_draws(seed, operator_ids, p):
    """Hidden skill and the personal pressure threshold (multiple of the crop's reference pressure)."""
    skill = normal(seed, S.OPERATOR, operator_ids, 0)
    thr = p["thr_mean"] + p["thr_skill"] * skill + p["thr_sd"] * normal(seed, S.OPERATOR, operator_ids, 1)
    return skill, thr


def day_plan(seed, machine, day, skill, rain_forecast, rain_today, exp_straw, slot_hours, pday, pop):
    """Natural start hour, end hour and base throughput target for a machine-day.

    Without a rain forecast the operator waits for the dew to dry and stops when it returns (as read
    from the day's weather); with a forecast he starts early, works late and ignores the dew.
    """
    start = (pday["start_hour"] + pop["skill_start_h"] * skill + pop["rain_start_h"] * rain_forecast
             + pop["start_sd"] * normal(seed, S.START, machine, day, 0))
    end = (pday["end_hour"] + pop["rain_end_h"] * rain_forecast
           + pop["end_sd"] * normal(seed, S.START, machine, day, 1))
    wait = (pop["wait_straw"] + pop["wait_straw_skill"] * skill
            + pop["wait_straw_sd"] * normal(seed, S.START, machine, day, 3))
    morning = slot_hours[None, :] <= 13.0
    dry = (exp_straw <= wait[:, None]) & morning
    dry_hour = np.where(dry.any(axis=1), slot_hours[np.argmax(dry, axis=1)], 13.0)
    evening = slot_hours[None, :] >= 15.0
    wet = (exp_straw >= pop["stop_straw"]) & evening
    wet_hour = np.where(wet.any(axis=1), slot_hours[np.argmax(wet, axis=1)], 24.0)
    calm = rain_forecast < 0.5
    start = np.where(calm, np.maximum(start, dry_hour), start)
    end = np.where(calm, np.minimum(end, wet_hour), end)
    start = start + np.where(rain_today >= pday["rain_delay_mm"], pday["rain_delay_h"], 0.0)
    base = (pop["base_target"] + pop["skill_target"] * skill + pop["rain_target"] * rain_forecast
            + pop["day_sd"] * normal(seed, S.START, machine, day, 2))
    return start, end, np.clip(base, pop["target_min"], pop["target_max"])


def natural_target(prev_target, base, pressure_lag, thr_abs, first, after_plug, noise, pop):
    """Throughput target this window: cut after high pressure, creep back toward the base otherwise."""
    cut = prev_target - pop["cut"]
    creep = np.minimum(base, prev_target + pop["recover"])
    u = np.where(pressure_lag > thr_abs, cut, creep)
    u = np.where(first, base, u)
    u = np.where(after_plug, np.minimum(u, base - pop["after_plug_cut"]), u)
    return np.clip(u + pop["window_sd"] * noise, pop["target_min"], pop["target_max"])
