"""Operator behaviour: day plan, throughput target with rain rush, feedback on rotor pressure, day settings."""
from __future__ import annotations

import numpy as np

from .rng import S, normal, uniform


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


def day_settings(seed, machine, day, season, skill, management, crop_is_soy, rain_forecast, auto_capable, pop):
    """Natural day choices besides the hours and the target: hours between chaff blowing, cutterbar height,
    automatic feed control and sieve opening.

    Rain coming makes the operator skip blowing (the interval doubles). Skilled operators and well-managed
    groups blow more often. Automatic feed is used on capable machines by most operators who have it."""
    blow = (pop["blow_h"] + pop["blow_skill"] * skill + pop["blow_mgmt"] * management
            + pop["blow_sd"] * normal(seed, S.START, machine, season, 7))
    blow = np.clip(blow, pop["blow_min_h"], pop["blow_max_h"]) * (1.0 + pop["blow_rain"] * rain_forecast)
    header = np.where(crop_is_soy,
                      pop["header_soy_cm"] + pop["header_skill"] * skill
                      + pop["header_sd"] * normal(seed, S.START, machine, day, 8),
                      pop["header_corn_cm"] + pop["header_corn_sd"] * normal(seed, S.START, machine, day, 9))
    uses = uniform(seed, S.AUTO, machine, season) < pop["auto_use"]
    auto = np.asarray(auto_capable, bool) & uses
    sieve = np.where(crop_is_soy, pop["sieve_soy_mm"], pop["sieve_corn_mm"]) + pop["sieve_sd"] * normal(
        seed, S.RPM, machine, season, 4)
    return blow, np.maximum(header, 3.0), auto, sieve
