"""Crop state: hourly humidity, straw moisture with dew, green stem, field draws."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

from .rng import S, normal, uniform


def hourly_rh(rh_mean, tmax, tmin, hour, p):
    """Relative humidity at a given hour: cosine cycle peaking at 05:00, amplitude from the daily range."""
    amp = np.clip(p["rh_amp_per_c"] * (tmax - tmin), p["rh_amp_min"], p["rh_amp_max"])
    return np.clip(rh_mean + amp * np.cos(2 * np.pi * (hour - 5.0) / 24.0), 10.0, 100.0)


def emc(rh, p):
    """Straw equilibrium moisture (% wet basis), near 18% at 87% RH."""
    return p["emc_a"] + p["emc_b"] * (rh / p["emc_rh_ref"]) ** p["emc_pow"]


def dew_excess(rh_mean, tmax, tmin, rain_prev, rain_today, wind, p):
    """Surface water on the straw at sunrise, in moisture points above equilibrium."""
    rh_dawn = hourly_rh(rh_mean, tmax, tmin, 5.0, p)
    dew = p["dew_max"] * np.clip((rh_dawn - p["dew_rh_lo"]) / p["dew_rh_span"], 0.0, 1.0)
    dew = dew * (1.0 - 0.25 * np.clip(wind - 2.0, 0.0, 2.0))
    return dew + p["dew_rain_coef"] * np.minimum(rain_prev + rain_today, 20.0)


def expected_straw(hour, rh_mean, tmax, tmin, rain_prev, rain_today, wind, p):
    """Straw moisture implied by the day's weather alone (what a careful operator can anticipate)."""
    base = emc(hourly_rh(rh_mean, tmax, tmin, hour, p), p)
    d = dew_excess(rh_mean, tmax, tmin, rain_prev, rain_today, wind, p)
    return base + d * np.exp(-np.maximum(hour - p["sunrise"], 0.0) / p["tau_h"])


def day_straw_noise(seed, machine, day, p):
    return p["day_sd"] * normal(seed, S.DAY_NOISE, machine, day, 0)


def field_draws(seed, field_id, crop_is_soy, crops):
    """Field-level yield (sc/ha), MOG ratio, green-stem base share, straw offset."""
    u = uniform(seed, S.FIELD, field_id, 0)
    soy_lo, soy_hi = crops["soy"]["yield_sc_ha"]
    corn_lo, corn_hi = crops["corn"]["yield_sc_ha"]
    yld = np.where(crop_is_soy, soy_lo + u * (soy_hi - soy_lo), corn_lo + u * (corn_hi - corn_lo))
    mog = np.where(crop_is_soy, crops["soy"]["mog_ratio"], crops["corn"]["mog_ratio"])
    mog = mog * (1.0 + 0.10 * normal(seed, S.FIELD, field_id, 1))
    return yld, np.clip(mog, 0.2, 3.0)


def green_stem(seed, field_id, crop_is_soy, days_into_window, p):
    g0 = beta.ppf(uniform(seed, S.FIELD, field_id, 2), p["a"], p["b"])
    return np.where(crop_is_soy, g0 * np.exp(-days_into_window / p["decay_days"]), 0.0)


def field_straw_offset(seed, field_id, sd):
    return sd * normal(seed, S.FIELD, field_id, 3)
