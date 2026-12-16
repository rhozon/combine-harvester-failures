"""Sensor readings: each mixes operation, wear and noise, as on a real CAN bus."""
from __future__ import annotations

import numpy as np


def rotor_pressure(ratio, load, straw, p_ref, noise, p, concave_wear=0.0):
    """Rotor drive pressure (bar): rises with feed, with built-up material, wet straw and a worn concave."""
    wet = 1.0 + p["pressure_wet_coef"] * np.maximum(straw - 15.0, 0.0)
    val = p_ref * (0.3 + 0.7 * ratio) * (1.0 + p["pressure_load_coef"] * load) * wet * (1.0 + 0.2 * concave_wear)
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
