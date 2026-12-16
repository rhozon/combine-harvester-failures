"""Interventions on decisions. A policy never touches weather, fields, operators' draws or failures.

The world calls a policy at three levels with a state dict (`state["level"]`):
- "season": off-season review choice per machine;
- "day": start and end hour, cleaning interval, automation switch;
- "window": throughput target and rotor speed every 10 minutes.
A policy returns a dict of overrides for that level ({} keeps the operator's own choice).
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Policy(Protocol):
    def __call__(self, state: dict) -> dict: ...


class ObservedPolicy:
    """The operators' own behaviour (the natural course)."""

    def __call__(self, state: dict) -> dict:
        return {}

    def __repr__(self) -> str:
        return "ObservedPolicy()"


class StaticThroughput:
    """Hold the throughput target at a fixed share of nominal capacity, ignoring the cab readings."""

    def __init__(self, target: float):
        self.target = float(target)

    def __call__(self, state: dict) -> dict:
        if state["level"] != "window":
            return {}
        return {"throughput_target": np.full(len(state["machine_id"]), self.target)}

    def __repr__(self) -> str:
        return f"StaticThroughput({self.target})"


class WaitDew:
    """Start only once the straw moisture expected from the day's weather is at or below a threshold."""

    def __init__(self, max_straw_moisture: float, latest_hour: float = 13.0):
        self.max_straw = float(max_straw_moisture)
        self.latest = float(latest_hour)

    def __call__(self, state: dict) -> dict:
        if state["level"] != "day":
            return {}
        hours = state["slot_hours"]
        ok = state["expected_straw"] <= self.max_straw            # machines x slots
        ok &= hours[None, :] >= 6.0
        first = np.where(ok.any(axis=1), hours[np.argmax(ok, axis=1)], self.latest)
        return {"start_hour": np.minimum(first, self.latest)}

    def __repr__(self) -> str:
        return f"WaitDew({self.max_straw})"


class StartAt:
    """Start at a fixed clock hour."""

    def __init__(self, hour: float):
        self.hour = float(hour)

    def __call__(self, state: dict) -> dict:
        if state["level"] != "day":
            return {}
        return {"start_hour": np.full(len(state["machine_id"]), self.hour)}

    def __repr__(self) -> str:
        return f"StartAt({self.hour})"


class ReduceOnPressure:
    """Dynamic rule: cut the target by `cut` (share) after a window whose rotor pressure passed the
    crop's `quantile` of the natural-course pressure; otherwise creep back toward the day's base."""

    def __init__(self, quantile: float, cut: float, recover: float = 0.04):
        self.quantile, self.cut, self.recover = float(quantile), float(cut), float(recover)

    def __call__(self, state: dict) -> dict:
        if state["level"] != "window":
            return {}
        thr = state["pressure_threshold"](self.quantile)
        lag_u, base = state["throughput_target_lag"], state["target_base"]
        u = np.where(state["rotor_pressure_lag"] > thr, lag_u * (1.0 - self.cut),
                     np.minimum(base, lag_u + self.recover))
        return {"throughput_target": np.where(state["first"], base, u)}

    def __repr__(self) -> str:
        return f"ReduceOnPressure({self.quantile}, {self.cut})"


class Joint:
    """Apply several policies; later ones win on the same decision."""

    def __init__(self, *policies: Policy):
        self.policies = policies

    def __call__(self, state: dict) -> dict:
        out: dict = {}
        for p in self.policies:
            out.update(p(state))
        return out

    def __repr__(self) -> str:
        return "Joint(" + ", ".join(map(repr, self.policies)) + ")"


class BlowEvery:
    """Stop to blow chaff off the engine bay and the rotary screen after this many operating hours."""

    def __init__(self, hours: float):
        self.hours = float(hours)

    def __call__(self, state: dict) -> dict:
        if state["level"] != "day":
            return {}
        return {"blow_every_h": np.full(len(state["machine_id"]), self.hours)}

    def __repr__(self) -> str:
        return f"BlowEvery({self.hours})"


class AutoFeed:
    """Switch the automatic feed control on or off for every machine (on means a retrofit where missing)."""

    def __init__(self, on: bool):
        self.on = bool(on)

    def __call__(self, state: dict) -> dict:
        if state["level"] != "day":
            return {}
        return {"auto_feed": np.full(len(state["machine_id"]), self.on)}

    def __repr__(self) -> str:
        return f"AutoFeed({self.on})"


class Review:
    """Off-season review: full (every wear part checked and replaced as needed) or partial."""

    def __init__(self, full: bool):
        self.full = bool(full)

    def __call__(self, state: dict) -> dict:
        if state["level"] != "season":
            return {}
        return {"review_full": np.full(len(state["machine_id"]), self.full)}

    def __repr__(self) -> str:
        return f"Review({self.full})"


class RotorRpm:
    """Run the rotor at the crop's recommended speed plus a fixed offset (rpm), every day."""

    def __init__(self, rpm: float):
        self.rpm = float(rpm)

    def __call__(self, state: dict) -> dict:
        if state["level"] != "day":
            return {}
        return {"rotor_rpm_offset": np.full(len(state["machine_id"]), self.rpm)}

    def __repr__(self) -> str:
        return f"RotorRpm({self.rpm})"
