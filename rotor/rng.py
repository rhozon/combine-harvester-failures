"""Counter-based random numbers.

Every draw is a pure function of (seed, stream, key1, key2, key3), so the same machine, day and
window get the same uniform under any policy. Changing a decision changes what the uniforms are
compared against, never the uniforms themselves (common random numbers).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtri

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_K = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
      np.uint64(0x165667B19E3779F9), np.uint64(0xD6E8FEB86659FD93))
_S30, _S27, _S31, _S11 = (np.uint64(s) for s in (30, 27, 31, 11))


def _mix(x: np.ndarray) -> np.ndarray:
    x = x ^ (x >> _S30)
    x = x * _M1
    x = x ^ (x >> _S27)
    x = x * _M2
    return x ^ (x >> _S31)


def _u64(a) -> np.ndarray:
    return np.asarray(a).astype(np.int64).astype(np.uint64)


def uniform(seed: int, stream: int, k1=0, k2=0, k3=0) -> np.ndarray:
    """Uniform(0, 1) draws, broadcast over the key arrays."""
    with np.errstate(over="ignore"):
        h = _mix(_u64(seed) * _K[0] + _u64(stream))
        h = _mix(h ^ (_u64(k1) * _K[1]))
        h = _mix(h ^ (_u64(k2) * _K[2]))
        h = _mix(h ^ (_u64(k3) * _K[3]))
    return ((h >> _S11).astype(np.float64) + 0.5) * 2.0 ** -53


def normal(seed: int, stream: int, k1=0, k2=0, k3=0) -> np.ndarray:
    return ndtri(uniform(seed, stream, k1, k2, k3))


# Stream ids: one per kind of draw, never reused for another purpose.
class S:
    FLEET = 1
    GROUP = 2
    MACHINE = 3
    OPERATOR = 4
    PERM = 5
    SEGMENT = 6
    FIELD = 7
    DAY_NOISE = 8
    FORECAST = 9
    WIN_DENSITY = 10
    WIN_OPERATOR = 11
    PLUG = 12
    PLUG_DOWN = 13
    SENSOR = 14
    START = 15
    RPM = 16
    FAIL = 20          # + kind index
    FAIL_DOWN = 40     # + kind index
    REPAIR = 60        # + kind index
    WEAR = 80          # + component index
    CONNECT = 100
    EXIT = 101
    REVIEW = 102
    AUTO = 103
    SENSOR2 = 110      # + sensor index
