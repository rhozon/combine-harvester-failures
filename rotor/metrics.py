"""Prediction metrics: discrimination, accuracy and calibration of risks, and what an alarm in the cab buys
(warning time, false alarms, hours stopped avoided), plus recovery of the planted interactions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score


def td_auc(score: np.ndarray, label: np.ndarray) -> float:
    """Cumulative-dynamic AUC at one horizon: cases are windows followed by an event within the horizon."""
    label = np.asarray(label, int)
    if label.min() == label.max():
        return float("nan")
    return float(roc_auc_score(label, score))


def integrated_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Brier score averaged over horizons: column h holds the risk of an event within h windows."""
    probs, labels = np.atleast_2d(probs), np.atleast_2d(labels)
    return float(np.mean((probs - labels) ** 2))


def calibration_slope(p: np.ndarray, y: np.ndarray) -> float:
    """Slope of the logistic recalibration of y on logit(p); 1 when the risks are calibrated."""
    import statsmodels.api as sm
    x = logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))
    if np.ptp(x) == 0:                      # no spread in the risks: nothing to recalibrate
        return float("nan")
    fit = sm.GLM(np.asarray(y, float), sm.add_constant(x), family=sm.families.Binomial()).fit()
    return float(fit.params[1])


def _onsets(win: pd.DataFrame, alarm: np.ndarray) -> np.ndarray:
    alarm = np.asarray(alarm, bool)
    mid = win.machine_id.to_numpy()
    prev = np.r_[False, alarm[:-1]] & np.r_[False, mid[1:] == mid[:-1]]
    return alarm & ~prev


def _events_on(win, events):
    return events[events.machine_id.isin(win.machine_id.unique())].reset_index(drop=True)


def lead_time_min(win: pd.DataFrame, alarm: np.ndarray, events: pd.DataFrame, horizon_min: float = 60) -> np.ndarray:
    """Per event: minutes between the earliest alarm of its machine in the horizon before it and the event
    (NaN when no alarm came in that horizon). `win` is sorted by machine and time."""
    alarm = np.asarray(alarm, bool)
    ev = _events_on(win, events)
    out = np.full(len(ev), np.nan)
    for m, rows in win.groupby("machine_id", sort=False).indices.items():
        t = win.ts.to_numpy()[rows][alarm[rows]]
        for i in np.flatnonzero(ev.machine_id.to_numpy() == m):
            te = ev.ts.to_numpy()[i]
            ok = t[(t <= te) & (t >= te - np.timedelta64(int(horizon_min * 60), "s"))]
            if len(ok):
                out[i] = (te - ok.min()) / np.timedelta64(1, "m")
    return out


def _false_onsets(win, alarm, events, horizon_min):
    on = _onsets(win, alarm)
    ev = _events_on(win, events)
    false = 0
    for m, rows in win.groupby("machine_id", sort=False).indices.items():
        t_on = win.ts.to_numpy()[rows][on[rows]]
        te = np.sort(ev.ts.to_numpy()[ev.machine_id.to_numpy() == m])
        k = np.searchsorted(te, t_on, side="left")
        nxt = np.where(k < len(te), te[np.minimum(k, max(len(te) - 1, 0))] if len(te) else t_on, np.datetime64("NaT"))
        hit = (nxt - t_on) <= np.timedelta64(int(horizon_min * 60), "s")
        false += int(np.sum(~hit))
    return false


def false_alarms_per_day(win: pd.DataFrame, alarm: np.ndarray, events: pd.DataFrame,
                         horizon_min: float = 60) -> float:
    """Alarm onsets not followed by an event within the horizon, per machine-day worked."""
    days = win[["machine_id", "date"]].drop_duplicates().shape[0]
    return _false_onsets(win, alarm, events, horizon_min) / max(days, 1)


def downtime_avoided_h(win: pd.DataFrame, alarm: np.ndarray, events: pd.DataFrame, horizon_min: float = 60,
                       act_min: float = 10, alarm_cost_h: float = 0.1, avoid_share: float = 1.0) -> float:
    """Hours stopped the alarms could save: downtime of events warned at least `act_min` ahead, times the share
    an action avoids (1 gives an upper bound), minus `alarm_cost_h` for each false alarm acted upon."""
    ev = _events_on(win, events)
    lead = lead_time_min(win, alarm, events, horizon_min)
    saved = float(ev.downtime_h.to_numpy()[np.nan_to_num(lead, nan=-1.0) >= act_min].sum()) * avoid_share
    return saved - alarm_cost_h * _false_onsets(win, alarm, events, horizon_min)


def _norm(name: str) -> frozenset:
    return frozenset(part.strip() for part in name.split(" x "))


def interaction_recovery(found: set, true: set) -> tuple[float, float]:
    """Precision and recall of the interactions a method reports against the planted ones (names 'a x b',
    order free). Precision is NaN when nothing was reported."""
    f, t = {_norm(x) for x in found}, {_norm(x) for x in true}
    hit = len(f & t)
    return (hit / len(f) if f else float("nan"), hit / len(t) if t else float("nan"))
