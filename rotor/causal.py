"""Causal estimators. Every function takes observed data only (a `windows`-schema frame or a panel
built from it); hidden columns never reach this module.

C1 naive regression, C2 adjustment from the causal graph, C5 parametric g-formula (sequential, with
a time-varying confounder moved by past decisions). Later estimators are added below.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .types import Est, GModels

Z95 = 1.959963984540054


# ---------------------------------------------------------------- linear regression with cluster SE

def _design_matrix(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, list[str]]:
    parts, names = [np.ones((len(df), 1))], ["const"]
    for c in cols:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object:
            dm = pd.get_dummies(s.astype(str), prefix=c, drop_first=True, dtype=float)
            parts.append(dm.to_numpy())
            names += list(dm.columns)
        else:
            parts.append(s.to_numpy(dtype=float)[:, None])
            names.append(c)
    return np.hstack(parts), names


def ols_cluster(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and cluster-robust covariance (CR1)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    u = y - X @ beta
    codes, uniq = pd.factorize(groups)
    G = len(uniq)
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, codes, X * u[:, None])
    n, k = X.shape
    adj = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    cov = adj * XtX_inv @ (S.T @ S) @ XtX_inv
    return beta, cov


def _slope_est(df, outcome, treatment, cols, levels, scale, cluster, note) -> Est:
    d = df.dropna(subset=[outcome, treatment] + cols)
    X, names = _design_matrix(d, [treatment] + cols)
    beta, cov = ols_cluster(d[outcome].to_numpy(float), X, d[cluster].to_numpy())
    j = names.index(treatment)
    delta = (levels[0] - levels[1]) * scale
    v, se = beta[j] * delta, np.sqrt(cov[j, j]) * abs(delta)
    return Est(float(v), float(se), (float(v - Z95 * se), float(v + Z95 * se)), note)


def naive(df: pd.DataFrame, outcome: str, treatment: str, controls: list[str],
          levels: tuple[float, float] = (0.9, 0.7), scale: float = 600.0, cluster: str = "machine_id") -> Est:
    """C1: the outcome on the decision plus every reading available, as a prediction model would."""
    return _slope_est(df, outcome, treatment, controls, levels, scale, cluster, "C1 naive: all readings as controls")


def dag_adjusted(df: pd.DataFrame, outcome: str, treatment: str, adjust: list[str],
                 levels: tuple[float, float] = (0.9, 0.7), scale: float = 600.0, cluster: str = "machine_id") -> Est:
    """C2: the outcome on the decision plus the back-door set read from the causal graph."""
    return _slope_est(df, outcome, treatment, adjust, levels, scale, cluster, "C2 graph adjustment set")


# ---------------------------------------------------------------- parametric g-formula

@dataclass
class GSpec:
    seq_id: str                    # one sequence = one machine-day
    order: str                     # position inside the sequence
    treatment: str
    state: str                     # time-varying confounder, simulated under the policy
    outcome: str
    outcome_family: str            # "logit" or "gaussian"
    covariates: list[str]          # natural-course covariates (not moved by the decision)
    interactions: list[str] = field(default_factory=list)   # covariates interacted with the treatment
    squares: list[str] = field(default_factory=list)
    lag_cols: dict = field(default_factory=dict)            # lag column -> column it lags
    cluster: str = "machine_id"
    lag_treat_interactions: bool = True


def _features(cols: dict, spec: GSpec) -> np.ndarray:
    A = cols[spec.treatment]
    out = [np.ones_like(A), A]
    lags = list(spec.lag_cols)
    out += [cols[c] for c in lags]
    out += [cols[c] for c in spec.covariates]
    out += [A * cols[c] for c in spec.interactions]
    if spec.lag_treat_interactions:
        out += [A * cols[c] for c in lags]
    out += [cols[c] ** 2 for c in spec.squares]
    return np.column_stack(out)


def _logit_fit(X, y, ridge=1e-4, iters=60):
    """Penalised logistic regression by damped Newton steps (intercept unpenalised).

    The loss is averaged over rows, so `ridge` is a mild shrinkage on standardised features; step
    halving keeps every step downhill even when the design is near-collinear."""
    n, k = X.shape
    pen = np.full(k, ridge)
    pen[0] = 0.0

    def loss(b):
        eta = X @ b
        return (np.logaddexp(0.0, eta) - y * eta).mean() + 0.5 * (pen * b * b).sum()

    beta = np.zeros(k)
    p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    beta[0] = np.log(p0 / (1 - p0))
    f = loss(beta)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -35, 35)))
        g = X.T @ (p - y) / n + pen * beta
        H = X.T @ (X * (p * (1 - p))[:, None]) / n + np.diag(pen) + 1e-12 * np.eye(k)
        step = np.linalg.solve(H, g)
        t, improved = 1.0, False
        while t > 1e-6:
            nb = beta - t * step
            nf = loss(nb)
            if nf <= f:
                improved = True
                break
            t *= 0.5
        if not improved:
            break
        done = f - nf < 1e-12
        beta, f = nb, nf
        if done:
            break
    return beta


def _predict(X, beta, family):
    eta = X @ beta
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30))) if family == "logit" else eta


def _scale(X):
    """Standardise non-constant columns for a stable logistic fit; returns scaler to reuse."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    mu[0], sd[0] = 0.0, 1.0
    sd[sd == 0] = 1.0
    return mu, sd


def fit_gmodels(df: pd.DataFrame, spec: GSpec) -> GModels:
    cols = {c: df[c].to_numpy(float) for c in
            {spec.treatment, spec.state, spec.outcome, *spec.lag_cols, *spec.covariates}}
    X = _features(cols, spec)
    mu, sd = _scale(X)
    Xs = (X - mu) / sd
    y = cols[spec.outcome]
    by = _logit_fit(Xs, y) if spec.outcome_family == "logit" else np.linalg.lstsq(Xs, y, rcond=None)[0]
    L = cols[spec.state]
    bl = np.linalg.lstsq(Xs, L, rcond=None)[0]
    resid = L - Xs @ bl
    return GModels(spec, by, bl, resid, spec.outcome_family, columns=[mu, sd],
                   state_range=(float(L.min()), float(L.max())))


@dataclass
class _Seq:
    order_rows: list          # row indices per position k
    seq_codes: np.ndarray     # sequence code per row
    n_seq: int


def _sequences(df: pd.DataFrame, spec: GSpec) -> _Seq:
    codes, uniq = pd.factorize(df[spec.seq_id])
    pos = (pd.Series(df[spec.order].to_numpy()).groupby(codes).rank(method="first").to_numpy().astype(int) - 1)
    order_rows = [np.flatnonzero(pos == k) for k in range(int(pos.max()) + 1)]
    return _Seq(order_rows, codes, len(uniq))


def g_simulate(df: pd.DataFrame, models: GModels, policy: Callable[[dict], np.ndarray], seed: int,
               seq: _Seq | None = None) -> float:
    """Mean outcome per window when every sequence follows `policy` (Monte Carlo over the state)."""
    spec = models.spec
    seq = seq or _sequences(df, spec)
    rng = np.random.default_rng(seed)
    mu, sd = models.columns
    base = {c: df[c].to_numpy(float) for c in {spec.treatment, *spec.lag_cols, *spec.covariates}}
    prev = {src: np.zeros(seq.n_seq) for src in set(spec.lag_cols.values())}
    total, count = 0.0, 0
    for k, rows in enumerate(seq.order_rows):
        if not len(rows):
            continue
        sc = seq.seq_codes[rows]
        cols = {c: base[c][rows] for c in base}
        if k > 0:
            for lag, src in spec.lag_cols.items():
                cols[lag] = prev[src][sc]
        st = {"n": len(rows), "k": k, "rows": rows, "natural": cols[spec.treatment],
              "lag": {lag: cols[lag] for lag in spec.lag_cols}, "df": df}
        A = np.asarray(policy(st), float)
        cols[spec.treatment] = A
        X = (_features(cols, spec) - mu) / sd
        y_mu = _predict(X, models.beta_y, models.family)
        total += y_mu.sum()
        count += len(rows)
        L = np.clip(X @ models.beta_l + rng.choice(models.resid_l, size=len(rows)), *models.state_range)
        draws = {spec.state: L, spec.treatment: A}
        if spec.outcome in prev:
            draws[spec.outcome] = (rng.random(len(rows)) < y_mu).astype(float) if models.family == "logit" \
                else y_mu
        for src in prev:
            prev[src][sc] = draws[src]
    return total / max(count, 1)


def g_formula(df: pd.DataFrame, spec: GSpec, policy: Callable, models: GModels | None = None,
              seed: int = 0) -> float:
    models = models or fit_gmodels(df, spec)
    return g_simulate(df, models, policy, seed)


def g_contrast(df: pd.DataFrame, spec: GSpec, policy_a: Callable, policy_b: Callable, n_boot: int = 40,
               seed: int = 0, scale: float = 1.0) -> Est:
    """C5: g-formula contrast between two policies, with a cluster bootstrap (refit and resimulate)."""
    df = df.reset_index(drop=True)

    def one(d, s):
        m = fit_gmodels(d, spec)
        sq = _sequences(d, spec)
        return (g_simulate(d, m, policy_a, s, sq) - g_simulate(d, m, policy_b, s, sq)) * scale

    point = one(df, seed)
    rng = np.random.default_rng(seed + 1)
    codes, uniq = pd.factorize(df[spec.cluster])
    rows_of = pd.Series(np.arange(len(df))).groupby(codes).apply(np.asarray).to_list()
    seq_codes = pd.factorize(df[spec.seq_id])[0]
    boots = []
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([rows_of[g] for g in pick])
        copy = np.repeat(np.arange(len(pick)), [len(rows_of[g]) for g in pick])
        d = df.iloc[rows].copy()
        d[spec.seq_id] = seq_codes[rows].astype(np.int64) * (len(pick) + 1) + copy
        boots.append(one(d.reset_index(drop=True), seed + 2 + b))
    boots = np.asarray(boots)
    se = float(boots.std(ddof=1)) if n_boot > 1 else float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5]) if n_boot > 1 else (np.nan, np.nan)
    return Est(float(point), se, (float(lo), float(hi)), f"C5 g-formula, {n_boot} cluster bootstrap draws")


# ---------------------------------------------------------------- panel of 10-minute windows

PANEL_COVARIATES = ["hour", "hour2", "gm", "soy", "axial", "rain_fc", "dwin", "rh_day", "rain_prev", "tdiff",
                    "yield_n", "rpm_dev", "cap_n", "first"]
PANEL_INTERACTIONS = ["gm", "soy", "axial", "rain_fc", "hour", "dwin", "yield_n", "first"]


def window_panel(win: pd.DataFrame) -> pd.DataFrame:
    """Observed windows as sequences (one per machine-day) with lags of the decision and the cab readings.

    Rotor pressure is scaled by its crop mean so one model serves both crops."""
    w = win.sort_values(["machine_id", "ts"]).reset_index(drop=True)
    g = w.groupby(["machine_id", "date"], sort=False)
    out = pd.DataFrame({
        "machine_id": w.machine_id.to_numpy(),
        "operator_id": w.operator_id.to_numpy(),
        "seq": g.ngroup().to_numpy(),
        "pos": g.cumcount().to_numpy(),
        "u": w.throughput_target.to_numpy(float),
        "plug": w.plug.to_numpy(float),
        "p_n": (w.rotor_pressure / w.groupby("crop", observed=True).rotor_pressure.transform("mean")).to_numpy(float),
        "slip": w.belt_slip.to_numpy(float),
        "after": w.after_downtime.to_numpy(float),
        "hour": w.hour.to_numpy(float),
        "gm": w.grain_moisture.to_numpy(float),
        "soy": (w.crop == "soy").to_numpy(float),
        "axial": (w.architecture == "axial").to_numpy(float),
        "rain_fc": w.rain_forecast.to_numpy(float),
        "dwin": w.days_into_window.to_numpy(float),
        "rh_day": w.rh_day.to_numpy(float),
        "rain_prev": w.rain_prev.to_numpy(float),
        "tdiff": (w.tmax - w.tmin).to_numpy(float),
        "yield_n": (w.yield_sc_ha / w.groupby("crop", observed=True).yield_sc_ha.transform("mean")).to_numpy(float),
        "rpm_dev": (w.rotor_rpm - w.groupby("crop", observed=True).rotor_rpm.transform("median")).to_numpy(float) / 100.0,
        "cap_n": (w.capacity / 10.0).to_numpy(float),
        "crop": w.crop.astype(str).to_numpy(),
        "muni": w.muni.astype(str).to_numpy(),
        "architecture": w.architecture.astype(str).to_numpy(),
        "power_class": w.power_class.astype(str).to_numpy(),
        "rotor_pressure": w.rotor_pressure.to_numpy(float),
        "belt_slip": w.belt_slip.to_numpy(float),
        "grain_moisture": w.grain_moisture.to_numpy(float),
        "rotor_rpm": w.rotor_rpm.to_numpy(float),
        "concave_mm": w.concave_mm.to_numpy(float),
        "fan_rpm": w.fan_rpm.to_numpy(float),
        "date": w.date.to_numpy(),
    })
    out["hour2"] = (out.hour - 12.0) ** 2 / 10.0
    out["first"] = (out.pos == 0).astype(float)
    lag = out.groupby("seq", sort=False)
    out["p_lag"] = lag.p_n.shift(1).fillna(0.0).to_numpy()
    out["slip_lag"] = lag.slip.shift(1).fillna(0.0).to_numpy()
    out["u_lag"] = lag.u.shift(1).fillna(0.0).to_numpy()
    return out


def plug_spec() -> GSpec:
    return GSpec(seq_id="seq", order="pos", treatment="u", state="p_n", outcome="plug", outcome_family="logit",
                 covariates=PANEL_COVARIATES, interactions=PANEL_INTERACTIONS, squares=["u", "p_lag", "gm"],
                 lag_cols={"p_lag": "p_n", "u_lag": "u", "after": "plug"}, cluster="machine_id")


C1_CONTROLS = ["rotor_pressure", "belt_slip", "grain_moisture", "rotor_rpm", "concave_mm", "fan_rpm", "hour",
               "crop", "muni", "architecture", "power_class", "rain_fc", "after"]
C2_ADJUST = ["rain_fc", "hour", "hour2", "crop", "muni", "architecture", "power_class", "rh_day", "tdiff",
             "rain_prev", "dwin", "gm", "p_lag", "slip_lag", "first", "after"]
