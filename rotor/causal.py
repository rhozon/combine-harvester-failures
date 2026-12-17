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


# ---------------------------------------------------------------- C3 fixed effects

def _demean_two(X: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact residuals of X on the dummies of two crossed factors. Within a (one pass), the effects of b solve
    the small system (diag(n_b) - N' diag(1/n_a) N) theta = sum over b of the within-a columns, with N the
    a-by-b count matrix; pinv takes care of the one effect per connected set that is not identified."""
    na, nb = a.max() + 1, b.max() + 1
    n_a = np.bincount(a, minlength=na).astype(float)
    n_b = np.bincount(b, minlength=nb).astype(float)
    N = np.zeros((na, nb))
    np.add.at(N, (a, b), 1.0)
    K = np.diag(n_b) - N.T @ (N / n_a[:, None])
    W = np.column_stack([X[:, j] - (np.bincount(a, X[:, j], na) / n_a)[a] for j in range(X.shape[1])])
    R = np.column_stack([np.bincount(b, W[:, j], nb) for j in range(X.shape[1])])
    theta = np.linalg.lstsq(K, R, rcond=None)[0]
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        t = theta[b, j]
        out[:, j] = W[:, j] - (t - (np.bincount(a, t, na) / n_a)[a])
    return out


def _demean(df: pd.DataFrame, cols: list[str], by: tuple[str, ...], iters: int = 50, tol: float = 1e-10):
    """Columns with every factor's means removed: exact for one or two factors, alternating projections for
    more."""
    X = df[cols].to_numpy(float).copy()
    codes = [pd.factorize(df[b])[0] for b in by]
    if len(codes) == 2:
        return _demean_two(X, codes[0], codes[1])
    for _ in range(iters):
        before = X.copy()
        for c in codes:
            n = np.bincount(c)
            for j in range(X.shape[1]):
                X[:, j] -= (np.bincount(c, X[:, j]) / n)[c]
        if len(codes) == 1 or np.max(np.abs(X - before)) < tol:
            break
    return X


def fixed_effects(df: pd.DataFrame, outcome: str, treatment: str, by: tuple[str, ...] = ("machine_id", "operator_id"),
                  controls: list[str] | None = None, levels: tuple[float, float] = (0.9, 0.7), scale: float = 600.0,
                  cluster: str = "machine_id") -> Est:
    """C3: within-machine and within-operator regression; removes what is fixed, not the feedback."""
    controls = controls or []
    d = df.dropna(subset=[outcome, treatment] + controls)
    Z = _demean(d, [outcome, treatment] + controls, tuple(by))
    beta, cov = ols_cluster(Z[:, 0], Z[:, 1:], d[cluster].to_numpy())
    delta = (levels[0] - levels[1]) * scale
    v, se = beta[0] * delta, np.sqrt(cov[0, 0]) * abs(delta)
    return Est(float(v), float(se), (float(v - Z95 * se), float(v + Z95 * se)), f"C3 fixed effects by {', '.join(by)}")


# ---------------------------------------------------------------- C4 marginal structural model

MIN_EFFECTIVE_CLUSTERS = 10


def _wls_cluster(y, X, w, groups):
    Xw = X * w[:, None]
    A_inv = np.linalg.pinv(X.T @ Xw)
    beta = A_inv @ (Xw.T @ y)
    u = (y - X @ beta) * w
    codes, uniq = pd.factorize(groups)
    S = np.zeros((len(uniq), X.shape[1]))
    np.add.at(S, codes, X * u[:, None])
    G = len(uniq)
    return beta, G / max(G - 1, 1) * A_inv @ (S.T @ S) @ A_inv


def _log_normal_density_ratio(a, H, base):
    """Log of the stabilized weight for a continuous decision: f(a | baseline) / f(a | history), both normal
    linear. Kept on the log scale: a decision far from what the history predicts overflows the ratio itself."""
    def log_dens(X):
        X = np.column_stack([np.ones(len(a))] + ([X] if X.size else []))
        b = np.linalg.lstsq(X, a, rcond=None)[0]
        r = a - X @ b
        s = r.std()
        return -0.5 * (r / s) ** 2 - np.log(s)
    return log_dens(base) - log_dens(H)


def _logit_prob(y, X):
    from sklearn.linear_model import LogisticRegression
    if X.shape[1] == 0:
        return np.full(len(y), y.mean())
    m = LogisticRegression(C=1e6, max_iter=500).fit(X, y)
    return m.predict_proba(X)[:, 1]


def msm_ipw(df: pd.DataFrame, outcome: str, treatment: str, history: list[str], censor_history: list[str] = (),
            truncate: tuple[float, float] = (0.01, 0.99), baseline: list[str] = (), seq: str | None = None,
            order: str | None = None, levels: tuple[float, float] = (0.9, 0.7), scale: float = 600.0,
            cluster: str = "machine_id", observed: str = "observed") -> Est:
    """C4: marginal structural model fitted by inverse probability weights (Robins et al. 2000).

    Stabilized weights f(A_t | baseline, A_t-1) / f(A_t | history, A_t-1). Along sequences (`seq`, ordered by
    `order`: the windows of a machine-day) the last decision enters both models and the weights multiply over
    the sequence; the MSM regresses the outcome on the current and the last decision, so a sustained contrast
    adds the carry-over of the last decision on every window but the first. Censoring weights
    P(observed) / P(observed | history) enter when the frame has an `observed` column. Weights are truncated
    at the given percentiles; the note reports the effective sample size."""
    import warnings
    need = [outcome, treatment] + list(history) + list(baseline) + list(censor_history)
    d = df.dropna(subset=[c for c in need if c in df]).reset_index(drop=True)
    if seq is not None:
        d = d.sort_values([seq, order]).reset_index(drop=True)
    if observed in d and len(censor_history):
        obs = d[observed].to_numpy(int)
        p = _logit_prob(obs, d[list(censor_history)].to_numpy(float))
        wc = obs.mean() / np.clip(p, 1e-3, 1)
        keep = obs == 1
        d, wc = d[keep].reset_index(drop=True), wc[keep]
    else:
        wc = np.ones(len(d))
    a = d[treatment].to_numpy(float)
    H = d[list(history)].to_numpy(float)
    B = d[list(baseline)].to_numpy(float) if len(baseline) else np.empty((len(d), 0))
    if seq is not None:
        g = d[seq].to_numpy()
        first = np.r_[True, g[1:] != g[:-1]]
        a_lag = np.where(first, 0.0, np.r_[0.0, a[:-1]])
        lagged = np.column_stack([a_lag, first.astype(float)])
        H, B = np.column_stack([H, lagged]), np.column_stack([B, lagged])
    if set(np.unique(a)) <= {0.0, 1.0}:
        pa, pb = _logit_prob(a, H), _logit_prob(a, B)
        lr = np.where(a == 1, np.log(pb) - np.log(pa), np.log1p(-pb) - np.log1p(-pa))
    else:
        lr = _log_normal_density_ratio(a, H, B)
    cols = [a]
    if seq is not None:
        lr = pd.Series(lr).groupby(g).cumsum().to_numpy()
        cols += [a_lag, first.astype(float)]
    lw = lr + np.log(wc)
    # cut at the percentiles on the log scale (exp is monotone, so the cut is the same), then rescale by the
    # largest kept weight: the weighted fit and the ESS ignore a common scale, and a float holds the rest
    lw_cut = np.clip(lw, *np.quantile(lw, truncate))
    w = np.exp(lw_cut - lw_cut.max())
    spread = float(np.exp(min(lw.max() - np.median(lw), 700.0)))
    ess = w.sum() ** 2 / np.sum(w ** 2)
    if spread > 100 or ess < 0.1 * len(w):
        warnings.warn(f"extreme weights (max/median {spread:.3g}, ESS {ess:.0f} of "
                      f"{len(w)}): truncated at the {truncate[0]:.0%} and {truncate[1]:.0%} percentiles",
                      UserWarning, stacklevel=2)
    X = np.column_stack([np.ones(len(a))] + cols)
    groups = d[cluster].to_numpy()
    beta, cov = _wls_cluster(d[outcome].to_numpy(float), X, w, groups)
    delta = (levels[0] - levels[1]) * scale
    gv = np.zeros(X.shape[1])
    gv[1] = delta
    if seq is not None:
        gv[2] = delta * float(1.0 - first.mean())
    v, se = float(gv @ beta), float(np.sqrt(gv @ cov @ gv))
    wg = pd.Series(w).groupby(groups).sum().to_numpy()
    eff = wg.sum() ** 2 / np.sum(wg ** 2)
    note = (f"C4 MSM-IPW, ESS={ess:.0f} of {len(w)}, {eff:.1f} effective machines, "
            f"weights truncated at {truncate[0]:.0%}/{truncate[1]:.0%}")
    if eff < MIN_EFFECTIVE_CLUSTERS:       # a sandwich over one or two clusters is near zero, not small
        return Est(v, float("nan"), (float("nan"), float("nan")), note + ": no interval")
    return Est(v, se, (v - Z95 * se, v + Z95 * se), note)


# ---------------------------------------------------------------- C6 double ML, C7 causal forest

def _lgbm(kind="reg", seed=0):
    import lightgbm as lgb
    kw = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, random_state=seed,
              n_jobs=4, verbose=-1)
    return lgb.LGBMRegressor(**kw) if kind == "reg" else lgb.LGBMClassifier(**kw)


def _numeric(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return _design_matrix(df, cols)[0][:, 1:] if cols else np.empty((len(df), 0))


def dml(df: pd.DataFrame, outcome: str, treatment: str, controls: list[str], levels: tuple[float, float] = (0.9, 0.7),
        scale: float = 600.0, cluster: str = "machine_id", folds: int = 5, seed: int = 0) -> Est:
    """C6: partially linear double/debiased ML (Chernozhukov et al. 2018) with LightGBM nuisances, cross-fitted
    over folds of machines (econml LinearDML)."""
    from econml.dml import LinearDML
    from sklearn.model_selection import GroupKFold
    d = df.dropna(subset=[outcome, treatment] + controls).reset_index(drop=True)
    W = _numeric(d, controls)
    groups = d[cluster].to_numpy()
    est = LinearDML(model_y=_lgbm(seed=seed), model_t=_lgbm(seed=seed), cv=GroupKFold(n_splits=folds),
                    random_state=seed)
    est.fit(d[outcome].to_numpy(float), d[treatment].to_numpy(float), X=None, W=W, groups=groups)
    delta = (levels[0] - levels[1]) * scale
    inf = est.intercept__inference()
    v, se = float(inf.point_estimate) * delta, float(inf.stderr) * abs(delta)
    return Est(v, se, (v - Z95 * se, v + Z95 * se), f"C6 DML, LightGBM nuisances, {folds} folds by machine")


@dataclass
class CateFit:
    model: object
    effect_mods: list
    frame: pd.DataFrame          # effect modifiers of the rows used, with the fitted effect per unit decision


def causal_forest(df: pd.DataFrame, outcome: str, treatment: str, controls: list[str], effect_mods: list[str],
                  cluster: str = "machine_id", folds: int = 5, seed: int = 0, n_estimators: int = 200) -> CateFit:
    """C7: causal forest (Wager and Athey 2018; econml CausalForestDML) for the effect by crop, moisture and
    architecture, cross-fitted over folds of machines."""
    from econml.dml import CausalForestDML
    from sklearn.model_selection import GroupKFold
    d = df.dropna(subset=[outcome, treatment] + controls + effect_mods).reset_index(drop=True)
    X = _numeric(d, effect_mods)
    W = _numeric(d, controls)
    est = CausalForestDML(model_y=_lgbm(seed=seed), model_t=_lgbm(seed=seed), cv=GroupKFold(n_splits=folds),
                          n_estimators=n_estimators, min_samples_leaf=50, random_state=seed)
    est.fit(d[outcome].to_numpy(float), d[treatment].to_numpy(float), X=X, W=W if W.size else None,
            groups=d[cluster].to_numpy())
    frame = d[effect_mods].copy()
    frame["cate"] = est.const_marginal_effect(X).ravel()
    return CateFit(est, list(effect_mods), frame)


def pehe(fit: CateFit, truth: pd.DataFrame, scale: float = 1.0) -> float:
    """Precision in estimating heterogeneous effects (Hill 2011) over the truth's cells: root of the
    cell-size weighted mean squared gap between the forest's mean effect in the cell and the true one."""
    keys = [c for c in fit.effect_mods if c in truth]
    est = fit.frame.groupby(keys, observed=True).cate.agg(["mean", "size"]).reset_index()
    m = est.merge(truth[keys + ["value"]], on=keys, how="inner")
    if m.empty:
        return float("nan")
    return float(np.sqrt(np.average((m["mean"] * scale - m["value"]) ** 2, weights=m["size"])))


# ---------------------------------------------------------------- C8 target trial, C9 instruments

def target_trial(df: pd.DataFrame, outcome: str, arms: tuple[str, str] = ("full", "partial"), grace_days: int = 30,
                 history: list[str] = (), treatment: str = "review_full", day: str = "review_day",
                 cluster: str = "machine_id", n_boot: int = 100, seed: int = 0, weight: str | None = None) -> Est:
    """C8: target trial emulation (Hernan and Robins 2016) of a full against a partial off-season review.
    Every machine is cloned into both arms; a clone is censored when its record leaves the arm's strategy (a
    full review must be done within `grace_days`), and the uncensored clones are weighted by the inverse
    probability of staying in the arm given `history`; `weight` (operating hours, say) turns the arm means
    into ratios of totals. Cluster bootstrap over machines."""
    d = df.reset_index(drop=True)
    wt = d[weight].to_numpy(float) if weight else np.ones(len(d))
    full = d[treatment].to_numpy(int) == 1
    within = d[day].fillna(0).to_numpy(float) <= grace_days if day in d else np.ones(len(d), bool)
    follow = {arms[0]: full & within, arms[1]: ~full}
    H = d[list(history)].to_numpy(float) if len(history) else np.empty((len(d), 0))
    y = d[outcome].to_numpy(float)
    codes, uniq = pd.factorize(d[cluster])

    def contrast(rows):
        means = []
        for arm in arms:
            f = follow[arm][rows].astype(int)
            p = np.clip(_logit_prob(f, H[rows]), 1e-3, 1)
            w = f / p * wt[rows]
            means.append(np.sum(w * y[rows]) / np.sum(w))
        return means[0] - means[1]

    point = contrast(np.arange(len(d)))
    rng = np.random.default_rng(seed)
    rows_of = pd.Series(np.arange(len(d))).groupby(codes).apply(np.asarray).to_list()
    boots = [contrast(np.concatenate([rows_of[g] for g in rng.integers(0, len(uniq), len(uniq))]))
             for _ in range(n_boot)]
    se = float(np.std(boots, ddof=1))
    return Est(float(point), se, (float(point - Z95 * se), float(point + Z95 * se)),
               f"C8 target trial, clone-censor-weight, grace {grace_days} days, {n_boot} bootstrap draws")


def iv(df: pd.DataFrame, outcome: str, treatment: str, instrument: str, kind: str = "2sls",
       controls: list[str] = (), levels: tuple[float, float] = (0.9, 0.7), scale: float = 1.0,
       cluster: str = "machine_id", n_boot: int = 50, seed: int = 0) -> Est:
    """C9: instrumental variables. "2sls": two-stage least squares on a linear risk, cluster-robust SE.
    "2sri": two-stage residual inclusion in a logit (control function); the effect is the change in the
    average structural probability between the two levels, with a cluster bootstrap."""
    d = df.dropna(subset=[outcome, treatment, instrument] + list(controls)).reset_index(drop=True)
    C = _numeric(d, list(controls))
    y, a, z = d[outcome].to_numpy(float), d[treatment].to_numpy(float), d[instrument].to_numpy(float)
    delta = (levels[0] - levels[1]) * scale
    if kind == "2sls":
        from linearmodels.iv import IV2SLS
        exog = np.column_stack([np.ones(len(d)), C]) if C.size else np.ones((len(d), 1))
        res = IV2SLS(y, exog, a[:, None], z[:, None]).fit(cov_type="clustered", clusters=d[cluster].to_numpy())
        b, s = float(res.params.iloc[-1]), float(res.std_errors.iloc[-1])
        v, se = b * delta, s * abs(delta)
        return Est(v, se, (v - Z95 * se, v + Z95 * se), f"C9 2SLS, instrument {instrument}")
    if kind != "2sri":
        raise ValueError("kind must be 2sls or 2sri")
    from sklearn.linear_model import LogisticRegression

    def one(rows):
        X1 = np.column_stack([np.ones(len(rows)), z[rows]] + ([C[rows]] if C.size else []))
        v_hat = a[rows] - X1 @ np.linalg.lstsq(X1, a[rows], rcond=None)[0]
        Xo = np.column_stack([a[rows], v_hat] + ([C[rows]] if C.size else []))
        m = LogisticRegression(C=1e6, max_iter=1000).fit(Xo, y[rows])
        p = []
        for lev in levels:
            X2 = Xo.copy()
            X2[:, 0] = lev
            p.append(m.predict_proba(X2)[:, 1].mean())
        return (p[0] - p[1]) * scale

    point = one(np.arange(len(d)))
    codes, uniq = pd.factorize(d[cluster])
    rows_of = pd.Series(np.arange(len(d))).groupby(codes).apply(np.asarray).to_list()
    rng = np.random.default_rng(seed)
    boots = [one(np.concatenate([rows_of[g] for g in rng.integers(0, len(uniq), len(uniq))])) for _ in range(n_boot)]
    se = float(np.std(boots, ddof=1))
    return Est(float(point), se, (float(point - Z95 * se), float(point + Z95 * se)),
               f"C9 2SRI (logit control function), instrument {instrument}, {n_boot} bootstrap draws")


# ---------------------------------------------------------------- sensitivity

def e_value(est: Est, scale: str = "RR") -> float:
    """E-value of the point estimate (VanderWeele and Ding 2017): the minimum strength, on the risk-ratio scale,
    that a hidden confounder would need with both decision and outcome to explain the estimate away. "OR" and
    "HR" use the square-root conversion for common outcomes; "SMD" uses RR = exp(0.91 d)."""
    v = float(getattr(est, "value", est))
    if scale == "RR":
        rr = v
    elif scale in ("OR", "HR"):
        rr = np.sqrt(v)
    elif scale == "SMD":
        rr = np.exp(0.91 * v)
    else:
        raise ValueError(f"unknown scale {scale!r}")
    if rr <= 0:
        return float("nan")
    rr = max(rr, 1.0 / rr)
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def robustness_value(t_stat: float, dof: int, q: float = 1.0) -> float:
    """Robustness value (Cinelli and Hazlett 2020): the share of residual variance a hidden confounder must
    explain, of both decision and outcome, to reduce the estimate by 100q percent."""
    f = q * abs(t_stat) / np.sqrt(dof)
    return float(0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2))
