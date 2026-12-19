"""Prediction of stops: discrete-time hazard with interactions read on the probability scale, recurrent and
competing-risk Cox models, LightGBM with SHAP interaction pairs, and alert rules short enough for the cab.

Every feature a model sees at a window comes from earlier windows of the same machine (`make_features`), so
a score is available when the window starts.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit

from .types import Est

SENSORS = ("rotor_pressure", "belt_slip", "grain_moisture", "throughput_ratio", "coolant_c", "engine_load",
           "loss_rotor", "tailings", "screen_clog", "oil_kpa", "fan_rpm", "sieve_mm", "concave_mm", "engine_rpm",
           "hydro_oil_c", "dpf_soot", "throughput_target", "ground_speed")
TREND = ("rotor_pressure", "belt_slip", "engine_load", "coolant_c")
STATIC = ("hour", "days_into_window", "rain_prev", "rain_forecast", "capacity")
WINDOW_H = 1.0 / 6.0
MAX_COEF = 8.0          # a standardized coefficient beyond this is taken as separation


class SeparationWarning(UserWarning):
    """The unpenalized fit diverged (an outcome with almost no events in some cell); a ridge fit was used."""


# ---------------------------------------------------------------- features

def make_features(windows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Features known when each window starts: the machine's previous windows (last value, 10-minute change,
    30-minute mean), the stops before the window, and context fixed in advance. Rows follow `windows`."""
    w = windows
    order = np.lexsort((w.ts.to_numpy(), w.machine_id.to_numpy()))
    s = w.iloc[order]
    mid = s.machine_id.to_numpy()
    same1 = np.r_[False, mid[1:] == mid[:-1]]
    out = pd.DataFrame(index=s.index)

    def lag(x: np.ndarray, k: int) -> np.ndarray:
        y = np.full(len(x), np.nan)
        if k < len(x):
            y[k:] = x[:-k]
            ok = np.r_[np.zeros(k, bool), mid[k:] == mid[:-k]]
            y[~ok] = np.nan
        return y

    for c in SENSORS:
        x = s[c].to_numpy(float)
        l1, l2, l3 = lag(x, 1), lag(x, 2), lag(x, 3)
        out[f"{c}_l1"] = l1
        if c in TREND:
            out[f"{c}_d10"] = l1 - l2
            stack = np.vstack([l1, l2, l3])
            cnt = np.isfinite(stack).sum(axis=0)
            out[f"{c}_m30"] = np.where(cnt > 0, np.nansum(stack, axis=0) / np.maximum(cnt, 1), np.nan)
    ts = s.ts.to_numpy()
    prev_ts = np.where(same1, np.r_[ts[:1], ts[:-1]], np.datetime64("NaT"))
    out["gap_h"] = (ts - prev_ts) / np.timedelta64(1, "h")
    out["plug_l1"] = lag(s.plug.to_numpy(float), 1)
    # stops before the window, from the service log: count in the last hour, hours since the last one
    ev = events[events.ts.notna()].sort_values(["machine_id", "ts"])
    out["plugs_60m"] = 0.0
    out["h_since_plug"] = np.nan
    out["h_since_failure"] = np.nan
    out["failures_before"] = 0.0
    for m, rows in s.groupby("machine_id", sort=False).indices.items():
        t = ts[rows]
        e = ev[ev.machine_id == m]
        p = e.ts[e.kind == "plug"].to_numpy("datetime64[ns]")
        f = e.ts[e.kind != "plug"].to_numpy("datetime64[ns]")
        n_now = np.searchsorted(p, t, side="left")                     # plugs strictly before the window
        n_hour = np.searchsorted(p, t - np.timedelta64(60, "m"), side="left")
        out.iloc[rows, out.columns.get_loc("plugs_60m")] = (n_now - n_hour).astype(float)
        last = np.where(n_now > 0, p[np.maximum(n_now - 1, 0)] if len(p) else t, np.datetime64("NaT"))
        out.iloc[rows, out.columns.get_loc("h_since_plug")] = (t - last) / np.timedelta64(1, "h")
        k = np.searchsorted(f, t, side="left")
        lastf = np.where(k > 0, f[np.maximum(k - 1, 0)] if len(f) else t, np.datetime64("NaT"))
        out.iloc[rows, out.columns.get_loc("h_since_failure")] = (t - lastf) / np.timedelta64(1, "h")
        out.iloc[rows, out.columns.get_loc("failures_before")] = k.astype(float)
    # the machine's plug rate so far this season, per operating hour, shrunk toward one plug in ten hours
    season = s.season.astype(str).to_numpy()
    key = pd.Series(list(zip(mid, season)), index=s.index)
    prior_plugs = s.plug.astype(float).groupby(key.to_numpy()).cumsum().to_numpy() - s.plug.to_numpy(float)
    prior_h = (s.groupby(key.to_numpy()).cumcount().to_numpy()) * WINDOW_H
    out["plug_rate_season"] = (prior_plugs + 1.0) / (prior_h + 10.0)
    out["soy"] = (s.crop.astype(str) == "soy").to_numpy(float)
    out["axial"] = (s.architecture.astype(str) == "axial").to_numpy(float)
    for c in STATIC:
        out[c] = s[c].to_numpy(float)
    return out.loc[w.index].reset_index(drop=True)


# ---------------------------------------------------------------- discrete-time hazard

def _link(link: str):
    if link == "logit":
        def F(e):
            return expit(e)

        def f(e):
            p = expit(e)
            return p * (1.0 - p)

        def f1(e):
            p = expit(e)
            return p * (1.0 - p) * (1.0 - 2.0 * p)
    elif link == "cloglog":
        def F(e):
            return -np.expm1(-np.exp(np.minimum(e, 30.0)))

        def f(e):
            e = np.minimum(e, 30.0)
            return np.exp(e - np.exp(e))

        def f1(e):
            e = np.minimum(e, 30.0)
            return np.exp(e - np.exp(e)) * (1.0 - np.exp(e))
    else:
        raise ValueError(f"unknown link {link!r}")
    return F, f, f1


@dataclass
class HazardFit:
    names: list
    params: pd.Series
    cov: pd.DataFrame
    link: str
    features: list
    pairs: list
    penalized: bool
    converged: bool
    frailty: pd.Series | None = None
    sigma2: float = 0.0
    n_events: int = 0
    fill: dict = field(default_factory=dict)

    def design(self, df: pd.DataFrame) -> np.ndarray:
        cols = [np.ones(len(df))]
        for c in self.features:
            cols.append(df[c].to_numpy(float))
        for a, b in self.pairs:
            cols.append(df[a].to_numpy(float) * df[b].to_numpy(float))
        X = np.column_stack(cols)
        if self.fill:
            for j, c in enumerate(self.features, start=1):
                bad = ~np.isfinite(X[:, j])
                if bad.any():
                    X[bad, j] = self.fill[c]
            for j, (a, b) in enumerate(self.pairs, start=1 + len(self.features)):
                bad = ~np.isfinite(X[:, j])
                if bad.any():
                    X[bad, j] = self.fill[a] * self.fill[b]
        return X

    def offset(self, df: pd.DataFrame) -> np.ndarray:
        if self.frailty is None or "machine_id" not in df:
            return np.zeros(len(df))
        return df.machine_id.map(self.frailty).fillna(0.0).to_numpy(float)

    def linpred(self, df: pd.DataFrame, beta: np.ndarray | None = None) -> np.ndarray:
        beta = self.params.to_numpy() if beta is None else beta
        return self.design(df) @ beta + self.offset(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return _link(self.link)[0](self.linpred(df))


S2_NEGLIGIBLE = 1e-3                 # frailty variance below this (sd 0.03 on the log-hazard scale) is none


def _halve(objective, beta, b, new, b_new, s2, max_halvings=30):
    """Shorten the step from (beta, b) toward (new, b_new) until the objective does not increase."""
    f0 = objective(beta, b, s2)
    t = 1.0
    for _ in range(max_halvings):
        cb, cg = beta + t * (new - beta), b + t * (b_new - b)
        f1 = objective(cb, cg, s2)
        if np.isfinite(f1) and f1 <= f0 + 1e-10 * abs(f0):
            return cb, cg
        t *= 0.5
    return beta, b


def _irls(X, y, link, pen, groups=None, n_groups=0, sigma2=None, iters=100, tol=1e-7):
    """Penalized IRLS for a binary GLM, with an optional normal random intercept per group (PQL). Returns the
    fixed effects, their covariance, the group effects, the variance of the group effects and convergence.

    Each step is halved until the penalized log-likelihood does not get worse: with the cloglog link the
    working weights vanish double-exponentially once a linear predictor overshoots, and a full step diverges."""
    F, f, _ = _link(link)
    n, p = X.shape

    def objective(bt, bg, s2_):
        eta_ = X @ bt + (bg[groups] if n_groups else 0.0)
        m = np.clip(F(eta_), 1e-10, 1 - 1e-10)
        val = -np.sum(y * np.log(m) + (1 - y) * np.log1p(-m)) + 0.5 * bt @ (pen * bt)
        return val + (0.5 * np.sum(bg ** 2) / s2_ if n_groups else 0.0)

    beta = np.zeros(p)
    ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    beta[0] = np.log(ybar / (1 - ybar)) if link == "logit" else np.log(-np.log1p(-ybar))
    b = np.zeros(n_groups)
    s2 = sigma2 if sigma2 is not None else 0.25
    P = np.diag(pen)
    converged = False
    cov = np.full((p, p), np.nan)
    for it in range(iters):
        eta = X @ beta + (b[groups] if n_groups else 0.0)
        mu = np.clip(F(eta), 1e-10, 1 - 1e-10)
        d = np.maximum(f(eta), 1e-12)
        w = d * d / (mu * (1 - mu))
        z = eta + (y - mu) / d                                 # working response (with the group effect)
        if n_groups:
            zx = z
            WX = X * w[:, None]
            XtWX = X.T @ WX
            ZtWX = np.vstack([np.bincount(groups, WX[:, j], n_groups) for j in range(p)]).T
            D = np.bincount(groups, w, n_groups) + 1.0 / s2
            XtWz = WX.T @ zx
            ZtWz = np.bincount(groups, w * zx, n_groups)
            A = XtWX + P - (ZtWX / D[:, None]).T @ ZtWX
            r = XtWz - (ZtWX / D[:, None]).T @ ZtWz
            try:
                new = np.linalg.solve(A, r)
                cov = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                break
            b_new = (ZtWz - ZtWX @ new) / D
            new, b_new = _halve(objective, beta, b, new, b_new, s2)
            s2_old = s2
            if it >= 2:
                # MacKay's fixed point: same solution as (sum b^2 + sum 1/D) / G, but it reaches a variance near
                # zero geometrically instead of crawling
                gamma = np.sum(1.0 - 1.0 / (D * s2))
                s2 = max(np.sum(b_new ** 2) / max(gamma, 1e-12), 1e-6)
            # the variance update crawls toward zero when machines barely differ: stop once it is negligible
            s2_settled = it >= 2 and (abs(s2 - s2_old) < 1e-3 * s2_old or s2 < S2_NEGLIGIBLE)
            step = np.max(np.abs(new - beta) / (1.0 + np.abs(beta))) + (0.0 if s2_settled else np.inf)
            beta, b = new, b_new
        else:
            WX = X * w[:, None]
            A = X.T @ WX + P
            try:
                new = np.linalg.solve(A, WX.T @ z)
                cov = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                break
            new, _ = _halve(objective, beta, b, new, b, s2)
            step = np.max(np.abs(new - beta) / (1.0 + np.abs(beta)))
            beta = new
        if not np.isfinite(beta).all():
            break
        if step < tol:
            converged = True
            break
    return beta, cov, b, (s2 if n_groups else 0.0), converged


def discrete_hazard(df: pd.DataFrame, outcome: str, features: list[str], pairs: list[tuple[str, str]],
                    link: str = "logit", frailty: bool = False, ridge: float = 1.0) -> HazardFit:
    """Binary GLM for an event in the window (logit or complementary log-log), with product terms for the
    pairs named in advance and, if `frailty`, a normal random intercept per machine. If the plain fit diverges
    (separation: a cell with no events), it is refitted with a ridge penalty on the standardized
    coefficients and a SeparationWarning is issued; estimates stay finite."""
    features, pairs = list(features), [tuple(p) for p in pairs]
    names = ["const"] + features + [f"{a}:{b}" for a, b in pairs]
    fill = {c: float(np.nanmedian(df[c].to_numpy(float))) if np.isfinite(df[c].to_numpy(float)).any() else 0.0
            for c in features}
    shell = HazardFit(names, pd.Series(np.zeros(len(names)), index=names), pd.DataFrame(), link, features, pairs,
                      False, False, fill=fill)
    X = shell.design(df)
    y = df[outcome].to_numpy(float)
    sd = X.std(axis=0)
    sd[0] = 1.0
    sd[sd == 0] = 1.0
    groups, n_groups = None, 0
    ids = None
    if frailty:
        ids, groups = np.unique(df.machine_id.to_numpy(), return_inverse=True)
        n_groups = len(ids)
    pen0 = np.zeros(len(names))
    beta, cov, b, s2, conv = _irls(X, y, link, pen0, groups, n_groups)
    std_beta = np.abs(beta[1:]) * sd[1:]
    diverged = (not conv) or (not np.isfinite(beta).all()) or (std_beta > MAX_COEF).any() \
        or not np.isfinite(cov).all() or (np.diag(cov) > 1e4).any()
    penalized = False
    if diverged:
        warnings.warn(f"separation in the {outcome} model ({int(y.sum())} events): ridge fit used",
                      SeparationWarning, stacklevel=2)
        pen = ridge * (1.0 / sd ** 2)
        pen[0] = 0.0
        beta, cov, b, s2, conv = _irls(X, y, link, pen, groups, n_groups)
        penalized = True
    params = pd.Series(beta, index=names)
    return HazardFit(names, params, pd.DataFrame(cov, index=names, columns=names), link, features, pairs,
                     penalized, conv, pd.Series(b, index=ids) if frailty else None, s2, int(y.sum()), fill)


# ---------------------------------------------------------------- interactions on the probability scale

@dataclass
class InteractionEffect:
    mean: float
    se: float
    share_opposite_sign: float


def _binary(x: pd.Series) -> bool:
    v = pd.unique(x.dropna())
    return len(v) <= 2 and set(np.asarray(v, float)) <= {0.0, 1.0}


def _ddesign(fit: HazardFit, df: pd.DataFrame, v: str) -> np.ndarray:
    """Derivative of the design matrix with respect to feature v (columns of v and of its products). Missing
    values take the fit's fill, as in HazardFit.design."""
    def col(c):
        x = df[c].to_numpy(float).copy()
        bad = ~np.isfinite(x)
        if bad.any() and c in fit.fill:
            x[bad] = fit.fill[c]
        return x

    D = np.zeros((len(df), len(fit.names)))
    for j, c in enumerate(fit.features, start=1):
        if c == v:
            D[:, j] = 1.0
    for j, (a, b) in enumerate(fit.pairs, start=1 + len(fit.features)):
        if a == v:
            D[:, j] += col(b)
        if b == v:
            D[:, j] += col(a)
    return D


def _cross_index(fit: HazardFit, a: str, b: str) -> np.ndarray:
    e = np.zeros(len(fit.names))
    for name in (f"{a}:{b}", f"{b}:{a}"):
        if name in fit.names:
            e[fit.names.index(name)] = 1.0
    return e


def _effect_fn(fit: HazardFit, df: pd.DataFrame, pair: tuple[str, str]):
    """Ai and Norton's interaction effect per row as a function of the coefficients: the cross derivative of
    the probability (continuous features) or the matching difference (binary ones). Design matrices are built
    once, so each evaluation is a few matrix-vector products."""
    F, f, f1 = _link(fit.link)
    a, b = pair
    off = fit.offset(df)
    ba, bb = _binary(df[a]), _binary(df[b])
    if ba and bb:
        Xs = [(sgn, fit.design(df.assign(**{a: i, b: j}))) for i, j, sgn in
              ((1, 1, 1), (1, 0, -1), (0, 1, -1), (0, 0, 1))]
        return lambda beta: sum(sgn * F(X @ beta + off) for sgn, X in Xs)
    if ba or bb:
        if bb:
            a, b = b, a                                    # a is the binary one, b the continuous one
        parts = []
        for i, sgn in ((1, 1), (0, -1)):
            d = df.assign(**{a: i})
            parts.append((sgn, fit.design(d), _ddesign(fit, d, b)))
        return lambda beta: sum(sgn * f(X @ beta + off) * (D @ beta) for sgn, X, D in parts)
    X, Da, Db, e = fit.design(df), _ddesign(fit, df, a), _ddesign(fit, df, b), _cross_index(fit, a, b)
    return lambda beta: f1(X @ beta + off) * (Da @ beta) * (Db @ beta) + f(X @ beta + off) * (e @ beta)


def _cross(fit: HazardFit, beta: np.ndarray, a: str, b: str) -> float:
    return float(_cross_index(fit, a, b) @ beta)


def _delta_se(fn, beta: np.ndarray, cov: np.ndarray) -> float:
    g = np.zeros(len(beta))
    for j in range(len(beta)):
        h = 1e-5 * max(1.0, abs(beta[j]))
        up, dn = beta.copy(), beta.copy()
        up[j] += h
        dn[j] -= h
        g[j] = (fn(up) - fn(dn)) / (2 * h)
    v = float(g @ cov @ g)
    return float(np.sqrt(v)) if np.isfinite(v) and v >= 0 else float("nan")


def _sample(df: pd.DataFrame, n: int = 50_000, seed: int = 0) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed)


def ai_norton(fit: HazardFit, df: pd.DataFrame, pair: tuple[str, str]) -> InteractionEffect:
    """Mean interaction effect on the probability scale (Ai and Norton 2003), its delta-method standard error,
    and the share of rows where it has the opposite sign of the product coefficient."""
    beta = fit.params.to_numpy()
    rows = _effect_fn(fit, df, pair)(beta)
    fn = _effect_fn(fit, _sample(df, 20_000), pair)
    se = _delta_se(lambda bb: float(np.mean(fn(bb))), beta, fit.cov.to_numpy())
    coef = _cross(fit, beta, *pair)
    sign = np.sign(coef) if coef != 0 else np.sign(rows.mean())
    share = float(np.mean(np.sign(rows) == -sign)) if sign != 0 else 0.0
    return InteractionEffect(float(rows.mean()), se, share)


def _std_prob_fn(fit: HazardFit, df: pd.DataFrame, pair, levels):
    """Standardized probabilities for the four level pairs, as a function of the coefficients."""
    F = _link(fit.link)[0]
    a, b = pair
    (a0, a1), (b0, b1) = levels.get(a, (0, 1)), levels.get(b, (0, 1))
    off = fit.offset(df)
    Xs = {(i, j): fit.design(df.assign(**{a: va, b: vb}))
          for i, va in ((0, a0), (1, a1)) for j, vb in ((0, b0), (1, b1))}
    return lambda beta: {k: float(np.mean(F(X @ beta + off))) for k, X in Xs.items()}


def reri(fit: HazardFit, df: pd.DataFrame, pair: tuple[str, str], levels: dict | None = None) -> Est:
    """Relative excess risk due to interaction from standardized model probabilities: each pair of levels is
    set for every row and the predicted probabilities averaged; RERI = (p11 - p10 - p01 + p00) / p00.
    With no events p00 is zero and RERI is undefined: no estimate, noted, instead of a division by zero."""
    if fit.n_events == 0:
        nan = float("nan")
        return Est(nan, nan, (nan, nan), note="no events")
    levels = levels or {}
    beta = fit.params.to_numpy()

    def ratio(p):
        return (p[1, 1] - p[1, 0] - p[0, 1] + p[0, 0]) / p[0, 0]

    v = ratio(_std_prob_fn(fit, df, pair, levels)(beta))
    fn = _std_prob_fn(fit, _sample(df, 20_000), pair, levels)
    se = _delta_se(lambda bb: ratio(fn(bb)), beta, fit.cov.to_numpy())
    return Est(float(v), se, (float(v - 1.96 * se), float(v + 1.96 * se)),
               note="penalized" if fit.penalized else "")


# ---------------------------------------------------------------- Cox models

@dataclass
class CoxFit:
    params: pd.Series
    se: pd.Series
    model: object
    n_events: int
    note: str = ""


def intervals(windows: pd.DataFrame, feats: pd.DataFrame, events: pd.DataFrame, kinds: tuple[str, ...],
              covariates: list[str], block_windows: int = 6) -> pd.DataFrame:
    """Counting-process rows on each machine-season's operating-hour clock: blocks of `block_windows`
    windows, cut after every event of `kinds`. Covariates are the features of the block's first window (known
    when the block starts); `event` marks a block ending in an event, `n_prior` counts earlier events."""
    w = windows[["machine_id", "season", "ts"]].copy()
    w["season"] = w.season.astype(str)
    hit = pd.MultiIndex.from_frame(events[events.kind.isin(kinds)][["machine_id", "ts"]])
    w["ev"] = pd.MultiIndex.from_frame(w[["machine_id", "ts"]]).isin(hit).astype(int)
    for c in covariates:
        w[c] = feats[c].to_numpy(float)
    w = w.sort_values(["machine_id", "season", "ts"]).reset_index(drop=True)
    key = w.machine_id.astype(str) + "|" + w.season
    pos = w.groupby(key).cumcount().to_numpy()
    w["clock0"] = pos * WINDOW_H
    prev_ev = w.groupby(key).ev.shift(1).fillna(0).to_numpy()
    seg = pd.Series(prev_ev).groupby(key.to_numpy()).cumsum().to_numpy()
    inseg = pd.Series(np.ones(len(w))).groupby([key.to_numpy(), seg]).cumsum().to_numpy() - 1
    w["block"] = key + "|" + pd.Series(seg).astype(int).astype(str) + "|" + (inseg // block_windows).astype(int).astype(str)
    g = w.groupby("block", sort=False)
    out = g.agg(machine_id=("machine_id", "first"), season=("season", "first"), start=("clock0", "min"),
                stop=("clock0", "max"), event=("ev", "max"), **{c: (c, "first") for c in covariates})
    out["stop"] = out.stop + WINDOW_H
    out["id"] = out.machine_id.astype(str) + "|" + out.season
    out = out.sort_values(["id", "start"]).reset_index(drop=True)
    out["n_prior"] = out.groupby("id").event.cumsum() - out.event
    for c in covariates:
        out[c] = out[c].fillna(out[c].median())
    return out


def _ctv(df, covariates, strata=None, penalizer=0.01):
    from lifelines import CoxTimeVaryingFitter
    cols = ["id", "start", "stop", "event"] + list(covariates) + ([strata] if strata else [])
    m = CoxTimeVaryingFitter(penalizer=penalizer)
    m.fit(df[cols], id_col="id", event_col="event", start_col="start", stop_col="stop",
          strata=[strata] if strata else None, show_progress=False)
    return CoxFit(m.params_, m.standard_errors_, m, int(df.event.sum()))


def recurrent_cox(df: pd.DataFrame, kind: str = "AG", covariates: list[str] | None = None,
                  max_stratum: int = 4) -> CoxFit:
    """Plugs as recurrent events: Andersen-Gill (one baseline, total time) or Prentice-Williams-Peterson
    (total time, baseline stratified by the number of earlier plugs, capped at `max_stratum`)."""
    covariates = covariates or [c for c in df.columns if c not in ("id", "machine_id", "season", "start", "stop",
                                                                   "event", "n_prior")]
    if kind == "AG":
        return _ctv(df, covariates)
    if kind == "PWP":
        d = df.assign(stratum=np.minimum(df.n_prior, max_stratum))
        return _ctv(d, covariates, strata="stratum")
    raise ValueError(f"kind must be AG or PWP, not {kind!r}")


def cause_specific_cox(df_by_kind: dict[str, pd.DataFrame], covariates: list[str]) -> dict[str, CoxFit]:
    """One Cox model per failure kind; failures of other kinds only end the interval (cause-specific)."""
    out = {}
    for k, d in df_by_kind.items():
        if d.event.sum() < 3:
            out[k] = None
            continue
        out[k] = _ctv(d, covariates, penalizer=0.05)
    return out


def _censoring_km(time: np.ndarray, cens: np.ndarray):
    """Kaplan-Meier of the censoring time; an event and a censoring at the same time put the event first."""
    ct = np.unique(time[cens])
    surv = np.ones(len(ct))
    g = 1.0
    for i, c in enumerate(ct):
        n = np.sum(time > c) + np.sum((time == c) & cens)
        dc = np.sum((time == c) & cens)
        g *= 1.0 - dc / n if n > 0 else 1.0
        surv[i] = g
    return ct, surv


def _g_before(t: np.ndarray, ct: np.ndarray, surv: np.ndarray) -> np.ndarray:
    """G(t-): censoring survival just before t."""
    k = np.searchsorted(ct, t, side="left")
    return np.where(k > 0, surv[np.maximum(k - 1, 0)], 1.0)


def finegray_expand(df: pd.DataFrame, kind: str, time: str = "time", event: str = "event") -> pd.DataFrame:
    """The Fine-Gray data set: subjects with a competing event stay at risk after it, with weight
    G(t-)/G(T-) at each later event time t of `kind` (G the censoring survival), one row per such time."""
    t = df[time].to_numpy(float)
    ev = df[event].astype(str).to_numpy()
    cens = (ev == "") | (ev == "censor") | (ev == "nan")
    ct, surv = _censoring_km(t, cens)
    times = np.unique(t[ev == kind])
    base = df.copy()
    base["fg_start"] = 0.0
    base["fg_stop"] = t
    base["fg_status"] = (ev == kind).astype(int)
    base["fg_wt"] = 1.0
    comp = np.flatnonzero(~cens & (ev != kind))
    extra = []
    for i in comp:
        later = times[times > t[i]]
        if not len(later):
            continue
        g0 = _g_before(np.array([t[i]]), ct, surv)[0]
        starts = np.r_[t[i], later[:-1]]
        rows = pd.DataFrame(np.repeat(df.iloc[[i]].to_numpy(), len(later), axis=0), columns=df.columns)
        rows["fg_start"] = starts
        rows["fg_stop"] = later
        rows["fg_status"] = 0
        rows["fg_wt"] = _g_before(later, ct, surv) / g0
        extra.append(rows)
    out = pd.concat([base] + extra, ignore_index=True) if extra else base
    return out.astype({c: df[c].dtype for c in df.columns})


def fine_gray(df: pd.DataFrame, kind: str, covariates: list[str] | None = None, time: str = "time",
              event: str = "event") -> CoxFit:
    """Subdistribution hazard of `kind` (Fine and Gray 1999): weighted Cox on the Fine-Gray expansion, rows
    entering at `fg_start` (lifelines CoxPHFitter with entry and weights columns)."""
    from lifelines import CoxPHFitter
    covariates = covariates or [c for c in df.columns if c not in (time, event, "id", "machine_id", "season")]
    x = finegray_expand(df[[time, event] + list(covariates)], kind, time, event)
    d = x[["fg_start", "fg_stop", "fg_status", "fg_wt"] + list(covariates)].astype(float)
    d = d[d.fg_stop > d.fg_start]
    m = CoxPHFitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(d, duration_col="fg_stop", event_col="fg_status", entry_col="fg_start", weights_col="fg_wt",
              robust=True)
    return CoxFit(m.params_, m.standard_errors_, m, int((df[event].astype(str) == kind).sum()))


# ---------------------------------------------------------------- LightGBM, SHAP pairs, cab rules

@dataclass
class LgbmFit:
    model: object
    features: list
    target: str

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.features])[:, 1]


def lgbm_hazard(df: pd.DataFrame, features: list[str], target: str, seed: int = 0, **params) -> LgbmFit:
    """Gradient-boosted trees for an event within the horizon coded in `target` (0/1 per window)."""
    import lightgbm as lgb
    p = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=100, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=4, verbose=-1)
    p.update(params)
    m = lgb.LGBMClassifier(**p)
    m.fit(df[features], df[target].to_numpy(int))
    return LgbmFit(m, list(features), target)


def shap_pairs(fit: LgbmFit, df: pd.DataFrame, top: int = 10, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Feature pairs ranked by mean absolute SHAP interaction value (Lundberg et al. 2020), on a sample."""
    import shap
    X = _sample(df[fit.features], n, seed)
    vals = shap.TreeExplainer(fit.model).shap_interaction_values(X)
    if isinstance(vals, list):
        vals = vals[-1]
    m = np.abs(vals).mean(axis=0)
    k = len(fit.features)
    rows = [(fit.features[i], fit.features[j], float(m[i, j] + m[j, i])) for i in range(k) for j in range(i + 1, k)]
    out = pd.DataFrame(rows, columns=["a", "b", "strength"]).sort_values("strength", ascending=False)
    return out.head(top).reset_index(drop=True)


def alert_rules(fit, df: pd.DataFrame, max_depth: int = 2, share: float = 0.1, features: list[str] | None = None,
                n_rules: int = 3, n: int = 20_000, digits: int = 3, seed: int = 0) -> list[str]:
    """Rules a driver can read: conjunctions of up to `max_depth` conditions 'x > a' or 'x <= a' (thresholds at
    the deciles), searched exhaustively for the best F1 against the model's top `share` of risk. Returns up to
    `n_rules` rules on different features, best first."""
    features = features or list(fit.features)
    d = _sample(df, n, seed)
    score = fit.predict(d)
    hi = score >= np.quantile(score, 1.0 - share)
    X = d[features].to_numpy(float)
    conds, text, feat = [], [], []
    for j, name in enumerate(features):
        x = X[:, j]
        ok = np.isfinite(x)
        if not ok.any():
            continue
        for q in np.unique(np.round(np.quantile(x[ok], np.linspace(0.1, 0.9, 9)), digits)):
            conds += [ok & (x > q), ok & (x <= q)]
            text += [f"{name} > {q:g}", f"{name} <= {q:g}"]
            feat += [j, j]
    C = np.array(conds, dtype=np.float32)
    feat = np.array(feat)
    n_hi = float(hi.sum())
    if max_depth >= 2:
        tp = C[:, hi] @ C[:, hi].T
        sup = C @ C.T
        f1 = 2.0 * tp / (sup + n_hi)
        f1[feat[:, None] == feat[None, :]] = -1.0           # two conditions on one feature: use a single one
        np.fill_diagonal(f1, 2.0 * C[:, hi].sum(1) / (C.sum(1) + n_hi))
    else:
        f1 = np.diag(2.0 * C[:, hi].sum(1) / (C.sum(1) + n_hi))
    iu = np.triu_indices(len(C))
    order = np.argsort(-f1[iu])
    rules, used = [], []
    for k in order:
        i, j = iu[0][k], iu[1][k]
        if f1[i, j] <= 0:
            break
        fs = {feat[i], feat[j]}
        if any(fs == u for u in used):
            continue
        used.append(fs)
        rules.append(text[i] if i == j else f"{text[i]} and {text[j]}")
        if len(rules) == n_rules:
            break
    return rules
