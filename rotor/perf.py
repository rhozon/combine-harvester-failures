"""Performance of the estimators over Monte Carlo replications, with Monte Carlo standard errors
(Morris, White and Crowther 2019, table 6)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _one(g: pd.DataFrame, theta: float, theta_se: float) -> dict:
    v = g.value.to_numpy(float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"n": 0}
    sd = float(np.std(v, ddof=1)) if n > 1 else float("nan")
    sq = (v - theta) ** 2
    mse = float(sq.mean())
    mcse_mse = float(np.sqrt(np.sum((sq - mse) ** 2) / (n * (n - 1)))) if n > 1 else float("nan")
    ok = g[np.isfinite(g.value) & np.isfinite(g.lo) & np.isfinite(g.hi)]
    cover = ((ok.lo <= theta) & (theta <= ok.hi)).to_numpy()
    cov = float(cover.mean()) if len(cover) else float("nan")
    return {
        "n": n, "truth": theta, "mean": float(v.mean()), "bias": float(v.mean() - theta),
        "emp_se": sd, "mcse_bias": float(np.sqrt(sd ** 2 / n + theta_se ** 2)) if n > 1 else float("nan"),
        "rmse": float(np.sqrt(mse)), "mcse_rmse": mcse_mse / (2 * np.sqrt(mse)) if mse > 0 else float("nan"),
        "coverage": cov, "mcse_coverage": float(np.sqrt(cov * (1 - cov) / len(cover))) if len(cover) else float("nan"),
        "width": float((ok.hi - ok.lo).mean()) if len(ok) else float("nan"), "n_interval": int(len(ok)),
    }


def performance(estimates: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Bias, empirical SE, RMSE, coverage of the 95% interval and its width, per scenario x method x estimand.

    `estimates` has scenario, method, estimand, rep, value, lo, hi; `truth` has scenario, estimand, value and
    optionally mcse (the truth's own Monte Carlo error, added to the bias MCSE in quadrature)."""
    t = truth.set_index(["scenario", "estimand"])
    rows = []
    for (sc, m, e), g in estimates.groupby(["scenario", "method", "estimand"], sort=True):
        if (sc, e) not in t.index:
            continue
        th = t.loc[(sc, e)]
        se = float(th["mcse"]) if "mcse" in th and np.isfinite(th["mcse"]) else 0.0
        rows.append({"scenario": sc, "method": m, "estimand": e, **_one(g, float(th["value"]), se)})
    return pd.DataFrame(rows)
