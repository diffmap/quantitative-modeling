"""Rolling 1-day VaR and ES forecasts, including conditional EVT (McNeil and Frey, 2000).

Conditional EVT has 2 steps:
  1. Fit GJR-GARCH with normal innovations by quasi-maximum likelihood. This gives the variance forecast h_{t+1} and
     the standardized residuals z_t, which are approximately independent but still fat-tailed.
  2. Fit a GPD to the largest losses of -z (the `exceedances` largest). The loss forecast is
         VaR_q = -mu + sqrt(h_{t+1}) VaR_q(-z),   ES_q = -mu + sqrt(h_{t+1}) ES_q(-z).
The other methods are historical simulation, a GPD on the raw losses (unconditional EVT), and GJR-GARCH with normal
or Student-t quantiles. All refit every `refit_every` days on the last `window` days; the GARCH variance updates daily.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import norm, t as student_t

from econometrics.financial_econometrics.extreme_value_theory.evt import fit_gpd_top
from econometrics.financial_econometrics.volatility_forecasting import garch

METHODS = ["Historical", "Unconditional EVT", "GARCH-normal", "GARCH-t", "Conditional EVT"]


def normal_es(q: float) -> float:
    return norm.pdf(norm.ppf(q)) / (1 - q)


def standardized_t_quantiles(q: float, nu: float) -> tuple[float, float]:
    """VaR and ES of a Student-t scaled to variance 1."""
    scale = np.sqrt((nu - 2) / nu)
    x = student_t.ppf(q, nu)
    density = np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)) * (1 + x**2 / nu) ** (
        -(nu + 1) / 2)
    es = density / (1 - q) * (nu + x**2) / (nu - 1)
    return scale * x, scale * es


def rolling_var_es(losses: pd.Series, levels=(0.99, 0.999), window: int = 1000, refit_every: int = 21,
                   exceedances: int = 100) -> pd.DataFrame:
    """Columns (measure, level, method) for the days losses.index[window:]. Measures are 'VaR' and 'ES'."""
    values = losses.to_numpy()
    returns = -values
    n_out = values.size - window
    columns = pd.MultiIndex.from_product([["VaR", "ES"], levels, METHODS], names=["measure", "level", "method"])
    out = pd.DataFrame(np.nan, index=losses.index[window:], columns=columns)
    previous: dict[str, garch.GarchFit] = {}
    for start in range(window, values.size, refit_every):
        end = min(start + refit_every, values.size)
        rows = slice(start - window, end - window)
        train = values[start - window:start]
        gpd_raw = fit_gpd_top(train, exceedances)
        sigmas, mus = {}, {}
        for name, innovation in (("GARCH-normal", garch.Innovation.NORMAL), ("GARCH-t", garch.Innovation.STUDENT_T)):
            fitted = garch.fit(returns[start - window:start], garch.Model.GJR, innovation,
                               garch.start_from(previous[name]) if name in previous else None)
            previous[name] = fitted
            h = garch.variance_path(garch.Model.GJR, fitted.params, returns[start - window:end - 1] - fitted.mu,
                                    float(returns[start - window:start].var()))
            sigmas[name], mus[name] = np.sqrt(h[window:]), fitted.mu
        normal_fit = previous["GARCH-normal"]
        z_losses = -(returns[start - window:start] - normal_fit.mu) / np.sqrt(normal_fit.variance[:-1])
        gpd_z = fit_gpd_top(z_losses, exceedances)
        nu = previous["GARCH-t"].shape[0]
        for q in levels:
            t_var, t_es = standardized_t_quantiles(q, nu)
            tail = np.sort(train)[int(np.floor(q * train.size)):]
            measures = {
                "Historical": (np.quantile(train, q), tail.mean()),
                "Unconditional EVT": (gpd_raw.var(q), gpd_raw.es(q)),
                "GARCH-normal": (-mus["GARCH-normal"] + sigmas["GARCH-normal"] * norm.ppf(q),
                                 -mus["GARCH-normal"] + sigmas["GARCH-normal"] * normal_es(q)),
                "GARCH-t": (-mus["GARCH-t"] + sigmas["GARCH-t"] * t_var, -mus["GARCH-t"] + sigmas["GARCH-t"] * t_es),
                "Conditional EVT": (-mus["GARCH-normal"] + sigmas["GARCH-normal"] * gpd_z.var(q),
                                    -mus["GARCH-normal"] + sigmas["GARCH-normal"] * gpd_z.es(q)),
            }
            for method, (var, es) in measures.items():
                out.iloc[rows, out.columns.get_loc(("VaR", q, method))] = var
                out.iloc[rows, out.columns.get_loc(("ES", q, method))] = es
    assert out.notna().all().all() and len(out) == n_out
    return out
