"""Nelson-Siegel and Svensson yield curves, and the zero-yield panel that the models use.

Maturities are in years. Yields are continuously compounded zero rates in percent.

Nelson-Siegel:  y(tau) = b1 + b2 * L2(tau) + b3 * L3(tau)
    L2(tau) = (1 - exp(-lam*tau)) / (lam*tau)            slope loading, 1 at tau = 0, 0 at tau = inf
    L3(tau) = L2(tau) - exp(-lam*tau)                    curvature loading, 0 at both ends
Svensson adds b4 * L3 with a second decay rate, so the curve can have a second hump.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from term_structure.curve_construction.curve_fitting import (
    Interpolation,
    fit_par_curve,
    treasury_instruments,
)

# Diebold and Li (2006) fix lambda = 0.0609 for maturities in months. This is the same value in years.
# With this value the curvature loading has its maximum at 30 months.
DIEBOLD_LI_LAMBDA = 0.0609 * 12

PANEL_MATURITIES = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0)


def nelson_siegel_loadings(maturities: Sequence[float] | np.ndarray, lam: float) -> np.ndarray:
    """Return the N x 3 matrix of level, slope, and curvature loadings."""
    tau = np.asarray(maturities, dtype=float)
    x = lam * tau
    slope = (1.0 - np.exp(-x)) / x
    curvature = slope - np.exp(-x)
    return np.column_stack([np.ones_like(tau), slope, curvature])


def svensson_loadings(maturities: Sequence[float] | np.ndarray, tau1: float,
                      tau2: float) -> np.ndarray:
    """Return the N x 4 Svensson loadings. tau1 and tau2 are the 2 decay times in years."""
    first = nelson_siegel_loadings(maturities, 1.0 / tau1)
    second = nelson_siegel_loadings(maturities, 1.0 / tau2)[:, 2:]
    return np.hstack([first, second])


def fit_nelson_siegel(yields: pd.DataFrame, lam: float = DIEBOLD_LI_LAMBDA) -> pd.DataFrame:
    """Fit the 3 Nelson-Siegel factors on each date by least squares, with lambda fixed.

    `yields` has one row for each date and one column for each maturity in years.
    Returns one row for each date with the columns level, slope, and curvature.
    """
    loadings = nelson_siegel_loadings(yields.columns.to_numpy(dtype=float), lam)
    betas, *_ = np.linalg.lstsq(loadings, yields.to_numpy().T, rcond=None)
    return pd.DataFrame(betas.T, index=yields.index, columns=["level", "slope", "curvature"])


def nelson_siegel_curve(factors: pd.DataFrame, maturities: Sequence[float],
                        lam: float = DIEBOLD_LI_LAMBDA) -> pd.DataFrame:
    """Return the yields that the factors give at the maturities."""
    loadings = nelson_siegel_loadings(maturities, lam)
    return pd.DataFrame(factors.to_numpy() @ loadings.T, index=factors.index, columns=list(maturities))


def fit_svensson(maturities: Sequence[float], yields: Sequence[float]) -> dict[str, float]:
    """Fit the 6 Svensson parameters to one curve.

    For fixed decay times the betas are a linear least squares problem. A grid search over the decay
    times gives the 3 best start points. A nonlinear least squares solve from each start point then
    adjusts all 6 parameters, and the function keeps the best solution.
    """
    tau = np.asarray(maturities, dtype=float)
    y = np.asarray(yields, dtype=float)

    def betas_for(t1: float, t2: float) -> tuple[np.ndarray, float]:
        loadings = svensson_loadings(tau, t1, t2)
        betas, *_ = np.linalg.lstsq(loadings, y, rcond=None)
        return betas, float(np.sum((loadings @ betas - y) ** 2))

    grid = np.geomspace(0.1, 30.0, 25)
    pairs = sorted(((t1, t2) for t1 in grid for t2 in grid if t2 > 1.5 * t1),
                   key=lambda pair: betas_for(*pair)[1])

    def residuals(p: np.ndarray) -> np.ndarray:
        return svensson_loadings(tau, np.exp(p[4]), np.exp(p[5])) @ p[:4] - y

    # The decay times are bounded to 0.05-30 years. Without a bound, a decay time can go to infinity
    # and the matching beta to a very large value, because the curve is almost flat there.
    lower = np.r_[[-np.inf] * 4, [np.log(0.05)] * 2]
    upper = np.r_[[np.inf] * 4, [np.log(30.0)] * 2]
    solution = min(
        (least_squares(residuals, np.concatenate([betas_for(*pair)[0], np.log(pair)]),
                       bounds=(lower, upper), xtol=1e-12, ftol=1e-12, gtol=1e-12)
         for pair in pairs[:3]),
        key=lambda result: result.cost,
    )
    p = solution.x
    return {"b1": p[0], "b2": p[1], "b3": p[2], "b4": p[3], "tau1": float(np.exp(p[4])),
            "tau2": float(np.exp(p[5])), "rmse": float(np.sqrt(np.mean(solution.fun ** 2)))}


def zero_yield_panel(par_yields: pd.DataFrame,
                     maturities: Sequence[float] = PANEL_MATURITIES) -> pd.DataFrame:
    """Build month-end zero yields from Treasury par yields with the monotone convex curve of the curve construction project.

    Returns one row for each month-end and one column for each maturity in years, in percent.
    """
    month_ends = par_yields.groupby(par_yields.index.to_period("M")).tail(1)
    rows = {}
    for day, quotes in month_ends.iterrows():
        curve = fit_par_curve(treasury_instruments(quotes), Interpolation.MONOTONE_CONVEX)
        rows[day] = curve.zero_rate(list(maturities)).detach().numpy() * 100
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(maturities)).rename_axis("date")
