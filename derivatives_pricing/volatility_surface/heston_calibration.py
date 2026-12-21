"""Heston calibration with 2 optimizers, and the stability of the parameters from day to day.

    Levenberg-Marquardt (local):   scipy least_squares(method="lm") on unbounded coordinates
                                    v0, kappa, theta, sigma = exp(z), rho = tanh(z).
    Differential evolution (global): scipy differential_evolution on the box Heston.LOWER to Heston.UPPER,
                                    with a final local polish (L-BFGS-B).

Both minimize the same objective: the sum of squared vega-scaled price errors (model - market) / vega,
which is close to the squared implied volatility error. Prices come from the COS method (the Fourier methods project).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares

from numerical_methods.fourier_methods.characteristic_functions import Heston
from numerical_methods.fourier_methods.fourier_pricers import cos_method

DEFAULT_START = (0.02, 2.0, 0.04, 0.5, -0.7)


def heston_prices(model: Heston, surface: pd.DataFrame, terms: int = 256) -> np.ndarray:
    prices = np.empty(len(surface))
    for _, g in surface.groupby("maturity"):
        row = g.iloc[0]
        strikes = g.strike.to_numpy()
        calls = cos_method(model, row.spot, strikes, row.maturity, row.rate, row.dividend, terms)
        parity = row.spot * np.exp(-row.dividend * row.maturity) - strikes * np.exp(-row.rate * row.maturity)
        prices[g.index] = np.where(g.is_call, calls, calls - parity)
    return prices


def vol_residuals(model: Heston, surface: pd.DataFrame) -> np.ndarray:
    """(model - market) / vega for each quote. Parameters far outside the useful range can make the
    characteristic function overflow; those residuals become 1.0 (100 volatility points)."""
    with np.errstate(all="ignore"):
        residual = (heston_prices(model, surface) - surface.mid.to_numpy()) / np.maximum(surface.vega.to_numpy(), 1e-3)
    return np.where(np.isfinite(residual), residual, 1.0)


@dataclass(frozen=True)
class Fit:
    model: Heston
    rmse: float  # in implied volatility units
    evaluations: int
    seconds: float


def _to_model(z: np.ndarray) -> Heston:
    return Heston(*np.exp(z[:4]), np.tanh(z[4]))


def _from_model(params) -> np.ndarray:
    v0, kappa, theta, sigma, rho = params
    return np.array([np.log(v0), np.log(kappa), np.log(theta), np.log(sigma), np.arctanh(rho)])


def fit_levenberg_marquardt(surface: pd.DataFrame, start=DEFAULT_START, fixed_kappa: float | None = None) -> Fit:
    """With `fixed_kappa`, kappa stays at that value and the other 4 parameters are fitted (a profile)."""
    t0 = time.perf_counter()
    z0 = _from_model(start)
    if fixed_kappa is None:
        def to_model(z):
            return _to_model(z)
    else:
        z0 = np.delete(z0, 1)

        def to_model(z):
            return _to_model(np.insert(z, 1, np.log(fixed_kappa)))
    result = least_squares(lambda z: vol_residuals(to_model(z), surface), z0, method="lm", xtol=1e-10, ftol=1e-10)
    model = to_model(result.x)
    rmse = float(np.sqrt(np.mean(vol_residuals(model, surface) ** 2)))
    return Fit(model, rmse, result.nfev, time.perf_counter() - t0)


def fit_differential_evolution(surface: pd.DataFrame, seed: int = 0, maxiter: int = 60, popsize: int = 10) -> Fit:
    t0 = time.perf_counter()

    def objective(x):
        return float(np.sum(vol_residuals(Heston(*x), surface) ** 2))

    result = differential_evolution(objective, list(zip(Heston.LOWER, Heston.UPPER)), seed=seed, maxiter=maxiter,
                                    popsize=popsize, tol=1e-8, polish=True, init="sobol")
    model = Heston(*result.x)
    rmse = float(np.sqrt(np.mean(vol_residuals(model, surface) ** 2)))
    return Fit(model, rmse, result.nfev, time.perf_counter() - t0)
