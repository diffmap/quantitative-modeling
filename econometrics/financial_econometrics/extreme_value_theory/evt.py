"""Extreme value theory for daily losses: GEV on block maxima, GPD on threshold exceedances, and tail risk measures.

  * Block maxima: the largest loss in each block (here 21 trading days) follows approximately the generalized extreme
    value (GEV) distribution G(x) = exp(-(1 + xi (x - mu) / sigma)^(-1 / xi)).
  * Peaks over threshold: the excess Y = L - u over a high threshold u follows approximately the generalized Pareto
    distribution (GPD) P(Y <= y) = 1 - (1 + xi y / beta)^(-1 / xi).
The shape xi is the same in both: xi > 0 means a power-law (fat) tail with tail index 1 / xi.
With N_u exceedances in n losses, the GPD gives (McNeil, Frey, and Embrechts, 2015, section 5.2):
    VaR_q = u + beta / xi ((n (1 - q) / N_u)^(-xi) - 1)
    ES_q  = VaR_q / (1 - xi) + (beta - xi u) / (1 - xi)        (finite only for xi < 1)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize

from qmcore.data.storage_layers import silver_dir


def load_spy_losses() -> pd.Series:
    """Daily SPY losses in percent: -100 ln(P_t / P_{t-1}) of the adjusted close (dividends included)."""
    frame = (pl.read_parquet(silver_dir("yfinance") / "etf_daily.parquet").filter(pl.col("ticker") == "SPY")
             .sort("date").select("date", "adj_close").to_pandas().set_index("date"))
    return (-100 * np.log(frame["adj_close"]).diff()).dropna().rename("loss")


def block_maxima(losses: pd.Series, block: int = 21) -> np.ndarray:
    """The largest loss in each full block of `block` consecutive days."""
    values = losses.to_numpy()
    count = values.size // block
    return values[: count * block].reshape(count, block).max(axis=1)


def _log_term(x: np.ndarray, xi: float) -> np.ndarray | None:
    """ln(1 + xi x) / xi, which tends to x as xi -> 0. None if 1 + xi x <= 0 for some x."""
    if abs(xi) < 1e-8:
        return x
    inside = 1 + xi * x
    if np.any(inside <= 0):
        return None
    return np.log(inside) / xi


@dataclass(frozen=True)
class GPD:
    xi: float
    beta: float
    threshold: float
    exceedances: int
    sample_size: int

    def var(self, q: float) -> float:
        tail = self.sample_size * (1 - q) / self.exceedances
        if abs(self.xi) < 1e-8:
            return self.threshold - self.beta * np.log(tail)
        return self.threshold + self.beta / self.xi * (tail ** (-self.xi) - 1)

    def es(self, q: float) -> float:
        return self.var(q) / (1 - self.xi) + (self.beta - self.xi * self.threshold) / (1 - self.xi)


def fit_gpd(losses: np.ndarray, threshold: float) -> GPD:
    """Maximum likelihood for the excesses over `threshold`."""
    losses = np.asarray(losses, dtype=float)
    excess = losses[losses > threshold] - threshold

    def negative_log_likelihood(x):
        xi, beta = x[0], np.exp(x[1])
        term = _log_term(excess / beta, xi)
        if term is None:
            return 1e10
        return excess.size * np.log(beta) + (1 + xi) * term.sum()

    result = minimize(negative_log_likelihood, [0.1, np.log(excess.mean())], method="Nelder-Mead",
                      options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
    return GPD(float(result.x[0]), float(np.exp(result.x[1])), float(threshold), int(excess.size), int(losses.size))


def fit_gpd_top(losses: np.ndarray, exceedances: int) -> GPD:
    """GPD with the threshold set so that `exceedances` losses lie above it."""
    ordered = np.sort(np.asarray(losses))[::-1]
    return fit_gpd(losses, float(ordered[exceedances]))


@dataclass(frozen=True)
class GEV:
    xi: float
    mu: float
    sigma: float

    def quantile(self, p: float) -> float:
        y = -np.log(p)
        if abs(self.xi) < 1e-8:
            return self.mu - self.sigma * np.log(y)
        return self.mu + self.sigma / self.xi * (y ** (-self.xi) - 1)

    def return_level(self, blocks: float) -> float:
        """The block maximum that is exceeded on average once in `blocks` blocks."""
        return self.quantile(1 - 1 / blocks)


def fit_gev(maxima: np.ndarray) -> GEV:
    maxima = np.asarray(maxima, dtype=float)

    def negative_log_likelihood(x):
        xi, mu, sigma = x[0], x[1], np.exp(x[2])
        term = _log_term((maxima - mu) / sigma, xi)
        if term is None:
            return 1e10
        return maxima.size * np.log(sigma) + (1 + xi) * term.sum() + np.exp(-term).sum()

    start = [0.1, maxima.mean() - 0.45 * maxima.std(), np.log(0.78 * maxima.std())]
    result = minimize(negative_log_likelihood, start, method="Nelder-Mead",
                      options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
    return GEV(float(result.x[0]), float(result.x[1]), float(np.exp(result.x[2])))


def mean_excess(losses: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """e(u) = E[L - u | L > u]. For a GPD tail, e(u) is linear in u with slope xi / (1 - xi)."""
    losses = np.asarray(losses)
    return np.array([np.mean(losses[losses > u] - u) for u in thresholds])


def hill(losses: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """Hill estimate of xi from the k largest losses: mean(ln X_(i), i < k) - ln X_(k)."""
    ordered = np.sort(np.asarray(losses)[np.asarray(losses) > 0])[::-1]
    logs = np.log(ordered)
    cumulative = np.cumsum(logs)
    ks = np.asarray(ks)
    return cumulative[ks - 1] / ks - logs[ks]
