"""GARCH(1,1), GJR-GARCH(1,1,1), and EGARCH(1,1,1) with normal, Student-t, and skew-t innovations.

The return is r_t = mu + eps_t, eps_t = sqrt(h_t) z_t, and z_t has mean 0 and variance 1.
  * GARCH:  h_t = omega + alpha eps_{t-1}^2 + beta h_{t-1}
  * GJR:    h_t = omega + (alpha + gamma 1{eps_{t-1} < 0}) eps_{t-1}^2 + beta h_{t-1}
  * EGARCH: ln h_t = omega + alpha (|z_{t-1}| - sqrt(2/pi)) + gamma z_{t-1} + beta ln h_{t-1}
The first variance h_0 is the sample variance of eps. Parameters come from maximum likelihood.
Returns must be in percent, so that omega is not close to 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

ROOT_2_OVER_PI = np.sqrt(2 / np.pi)


class Model(StrEnum):
    GARCH = "GARCH"
    GJR = "GJR-GARCH"
    EGARCH = "EGARCH"


class Innovation(StrEnum):
    NORMAL = "normal"
    STUDENT_T = "Student-t"
    SKEW_T = "skew-t"


def log_density(z: np.ndarray, innovation: Innovation, shape: np.ndarray) -> np.ndarray:
    """Log density of the standardized innovation. shape = () normal, (nu,) Student-t, (nu, lambda) Hansen skew-t."""
    if innovation is Innovation.NORMAL:
        return -0.5 * (np.log(2 * np.pi) + z**2)
    nu = shape[0]
    log_c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    if innovation is Innovation.STUDENT_T:
        return log_c - 0.5 * (nu + 1) * np.log1p(z**2 / (nu - 2))
    lam = shape[1]
    a = 4 * lam * np.exp(log_c) * (nu - 2) / (nu - 1)
    b = np.sqrt(1 + 3 * lam**2 - a**2)
    side = np.where(b * z + a < 0, 1 - lam, 1 + lam)
    return np.log(b) + log_c - 0.5 * (nu + 1) * np.log1p(((b * z + a) / side) ** 2 / (nu - 2))


def variance_path(model: Model, params: np.ndarray, eps: np.ndarray, h0: float) -> np.ndarray:
    """h_0, ..., h_n: the variance of each eps_t and the forecast h_n for the next day."""
    omega, alpha, gamma, beta = params
    if model is Model.EGARCH:
        log_h = np.empty(eps.size + 1)
        log_h[0] = np.log(h0)
        for t in range(eps.size):
            z = eps[t] * np.exp(-0.5 * log_h[t])
            log_h[t + 1] = omega + alpha * (abs(z) - ROOT_2_OVER_PI) + gamma * z + beta * log_h[t]
        with np.errstate(over="ignore"):
            return np.exp(log_h)
    shock = (alpha + gamma * (eps < 0)) * eps**2
    h = np.empty(eps.size + 1)
    h[0] = h0
    h[1:] = lfilter([1.0], [1.0, -beta], omega + shock, zi=[beta * h0])[0]
    return h


def persistence(model: Model, params: np.ndarray) -> float:
    """alpha + gamma / 2 + beta for GARCH and GJR (gamma = 0 for GARCH); beta for EGARCH."""
    _, alpha, gamma, beta = params
    return beta if model is Model.EGARCH else alpha + 0.5 * gamma + beta


@dataclass(frozen=True)
class GarchFit:
    model: Model
    innovation: Innovation
    mu: float
    params: np.ndarray  # omega, alpha, gamma, beta
    shape: np.ndarray
    log_likelihood: float
    variance: np.ndarray  # h_0, ..., h_n; the last value is the forecast for day n + 1

    @property
    def forecast(self) -> float:
        return float(self.variance[-1])

    @property
    def aic(self) -> float:
        free = 1 + 3 + (self.model is not Model.GARCH) + self.shape.size
        return 2 * free - 2 * self.log_likelihood


def _bounds(model: Model, innovation: Innovation):
    if model is Model.EGARCH:
        core = [(-2.0, 2.0), (0.0, 1.0), (-1.0, 1.0), (0.0, 0.9999)]
    else:
        core = [(1e-6, 10.0), (0.0, 1.0), (0.0, 1.0), (0.0, 0.9999)]
    if model is Model.GARCH:
        core[2] = (0.0, 0.0)
    shape = {Innovation.NORMAL: [], Innovation.STUDENT_T: [(2.1, 100.0)],
             Innovation.SKEW_T: [(2.1, 100.0), (-0.99, 0.99)]}[innovation]
    return [(-1.0, 1.0)] + core + shape


def _start(model: Model, innovation: Innovation, variance: float) -> np.ndarray:
    if model is Model.EGARCH:
        core = [0.02 * np.log(variance), 0.15, -0.1, 0.97]
    else:
        core = [0.05 * variance, 0.05, 0.1 * (model is Model.GJR), 0.85]
    shape = {Innovation.NORMAL: [], Innovation.STUDENT_T: [8.0], Innovation.SKEW_T: [8.0, -0.1]}[innovation]
    return np.array([0.05] + core + shape)


def _unpack(x: np.ndarray):
    return x[0], x[1:5], x[5:]


def _log_likelihood_terms(x: np.ndarray, returns: np.ndarray, model: Model, innovation: Innovation,
                          h0: float) -> np.ndarray:
    """The log-likelihood of each day, for the vector x = (mu, omega, alpha, gamma, beta, shape)."""
    mu, params, shape = _unpack(x)
    eps = returns - mu
    h = variance_path(model, params, eps, h0)[:-1]
    return log_density(eps / np.sqrt(h), innovation, shape) - 0.5 * np.log(h)


def fit(returns: np.ndarray, model: Model, innovation: Innovation, start: np.ndarray | None = None) -> GarchFit:
    """Maximum likelihood with L-BFGS-B. A persistence at or above 1 is rejected with a large penalty."""
    returns = np.asarray(returns, dtype=float)
    h0 = float(returns.var())

    def negative_log_likelihood(x):
        if persistence(model, x[1:5]) >= 0.9999:
            return 1e10
        with np.errstate(all="ignore"):
            value = -np.sum(_log_likelihood_terms(x, returns, model, innovation, h0))
        return value if np.isfinite(value) else 1e10

    x0 = _start(model, innovation, h0) if start is None else start
    result = minimize(negative_log_likelihood, x0, method="L-BFGS-B", bounds=_bounds(model, innovation))
    mu, params, shape = _unpack(result.x)
    return GarchFit(model, innovation, float(mu), params, shape, -float(result.fun),
                    variance_path(model, params, returns - mu, h0))


def start_from(previous: GarchFit) -> np.ndarray:
    """Warm start for the next fit in a rolling window."""
    return np.concatenate([[previous.mu], previous.params, previous.shape])


def robust_standard_errors(result: GarchFit, returns: np.ndarray) -> np.ndarray:
    """Bollerslev-Wooldridge (1992) quasi-maximum-likelihood standard errors.

    The covariance is H^-1 S H^-1. H is the Hessian of the log-likelihood. S is the sum of the outer
    products of the daily scores. The estimate stays valid when the innovation distribution is wrong.
    The order is the order of start_from(result): mu, omega, alpha, gamma, beta, then the shape parameters.
    gamma is NaN for GARCH, because GARCH fixes gamma at 0. The derivatives are central differences.
    A parameter at a bound of the fit (for example alpha = 0) has no valid standard error.
    """
    returns = np.asarray(returns, dtype=float)
    h0 = float(returns.var())
    x = start_from(result)
    free = np.delete(np.arange(x.size), 3) if result.model is Model.GARCH else np.arange(x.size)
    steps = 1e-4 * np.maximum(np.abs(x[free]), 1e-2)
    shifts = np.diag(steps)

    def terms(shift):
        shifted = x.copy()
        shifted[free] += shift
        return _log_likelihood_terms(shifted, returns, result.model, result.innovation, h0)

    scores = np.column_stack([(terms(e) - terms(-e)) / (2 * step) for e, step in zip(shifts, steps)])
    hessian = np.empty((free.size, free.size))
    for i in range(free.size):
        for j in range(i, free.size):
            a, b = shifts[i], shifts[j]
            second = terms(a + b).sum() - terms(a - b).sum() - terms(b - a).sum() + terms(-a - b).sum()
            hessian[i, j] = hessian[j, i] = second / (4 * steps[i] * steps[j])
    inverse = np.linalg.inv(hessian)
    out = np.full(x.size, np.nan)
    out[free] = np.sqrt(np.diag(inverse @ (scores.T @ scores) @ inverse))
    return out
