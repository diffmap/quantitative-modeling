"""The spread of a cointegrated pair: an Ornstein-Uhlenbeck fit and a Kalman filter hedge ratio.

  * Ornstein-Uhlenbeck: ds = kappa (mu - s) dt + sigma dW. Sampled every dt, it is an AR(1),
        s_t = c + phi s_{t-1} + e_t,  phi = exp(-kappa dt),  mu = c / (1 - phi),
    so OLS of the AR(1) gives the exact maximum likelihood estimate. The half-life of a deviation is ln 2 / kappa, and
    the stationary standard deviation is sigma_eq = sd(e) / sqrt(1 - phi^2).
  * Kalman filter hedge ratio: the state theta_t = (a_t, b_t) is a random walk, theta_t = theta_{t-1} + w_t with
    w_t ~ N(0, q r I), and y_t = a_t + b_t x_t + v_t with v_t ~ N(0, r). The one-step prediction error e_t and its
    variance F_t give the trading signal e_t / sqrt(F_t). The noise ratio q comes from maximum likelihood with r
    concentrated out. With q = 0 the filter gives recursive least squares, so its last state is the OLS fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class OrnsteinUhlenbeck:
    kappa: float  # per unit of dt
    mu: float
    sigma_eq: float  # stationary standard deviation

    @property
    def half_life(self) -> float:
        return float(np.log(2) / self.kappa) if self.kappa > 0 else np.inf


def fit_ou(spread: np.ndarray, dt: float = 1.0) -> OrnsteinUhlenbeck:
    s = np.asarray(spread, float)
    design = np.column_stack([np.ones(len(s) - 1), s[:-1]])
    (c, phi), *_ = np.linalg.lstsq(design, s[1:], rcond=None)
    resid = s[1:] - c - phi * s[:-1]
    if not 0 < phi < 1:
        return OrnsteinUhlenbeck(0.0, float(s.mean()), float(s.std()))
    return OrnsteinUhlenbeck(float(-np.log(phi) / dt), float(c / (1 - phi)), float(resid.std() / np.sqrt(1 - phi**2)))


@dataclass(frozen=True)
class KalmanPath:
    state: np.ndarray  # n x 2 filtered (a_t, b_t)
    error: np.ndarray  # one-step prediction errors e_t
    error_variance: np.ndarray  # F_t
    log_likelihood: float


def kalman_filter(y: np.ndarray, x: np.ndarray, q: float, r: float, prior: float = 1e4) -> KalmanPath:
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta, p = np.zeros(2), prior * r * np.eye(2)
    states, errors, variances = np.empty((len(y), 2)), np.empty(len(y)), np.empty(len(y))
    for t in range(len(y)):
        p = p + q * r * np.eye(2)
        h = np.array([1.0, x[t]])
        f = h @ p @ h + r
        e = y[t] - h @ theta
        gain = p @ h / f
        theta = theta + gain * e
        p = p - np.outer(gain, h @ p)
        states[t], errors[t], variances[t] = theta, e, f
    burn = 10  # the first predictions come from the diffuse prior
    ll = -0.5 * np.sum(np.log(2 * np.pi * variances[burn:]) + errors[burn:] ** 2 / variances[burn:])
    return KalmanPath(states, errors, variances, float(ll))


def fit_kalman(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """(q, r) by maximum likelihood. For a fixed q, the filter scales with r, so r = mean(e^2 / F) at r = 1."""
    def concentrated(log_q):
        path = kalman_filter(y, x, np.exp(log_q), 1.0)
        r = np.mean(path.error[10:] ** 2 / path.error_variance[10:])
        return 0.5 * np.sum(np.log(r * path.error_variance[10:])) + 0.5 * (len(y) - 10)

    log_q = minimize_scalar(concentrated, bounds=(np.log(1e-8), np.log(1e-1)), method="bounded").x
    path = kalman_filter(y, x, np.exp(log_q), 1.0)
    return float(np.exp(log_q)), float(np.mean(path.error[10:] ** 2 / path.error_variance[10:]))
