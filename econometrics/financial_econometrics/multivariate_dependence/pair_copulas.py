"""Bivariate (pair) copulas: density, h-function, inverse h-function, fit, and tail dependence.

A copula C(u, v) joins two uniform margins. The h-function is the conditional distribution h(u | v) = dC(u, v) / dv.
A vine copula uses h-functions to move from one tree to the next, and the inverse h-function to simulate.

Families (theta: parameters):
  * Gaussian (rho):   no tail dependence.
  * Student-t (rho, nu):   the same tail dependence in both tails, 2 t_{nu+1}(-sqrt((nu + 1)(1 - rho) / (1 + rho))).
  * Clayton (theta > 0):   C = (u^-theta + v^-theta - 1)^(-1/theta). Lower tail dependence 2^(-1/theta).
  * Gumbel (theta >= 1):   C = exp(-((-ln u)^theta + (-ln v)^theta)^(1/theta)). Upper tail dependence 2 - 2^(1/theta).
  * Survival Clayton and survival Gumbel: the copula of (1 - U, 1 - V). This swaps the lower and the upper tail.
Clayton and Gumbel need positive dependence. This module does not use the 90 and 270 degree rotations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import kendalltau, norm, t as student

EPS = 1e-10


class Family(StrEnum):
    INDEPENDENCE = "Independence"
    GAUSSIAN = "Gaussian"
    STUDENT_T = "Student-t"
    CLAYTON = "Clayton"
    GUMBEL = "Gumbel"
    SURVIVAL_CLAYTON = "Survival Clayton"
    SURVIVAL_GUMBEL = "Survival Gumbel"


_BASE = {Family.SURVIVAL_CLAYTON: Family.CLAYTON, Family.SURVIVAL_GUMBEL: Family.GUMBEL}
_BOUNDS = {Family.INDEPENDENCE: [], Family.GAUSSIAN: [(-0.99, 0.99)], Family.STUDENT_T: [(-0.99, 0.99), (2.1, 50.0)],
           Family.CLAYTON: [(1e-4, 30.0)], Family.GUMBEL: [(1.0, 30.0)]}


def _clip(u):
    return np.clip(u, EPS, 1 - EPS)


def _log_density(family: Family, theta: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    if family is Family.INDEPENDENCE:
        return np.zeros_like(u)
    if family is Family.GAUSSIAN:
        rho = theta[0]
        x, y = norm.ppf(u), norm.ppf(v)
        return -0.5 * np.log(1 - rho**2) - (rho**2 * (x**2 + y**2) - 2 * rho * x * y) / (2 * (1 - rho**2))
    if family is Family.STUDENT_T:
        rho, nu = theta
        x, y = student.ppf(u, nu), student.ppf(v, nu)
        return (gammaln((nu + 2) / 2) + gammaln(nu / 2) - 2 * gammaln((nu + 1) / 2) - 0.5 * np.log(1 - rho**2)
                - (nu + 2) / 2 * np.log1p((x**2 + y**2 - 2 * rho * x * y) / (nu * (1 - rho**2)))
                + (nu + 1) / 2 * (np.log1p(x**2 / nu) + np.log1p(y**2 / nu)))
    if family is Family.CLAYTON:
        th = theta[0]
        lu, lv = np.log(u), np.log(v)
        return (np.log1p(th) - (1 + th) * (lu + lv)
                - (2 + 1 / th) * np.log(np.exp(-th * lu) + np.exp(-th * lv) - 1))
    th = theta[0]  # Gumbel
    x, y = -np.log(u), -np.log(v)
    s = x**th + y**th
    a = s ** (1 / th)
    return (-a + (th - 1) * (np.log(x) + np.log(y)) - (2 - 1 / th) * np.log(s) + np.log(a + th - 1)
            - np.log(u) - np.log(v))


def _h(family: Family, theta: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """h(u | v) = P(U <= u | V = v)."""
    if family is Family.INDEPENDENCE:
        return u
    if family is Family.GAUSSIAN:
        rho = theta[0]
        return norm.cdf((norm.ppf(u) - rho * norm.ppf(v)) / np.sqrt(1 - rho**2))
    if family is Family.STUDENT_T:
        rho, nu = theta
        x, y = student.ppf(u, nu), student.ppf(v, nu)
        return student.cdf((x - rho * y) / np.sqrt((nu + y**2) * (1 - rho**2) / (nu + 1)), nu + 1)
    if family is Family.CLAYTON:
        th = theta[0]
        return v ** (-th - 1) * (u**-th + v**-th - 1) ** (-1 - 1 / th)
    th = theta[0]  # Gumbel
    x, y = -np.log(u), -np.log(v)
    s = x**th + y**th
    return np.exp(-s ** (1 / th)) / v * y ** (th - 1) * s ** (1 / th - 1)


def _h_inverse(family: Family, theta: np.ndarray, w: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The u that solves h(u | v) = w."""
    if family is Family.INDEPENDENCE:
        return w
    if family is Family.GAUSSIAN:
        rho = theta[0]
        return norm.cdf(norm.ppf(w) * np.sqrt(1 - rho**2) + rho * norm.ppf(v))
    if family is Family.STUDENT_T:
        rho, nu = theta
        y = student.ppf(v, nu)
        x = student.ppf(w, nu + 1) * np.sqrt((nu + y**2) * (1 - rho**2) / (nu + 1)) + rho * y
        return student.cdf(x, nu)
    if family is Family.CLAYTON:
        th = theta[0]
        return ((w * v ** (th + 1)) ** (-th / (1 + th)) + 1 - v**-th) ** (-1 / th)
    # Gumbel: h(u | v) increases in u, so bisection on ln u is safe.
    low, high = np.full_like(w, np.log(EPS)), np.zeros_like(w)
    for _ in range(60):
        middle = 0.5 * (low + high)
        below = _h(family, theta, np.exp(middle), v) < w
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return np.exp(0.5 * (low + high))


@dataclass(frozen=True)
class PairCopula:
    family: Family
    theta: np.ndarray
    log_likelihood: float = np.nan

    def _flip(self):
        return self.family in _BASE

    def log_density(self, u, v):
        u, v = _clip(np.asarray(u, float)), _clip(np.asarray(v, float))
        if self._flip():
            return _log_density(_BASE[self.family], self.theta, 1 - u, 1 - v)
        return _log_density(self.family, self.theta, u, v)

    def h(self, u, v):
        u, v = _clip(np.asarray(u, float)), _clip(np.asarray(v, float))
        if self._flip():
            return _clip(1 - _h(_BASE[self.family], self.theta, 1 - u, 1 - v))
        return _clip(_h(self.family, self.theta, u, v))

    def h_inverse(self, w, v):
        w, v = _clip(np.asarray(w, float)), _clip(np.asarray(v, float))
        if self._flip():
            return _clip(1 - _h_inverse(_BASE[self.family], self.theta, 1 - w, 1 - v))
        return _clip(_h_inverse(self.family, self.theta, w, v))

    def simulate(self, n: int, rng: np.random.Generator) -> np.ndarray:
        v, w = rng.uniform(size=(2, n))
        return np.column_stack([self.h_inverse(w, v), v])

    @property
    def parameters(self) -> int:
        return len(self.theta)

    @property
    def aic(self) -> float:
        return 2 * self.parameters - 2 * self.log_likelihood

    @property
    def tail_dependence(self) -> tuple[float, float]:
        """(lower, upper) tail dependence coefficients."""
        base = _BASE.get(self.family, self.family)
        if base is Family.STUDENT_T:
            rho, nu = self.theta
            value = 2 * student.cdf(-np.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)
            return float(value), float(value)
        if base is Family.CLAYTON:
            pair = (2 ** (-1 / self.theta[0]), 0.0)
        elif base is Family.GUMBEL:
            pair = (0.0, 2 - 2 ** (1 / self.theta[0]))
        else:
            pair = (0.0, 0.0)
        lower, upper = pair[::-1] if self._flip() else pair
        return float(lower), float(upper)


def _start(family: Family, tau: float) -> np.ndarray:
    base = _BASE.get(family, family)
    rho = np.sin(np.pi * tau / 2)
    return {Family.INDEPENDENCE: np.array([]), Family.GAUSSIAN: np.array([rho]),
            Family.STUDENT_T: np.array([rho, 8.0]), Family.CLAYTON: np.array([max(2 * tau / (1 - tau), 0.01)]),
            Family.GUMBEL: np.array([max(1 / (1 - tau), 1.01)])}[base]


def fit(u: np.ndarray, v: np.ndarray, family: Family) -> PairCopula:
    """Maximum likelihood, started from the inversion of Kendall's tau."""
    if family is Family.INDEPENDENCE:
        return PairCopula(family, np.array([]), 0.0)
    tau = kendalltau(u, v)[0]

    def negative(theta):
        value = -np.sum(PairCopula(family, theta).log_density(u, v))
        return value if np.isfinite(value) else 1e10

    bounds = _BOUNDS[_BASE.get(family, family)]
    start = np.clip(_start(family, tau), [b[0] for b in bounds], [b[1] for b in bounds])
    result = minimize(negative, start, method="L-BFGS-B", bounds=bounds)
    return PairCopula(family, result.x, -float(result.fun))


def select(u: np.ndarray, v: np.ndarray) -> PairCopula:
    """The family with the lowest AIC. Clayton and Gumbel (and their survival forms) need tau > 0."""
    tau = kendalltau(u, v)[0]
    families = [Family.INDEPENDENCE, Family.GAUSSIAN, Family.STUDENT_T]
    if tau > 0.05:
        families += [Family.CLAYTON, Family.GUMBEL, Family.SURVIVAL_CLAYTON, Family.SURVIVAL_GUMBEL]
    return min((fit(u, v, f) for f in families), key=lambda c: c.aic)
