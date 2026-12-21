"""Unit root and cointegration tests, and the VECM.

  * ADF: regress dx_t on a constant, x_{t-1}, and k lagged differences. The statistic is the t-value of x_{t-1}.
  * Engle-Granger (2 steps): regress y on a constant and x, then run the ADF test on the residuals. The residuals come
    from an estimated beta, so the critical values are lower than for the ADF test (MacKinnon, 2010, N = 2).
  * Johansen: reduced rank regression of dX_t on X_{t-1}, with a constant and k lagged differences. The squared
    canonical correlations lambda_1 > ... > lambda_m give
        trace(r) = -T sum_{i > r} ln(1 - lambda_i),   max-eigenvalue(r) = -T ln(1 - lambda_{r+1}).
    The test of rank r rejects when the statistic is above the critical value. The deterministic case is an
    unrestricted constant ("det_order = 0" in statsmodels), with the critical values of Osterwald-Lenum (1992).
  * VECM: dX_t = alpha beta' X_{t-1} + c + sum_i Gamma_i dX_{t-i} + e_t. beta holds the cointegrating vectors, and
    alpha says how fast each variable moves back toward the long-run relation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

# MacKinnon (2010) response surface for the 5% critical value with a constant: b0 + b1 / T + b2 / T^2.
_MACKINNON_5PCT = {1: (-2.86154, -2.8903, -4.234), 2: (-3.33613, -6.1101, -6.823)}
# Osterwald-Lenum 95% critical values for m - r = 1, 2, 3 common trends.
JOHANSEN_TRACE_95 = (3.8415, 15.4943, 29.7961)
JOHANSEN_MAX_95 = (3.8415, 14.2639, 21.1314)


def critical_value_5pct(n_variables: int, nobs: int) -> float:
    b0, b1, b2 = _MACKINNON_5PCT[n_variables]
    return b0 + b1 / nobs + b2 / nobs**2


def _lagged_design(x: np.ndarray, lags: int, constant: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dx_t, x_{t-1}, [1, dx_{t-1}, ..., dx_{t-lags}]) for t = lags + 1, ..., n - 1. x is n x m."""
    dx = np.diff(x, axis=0)
    rows = len(dx) - lags
    short = [np.ones((rows, int(constant)))] + [dx[lags - i:len(dx) - i] for i in range(1, lags + 1)]
    return dx[lags:], x[lags:-1], np.hstack(short)


def adf(x: np.ndarray, lags: int = 1, constant: bool = True) -> float:
    """ADF t-statistic with `lags` lagged differences, with or without a constant."""
    dy, level, short = _lagged_design(np.asarray(x, float)[:, None], lags, constant)
    design = np.hstack([level, short])
    coef, *_ = np.linalg.lstsq(design, dy[:, 0], rcond=None)
    resid = dy[:, 0] - design @ coef
    s2 = resid @ resid / (len(dy) - design.shape[1])
    return float(coef[0] / np.sqrt(s2 * np.linalg.inv(design.T @ design)[0, 0]))


@dataclass(frozen=True)
class EngleGranger:
    intercept: float
    beta: float
    statistic: float
    critical_5pct: float
    residuals: np.ndarray

    @property
    def cointegrated(self) -> bool:
        return self.statistic < self.critical_5pct


def engle_granger(y: np.ndarray, x: np.ndarray, lags: int = 1) -> EngleGranger:
    y, x = np.asarray(y, float), np.asarray(x, float)
    design = np.column_stack([np.ones_like(x), x])
    (intercept, beta), *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - intercept - beta * x
    # The residuals have mean 0 by construction, so the second step has no constant (as in statsmodels `coint`).
    statistic = adf(resid, lags, constant=False)
    return EngleGranger(float(intercept), float(beta), statistic, critical_value_5pct(2, len(y) - 1), resid)


@dataclass(frozen=True)
class Johansen:
    eigenvalues: np.ndarray  # lambda_1 > ... > lambda_m
    vectors: np.ndarray  # columns are the cointegrating vectors beta, in the same order
    trace: np.ndarray  # trace(r) for r = 0..m-1
    max_eigenvalue: np.ndarray
    lags: int

    @property
    def rank(self) -> int:
        """The first r that the trace test does not reject, at 5%."""
        m = len(self.trace)
        for r in range(m):
            if self.trace[r] < JOHANSEN_TRACE_95[m - r - 1]:
                return r
        return m


def _residuals(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return y - z @ np.linalg.lstsq(z, y, rcond=None)[0]


def johansen(x: np.ndarray, lags: int = 1) -> Johansen:
    """x is n x m with m <= 3 (the size of the stored critical value tables)."""
    x = np.asarray(x, float)
    dx, level, short = _lagged_design(x, lags)
    r0, r1 = _residuals(dx, short), _residuals(level, short)
    t = len(r0)
    s00, s01, s11 = r0.T @ r0 / t, r0.T @ r1 / t, r1.T @ r1 / t
    # Solve |lambda S11 - S10 S00^-1 S01| = 0 as a symmetric-definite generalized eigenproblem.
    values, vectors = eigh(s01.T @ np.linalg.solve(s00, s01), s11)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    log_terms = -t * np.log(1 - values)
    trace = np.array([log_terms[r:].sum() for r in range(len(values))])
    return Johansen(values, vectors, trace, log_terms, lags)


@dataclass(frozen=True)
class VECM:
    alpha: np.ndarray  # m x r loadings
    beta: np.ndarray  # m x r cointegrating vectors, normalized so the first row is 1
    constant: np.ndarray
    gamma: np.ndarray  # m x (m * lags) short-run coefficients


def fit_vecm(x: np.ndarray, rank: int, lags: int = 1) -> VECM:
    """Johansen beta, then alpha, the constant, and Gamma by OLS of dX_t on beta' X_{t-1} and the short-run terms."""
    x = np.asarray(x, float)
    beta = johansen(x, lags).vectors[:, :rank]
    beta = beta / beta[0]
    dx, level, short = _lagged_design(x, lags)
    design = np.hstack([level @ beta, short])
    coef = np.linalg.lstsq(design, dx, rcond=None)[0].T
    return VECM(coef[:, :rank], beta, coef[:, rank], coef[:, rank + 1:])
