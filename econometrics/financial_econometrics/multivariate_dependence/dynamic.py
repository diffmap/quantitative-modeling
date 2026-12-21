"""Dynamic conditional correlation (DCC) and scalar BEKK, by Gaussian quasi maximum likelihood.

Both models use the same linear recursion for a d x d matrix M_t, with a target M (the sample mean of x x'):
    M_t = (1 - a - b) M + a x_{t-1} x_{t-1}' + b M_{t-1},   a, b >= 0, a + b < 1.

  * Scalar BEKK(1,1) with variance targeting: x_t = eps_t (the demeaned returns) and H_t = M_t is the covariance.
    In the usual BEKK form H_t = C C' + A eps eps' A' + B H B' with A = sqrt(a) I and B = sqrt(b) I.
  * DCC(1,1) (Engle, 2002): x_t = z_t (the GARCH standardized residuals) and Q_t = M_t. The correlation is
    R_t = diag(Q_t)^(-1/2) Q_t diag(Q_t)^(-1/2). The 2-step estimate fits the univariate GARCH models first, then a
    and b from the correlation part of the likelihood, sum_t (ln|R_t| + z_t' R_t^-1 z_t) / 2.
Each element of M_t follows a scalar linear filter, so `scipy.signal.lfilter` runs the recursion with no Python loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


def recursion(x: np.ndarray, target: np.ndarray, a: float, b: float) -> np.ndarray:
    """M_0, ..., M_n (n + 1 matrices). M_0 is the target, and M_n is the forecast for the next day."""
    n, d = x.shape
    outer = np.einsum("ti,tj->tij", x, x).reshape(n, d * d)
    drive = (1 - a - b) * target.reshape(1, -1) + a * outer
    m = lfilter([1.0], [1.0, -b], drive, axis=0, zi=b * target.reshape(1, -1))[0]
    return np.concatenate([target[None], m.reshape(n, d, d)])


def correlation(q: np.ndarray) -> np.ndarray:
    root = np.sqrt(np.einsum("tii->ti", q))
    return q / (root[:, :, None] * root[:, None, :])


def _gaussian_terms(matrices: np.ndarray, x: np.ndarray) -> float:
    """sum_t (ln|M_t| + x_t' M_t^-1 x_t) / 2."""
    sign, logdet = np.linalg.slogdet(matrices)
    if np.any(sign <= 0):
        return 1e10
    quad = np.einsum("ti,ti->t", x, np.linalg.solve(matrices, x[:, :, None])[:, :, 0])
    return 0.5 * float(np.sum(logdet + quad))


def _fit(objective) -> tuple[float, float]:
    def wrapped(p):
        a, b = p
        return 1e10 if a + b >= 0.999 else objective(a, b)

    result = minimize(wrapped, [0.03, 0.95], method="L-BFGS-B", bounds=[(0.0, 0.5), (0.0, 0.998)])
    return float(result.x[0]), float(result.x[1])


@dataclass(frozen=True)
class DynamicModel:
    kind: str  # "DCC" or "BEKK"
    a: float
    b: float
    target: np.ndarray

    def path(self, x: np.ndarray) -> np.ndarray:
        """Conditional correlation (DCC) or covariance (BEKK) for each day of x, and one more for the next day."""
        m = recursion(x, self.target, self.a, self.b)
        return correlation(m) if self.kind == "DCC" else m


def fit_dcc(z: np.ndarray) -> DynamicModel:
    target = z.T @ z / len(z)
    a, b = _fit(lambda a, b: _gaussian_terms(correlation(recursion(z, target, a, b))[:-1], z))
    return DynamicModel("DCC", a, b, target)


def fit_bekk(eps: np.ndarray) -> DynamicModel:
    target = eps.T @ eps / len(eps)
    a, b = _fit(lambda a, b: _gaussian_terms(recursion(eps, target, a, b)[:-1], eps))
    return DynamicModel("BEKK", a, b, target)


def simulate(kind: str, a: float, b: float, target: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draws from the model with normal innovations. For DCC the draws are the standardized residuals z_t."""
    d = len(target)
    m, out = target.copy(), np.empty((n, d))
    for t in range(n):
        cov = m if kind == "BEKK" else m / np.sqrt(np.outer(np.diag(m), np.diag(m)))
        out[t] = np.linalg.cholesky(cov) @ rng.standard_normal(d)
        m = (1 - a - b) * target + a * np.outer(out[t], out[t]) + b * m
    return out
