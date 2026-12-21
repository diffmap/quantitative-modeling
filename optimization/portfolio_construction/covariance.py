"""Covariance estimators for T observations of N assets.

  * Sample: S = X'X / T with demeaned X.
  * Ledoit-Wolf (2004) linear shrinkage to the scaled identity: (1 - a) S + a m I, m = trace(S) / N, with
        a = min(b^2, d^2) / d^2,  d^2 = ||S - m I||^2,  b^2 = (1 / T^2) sum_t ||x_t x_t' - S||^2   (Frobenius norms).
  * OAS (Chen, Wiesel, Eldar, and Hero, 2010): the same target with an oracle-approximating weight for Gaussian data.
  * Analytical nonlinear shrinkage (Ledoit and Wolf, 2020): keep the sample eigenvectors and replace each eigenvalue
    by a function of the whole spectrum. It estimates the spectral density and its Hilbert transform with an
    Epanechnikov kernel. Small eigenvalues move up and large ones move down by different amounts, not by one weight.

The scaled identity target assumes that all assets have similar variances. For bonds and equities this is false, so
`on_correlation` applies an estimator to the standardized returns (the correlation matrix) and then restores the
sample variances.
"""

from __future__ import annotations

import numpy as np


def _centered(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x - x.mean(axis=0)


def sample(x: np.ndarray) -> np.ndarray:
    x = _centered(x)
    return x.T @ x / x.shape[0]


def ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Shrunk covariance and the shrinkage weight."""
    x = _centered(x)
    t, n = x.shape
    s = x.T @ x / t
    m = np.trace(s) / n
    target = m * np.eye(n)
    d2 = np.sum((s - target) ** 2)
    # sum_t ||x_t x_t' - S||^2 = sum_t ||x_t||^4 - T ||S||^2
    b2 = (np.sum(np.sum(x**2, axis=1) ** 2) - t * np.sum(s**2)) / t**2
    weight = min(b2, d2) / d2
    return (1 - weight) * s + weight * target, float(weight)


def oas(x: np.ndarray) -> tuple[np.ndarray, float]:
    x = _centered(x)
    t, n = x.shape
    s = x.T @ x / t
    m = np.trace(s) / n
    alpha = np.mean(s**2)
    denominator = (t + 1) * (alpha - m**2 / n)
    weight = 1.0 if denominator == 0 else min((alpha + m**2) / denominator, 1.0)
    return (1 - weight) * s + weight * m * np.eye(n), float(weight)


def nonlinear(x: np.ndarray) -> np.ndarray:
    """Analytical nonlinear shrinkage for N < T. The sample covariance uses T - 1, as in the original code."""
    x = _centered(x)
    t, n = x.shape
    t -= 1  # one degree of freedom for the mean
    if n >= t:
        raise ValueError("this implementation needs fewer assets than observations")
    s = x.T @ x / t
    eigenvalues, vectors = np.linalg.eigh(s)
    lam = eigenvalues
    bandwidth = t ** (-1 / 3)
    grid = np.tile(lam, (n, 1)).T  # grid[i, j] = lam_i
    h = bandwidth * grid.T  # h[i, j] = h lam_j
    z = (grid - grid.T) / h  # (lam_i - lam_j) / (h lam_j)
    root5 = np.sqrt(5)
    density = (3 / 4 / root5) * np.mean(np.maximum(1 - z**2 / 5, 0) / h, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hilbert_terms = (-3 / 10 / np.pi) * z + (3 / 4 / root5 / np.pi) * (1 - z**2 / 5) * np.log(
            np.abs((root5 - z) / (root5 + z)))
    edge = np.isclose(np.abs(z), root5)
    hilbert_terms[edge] = (-3 / 10 / np.pi) * z[edge]
    hilbert = np.mean(hilbert_terms / h, axis=1)
    ratio = n / t
    shrunk = lam / ((np.pi * ratio * lam * density) ** 2 + (1 - ratio - np.pi * ratio * lam * hilbert) ** 2)
    return vectors @ np.diag(shrunk) @ vectors.T


def on_correlation(estimator):
    """Apply `estimator` to the correlation matrix and keep the sample variances."""
    def estimate(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        scale = x.std(axis=0)
        shrunk = estimator(x / scale)
        root = np.sqrt(np.diag(shrunk))
        return shrunk / np.outer(root, root) * np.outer(scale, scale)
    return estimate


ESTIMATORS = {
    "Sample": sample,
    "Ledoit-Wolf": lambda x: ledoit_wolf(x)[0],
    "OAS": lambda x: oas(x)[0],
    "Nonlinear": nonlinear,
}
