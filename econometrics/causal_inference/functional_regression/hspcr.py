"""Hilbert-space principal component regression (HS-PCR) of Li, Hoch, and Kosorok (arXiv:2504.16780).

The model is Y = alpha + beta' X + <gamma, Z> + eps, with X in R^d and Z in a separable Hilbert space H.
Here H is L2 on an irregular 2-D domain. A function is a vector of its values on the domain pixels, and
<f, g> = w sum_p f_p g_p, where w is the pixel area.

The method has 3 parts:
  * AS-PCA (paper section 2.2). A finite basis psi*_1..psi*_N with Gram matrix L. The whitener
    L*^(-1/2) = Lambda^(-1/2) Gamma' (nonzero eigenpairs of L) makes an orthonormal basis psi. The method needs
    only the coordinates <psi_l, Z_i> = L*^(-1/2) <psi*, Z_i>. Their covariance M_n has the eigenpairs
    (lambda_j, omega_j), and phi_j = sum_l omega_jl psi_l.
  * The projection diagnostic (paper equations 1 and 2). It tests assumption A2, delta_n = o(1/n), where delta_n is
    the mean squared norm of the part of Z - mu outside span(psi).
  * The regression (paper equation 3). OLS of Y on U = (1, X, <phi_1, Z>, ..., <phi_m, Z>).
Inference is the nonparametric bootstrap of paper section 3.2. Each replicate estimates the eigenfunctions again,
so the intervals include the error of the estimated eigenfunctions (the L_0 term of paper Theorem 16).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh
from scipy.stats import norm


@dataclass(frozen=True)
class Domain:
    """Pixels of a 2-D domain. `points` is (P, 2); `area` is the area of 1 pixel."""

    points: np.ndarray
    area: float

    def inner(self, f: np.ndarray, g: np.ndarray) -> np.ndarray:
        """<f, g> for functions on the last axis. Shapes broadcast as in `f @ g.T`."""
        return self.area * (f @ g.T)


def bspline_basis(domain: Domain, knots_per_axis: int, degree: int = 3) -> np.ndarray:
    """Tensor-product B-splines on the bounding box of the domain, kept where they touch the domain. Shape (P, N).

    The basis is not orthonormal on the domain. AS-PCA corrects this with the Gram matrix.
    """
    columns = []
    for axis in range(2):
        x = domain.points[:, axis]
        inner_knots = np.linspace(x.min(), x.max(), knots_per_axis + 2)
        knots = np.r_[[inner_knots[0]] * degree, inner_knots, [inner_knots[-1]] * degree]
        columns.append(BSpline.design_matrix(x, knots, degree).toarray())
    basis = (columns[0][:, :, None] * columns[1][:, None, :]).reshape(len(domain.points), -1)
    return basis[:, np.abs(basis).sum(axis=0) > 0]


def orthonormalize(domain: Domain, basis: np.ndarray, rtol: float = 1e-8) -> np.ndarray:
    """Stage 1 of AS-PCA: psi = psi* L*^(-1/2)', with L*^(-1/2) = Lambda^(-1/2) Gamma'. Shape (P, rank).

    Lambda and Gamma are the nonzero eigenpairs of the Gram matrix L. "Nonzero" means above rtol times the largest
    eigenvalue. Splines that barely touch the domain give eigenvalues near 1e-10, and they amplify rounding errors.
    """
    gram = domain.inner(basis.T, basis.T)
    values, vectors = np.linalg.eigh(gram)
    keep = values > rtol * values.max()
    return basis @ (vectors[:, keep] / np.sqrt(values[keep]))


@dataclass(frozen=True)
class ASPCA:
    """Estimated eigenpairs. omega_j holds the coordinates of phi_j in psi, so phi_j = psi @ omega[:, j]."""

    eigenvalues: np.ndarray
    omega: np.ndarray

    def scores(self, coords: np.ndarray, m: int) -> np.ndarray:
        """<phi_j, Z_i> for j <= m from coords_il = <psi_l, Z_i>."""
        return coords @ self.omega[:, :m]


def as_pca(coords: np.ndarray, reference: np.ndarray | None = None, components: int | None = None) -> ASPCA:
    """Stages 2 and 3 of AS-PCA from coords_il = <psi_l, Z_i> (shape (n, rank)).

    With `components`, only the leading eigenpairs are computed. The bootstrap needs only the leading m.

    Eigenfunctions are unique up to sign. With a `reference` (the omega of another fit), each omega_j has a
    nonnegative inner product with the reference omega_j, which is <phi_j, phi_j_ref> because psi is orthonormal.
    Without a reference, the largest absolute entry of omega_j is positive.
    """
    centered = coords - coords.mean(axis=0)
    rank = centered.shape[1]
    subset = None if components is None else [rank - components, rank - 1]
    values, vectors = eigh(centered.T @ centered / len(centered), subset_by_index=subset)
    values, vectors = values[::-1], vectors[:, ::-1]
    if reference is None:
        signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])])
    else:
        k = reference.shape[1]
        signs = np.ones(vectors.shape[1])
        signs[:k] = np.where(np.einsum("lj,lj->j", vectors[:, :k], reference) < 0, -1.0, 1.0)
    return ASPCA(eigenvalues=np.clip(values, 0, None), omega=vectors * signs)


def choose_m(eigenvalues: np.ndarray, total_variance: float, tau: float = 0.95) -> int:
    """The smallest m with lambda_1 + ... + lambda_m > tau * P_n ||Z - Z_bar||^2 (paper section 2.5).

    The paper prints the bound as (1 - tau) with tau = 0.95. That rule gives m = 1 for its own designs, and the paper
    reports m = 6 and m = 2. So this function uses tau, the proportion of variance explained.
    """
    cumulative = np.cumsum(eigenvalues)
    return int(min(np.searchsorted(cumulative, tau * total_variance, side="right") + 1, len(eigenvalues)))


@dataclass(frozen=True)
class Diagnostic:
    delta: float
    statistic: float
    p_value: float


def projection_diagnostic(domain: Domain, surfaces: np.ndarray, coords: np.ndarray) -> Diagnostic:
    """The test of A2 (paper equations 1 and 2). A large statistic rejects "the basis captures Z"."""
    n = len(surfaces)
    centered = surfaces - surfaces.mean(axis=0)
    total = domain.area * np.einsum("ip,ip->i", centered, centered)
    captured = np.sum((coords - coords.mean(axis=0)) ** 2, axis=1)
    residual = total - captured
    delta = residual.mean()
    spread = np.mean((residual - delta) ** 2)
    statistic = np.sqrt(n) * delta / np.sqrt(spread + 1 / n)
    return Diagnostic(delta=float(delta), statistic=float(statistic), p_value=float(norm.sf(statistic)))


@dataclass(frozen=True)
class HSPCRFit:
    """theta = (alpha, beta_1..beta_d, gamma_1..gamma_m); gamma_j is the coefficient on <phi_j, Z>."""

    theta: np.ndarray
    pca: ASPCA
    d: int
    m: int

    @property
    def alpha(self) -> float:
        return float(self.theta[0])

    @property
    def beta(self) -> np.ndarray:
        return self.theta[1 : 1 + self.d]

    @property
    def gamma(self) -> np.ndarray:
        return self.theta[1 + self.d :]

    def gamma_function(self, psi: np.ndarray) -> np.ndarray:
        """gamma(.) = sum_j gamma_j phi_j on the pixels."""
        return psi @ (self.pca.omega[:, : self.m] @ self.gamma)


def design(controls: np.ndarray, scores: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(controls)), controls, scores])


def ols(regressors: np.ndarray, response: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(regressors, response, rcond=None)[0]


def ols_standard_errors(regressors: np.ndarray, response: np.ndarray) -> np.ndarray:
    """The classical OLS standard errors. They treat the regressors as observed without error."""
    theta = ols(regressors, response)
    resid = response - regressors @ theta
    sigma2 = resid @ resid / (len(response) - regressors.shape[1])
    return np.sqrt(sigma2 * np.diag(np.linalg.inv(regressors.T @ regressors)))


def fit_hspcr(controls: np.ndarray, coords: np.ndarray, response: np.ndarray, m: int,
              reference: np.ndarray | None = None) -> HSPCRFit:
    """HS-PCR with m components (paper equation 3)."""
    pca = as_pca(coords, reference, components=m)
    theta = ols(design(controls, pca.scores(coords, m)), response)
    return HSPCRFit(theta=theta, pca=pca, d=controls.shape[1], m=m)


def bootstrap(fit: HSPCRFit, controls: np.ndarray, coords: np.ndarray, response: np.ndarray, replicates: int,
              rng: np.random.Generator) -> np.ndarray:
    """theta from `replicates` nonparametric bootstrap samples. Shape (replicates, 1 + d + m).

    Each replicate estimates the eigenfunctions again and aligns their signs to the full-sample fit. m stays fixed,
    as in paper Theorem 16. The paper recommends Rademacher wild weights, but they have mean 0 and its assumption A5
    needs positive weights with mean 1. Multinomial weights satisfy A5.
    """
    # A resample's rows lie in the row space of the centered coords, so the bootstrap runs exactly in that space.
    centered = coords - coords.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    span = vt[singular > 1e-12 * singular[0]].T
    if fit.m > span.shape[1]:
        raise ValueError(f"m = {fit.m} exceeds the rank {span.shape[1]} of the centered data")
    reduced = coords @ span
    reference = span.T @ fit.pca.omega[:, : fit.m]
    n = len(response)
    draws = np.empty((replicates, len(fit.theta)))
    for b in range(replicates):
        idx = rng.integers(0, n, n)
        draws[b] = fit_hspcr(controls[idx], reduced[idx], response[idx], fit.m, reference).theta
    return draws


def percentile_interval(draws: np.ndarray, level: float = 0.95) -> np.ndarray:
    """The bootstrap percentile interval for each column. Shape (2, columns)."""
    tail = (1 - level) / 2
    return np.quantile(draws, [tail, 1 - tail], axis=0)
