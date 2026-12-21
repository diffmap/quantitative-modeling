"""Synthetic implied-variance surfaces and the Monte Carlo study of HS-PCR.

The covariate Z_i is the implied-variance surface on day i, on the region of (log-moneyness k, maturity tau) where
options have quotes. That region is wider at long maturities, so it is not a rectangle. The surface has no natural
ordering of its points, which is the case that the paper addresses with a general Hilbert space.

The designs follow paper section 5.1, with closed-form eigenfunctions in place of the ADNI eigenimages:
  Z_i = mu + sum_j sqrt(lambda_j) U_ij phi_j,  U_i ~ N(0, I_7)
  X_i = A U_i + D e_i,  e_i ~ N(0, Omega(r)),  Omega_ll' = r^|l - l'|,  D = diag(sqrt(1 - sum_j A_lj^2))
  Y_i = alpha + beta' X_i + <gamma, Z_i> + eps_i,  alpha = 1,  beta = (1, 1, 1, 1),  eps_i ~ N(0, 1)
The 3 designs differ in lambda, gamma, and the loadings A of the controls on the surface:
  * independent: the paper design. lambda = (3.5, 3, 2.5, 2, 1.5, 1, 0), gamma = (1.5, 1, 2, 2.5, 1.5, 3, 0), A = 0.
  * confounded:  A_ll = 0.6 for l = 1..4. A regression of Y on X alone has omitted-variable bias.
  * hidden:      as confounded, plus a 7th mode with lambda_7 = 0.3 and gamma_7 = 3, and A_17 = 0.6. The 95% PVE
                 rule keeps 6 modes, so the confounding through mode 7 stays in beta_1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from econometrics.causal_inference.functional_regression.hspcr import (Domain, as_pca, bootstrap, choose_m, design,
                                                                       fit_hspcr, ols, ols_standard_errors,
                                                                       percentile_interval)

ALPHA = 1.0
BETA = np.ones(4)
MODE_NAMES = ["level", "term slope", "skew", "smile", "skew x term", "short-dated bump", "put wing"]


@dataclass(frozen=True)
class Design:
    name: str
    eigenvalues: np.ndarray
    gamma: np.ndarray
    loadings: np.ndarray

    @property
    def active(self) -> int:
        """The number of modes with lambda_j > 0."""
        return int(np.count_nonzero(self.eigenvalues))


def _loadings(entries: dict[tuple[int, int], float]) -> np.ndarray:
    a = np.zeros((4, 7))
    for index, value in entries.items():
        a[index] = value
    return a


_LAMBDA = np.array([3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.0])
_GAMMA = np.array([1.5, 1.0, 2.0, 2.5, 1.5, 3.0, 0.0])
_DIAGONAL = {(l, l): 0.6 for l in range(4)}
DESIGNS = {
    "independent": Design("independent", _LAMBDA, _GAMMA, _loadings({})),
    "confounded": Design("confounded", _LAMBDA, _GAMMA, _loadings(_DIAGONAL)),
    "hidden": Design("hidden", np.r_[_LAMBDA[:6], 0.3], np.r_[_GAMMA[:6], 3.0],
                     _loadings({**_DIAGONAL, (0, 6): 0.6})),
}


def surface_domain(grid: int = 64) -> Domain:
    """Pixels with -0.05 - 0.35 sqrt(tau) <= k <= 0.02 + 0.15 sqrt(tau), tau in [0.02, 1] years."""
    k, tau = np.meshgrid(np.linspace(-0.40, 0.20, grid), np.linspace(0.02, 1.0, grid), indexing="ij")
    inside = (k >= -0.05 - 0.35 * np.sqrt(tau)) & (k <= 0.02 + 0.15 * np.sqrt(tau))
    area = (0.60 / (grid - 1)) * (0.98 / (grid - 1))
    return Domain(points=np.column_stack([k[inside], tau[inside]]), area=area)


def true_modes(domain: Domain) -> np.ndarray:
    """7 orthonormal surface shapes (Gram-Schmidt on the domain, in MODE_NAMES order). Shape (7, P)."""
    k, tau = domain.points.T
    raw = [
        np.ones_like(k),
        np.exp(-tau / 0.25),
        k / np.sqrt(tau + 0.05),
        k**2 / (tau + 0.05),
        k * tau,
        np.exp(-((k + 0.05) ** 2 / 0.002 + (tau - 0.12) ** 2 / 0.004)),
        np.minimum(k, 0.0) ** 3 * np.exp(-tau / 0.4),
    ]
    modes: list[np.ndarray] = []
    for f in raw:
        for g in modes:
            f = f - domain.inner(f, g) * g
        modes.append(f / np.sqrt(domain.inner(f, f)))
    return np.array(modes)


def mean_surface(domain: Domain) -> np.ndarray:
    """A typical equity smile in implied variance: 0.04 + skew + curvature, flatter at long maturities."""
    k, tau = domain.points.T
    return 0.04 - 0.10 * k / np.sqrt(tau + 0.1) + 0.30 * k**2 / (tau + 0.1)


@dataclass(frozen=True)
class Sample:
    surfaces: np.ndarray
    controls: np.ndarray
    response: np.ndarray
    true_scores: np.ndarray
    """<phi_j, Z_i> for the active modes, not centered, so that an OLS on them has the intercept alpha."""


def simulate(domain: Domain, modes: np.ndarray, spec: Design, n: int, rng: np.random.Generator,
             r: float = 0.5) -> Sample:
    """One sample of size n from a design in the module docstring."""
    u = rng.standard_normal((n, len(spec.eigenvalues)))
    surfaces = mean_surface(domain) + (u * np.sqrt(spec.eigenvalues)) @ modes
    omega = r ** np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
    noise = rng.multivariate_normal(np.zeros(4), omega, size=n)
    controls = u @ spec.loadings.T + noise * np.sqrt(1 - np.sum(spec.loadings**2, axis=1))
    response = ALPHA + controls @ BETA + domain.inner(surfaces, spec.gamma @ modes) + rng.standard_normal(n)
    return Sample(surfaces, controls, response, domain.inner(surfaces, modes[: spec.active]))


def replicate(domain: Domain, modes: np.ndarray, psi: np.ndarray, spec: Design, n: int, m: int, seed: int,
              replicates: int = 199) -> dict[str, np.ndarray]:
    """One Monte Carlo replicate of HS-PCR with m components, and of 3 benchmarks.

    The target is the structural (alpha, beta, gamma_1..gamma_m). The signs of the estimated phi_j are aligned to the
    true phi_j before the comparison. The benchmarks are the classical OLS intervals on the same estimated scores,
    the oracle OLS on the true scores of all active modes, and the OLS of Y on X alone.
    """
    rng = np.random.default_rng(seed)
    sample = simulate(domain, modes, spec, n, rng)
    coords = domain.inner(sample.surfaces, psi.T)
    truth = np.r_[ALPHA, BETA, spec.gamma[:m]]

    fit = fit_hspcr(sample.controls, coords, sample.response, m, reference=domain.inner(psi.T, modes[:m]))
    draws = bootstrap(fit, sample.controls, coords, sample.response, replicates, rng)
    low, high = percentile_interval(draws)
    naive_se = ols_standard_errors(design(sample.controls, fit.pca.scores(coords, m)), sample.response)

    oracle_regressors = design(sample.controls, sample.true_scores)
    oracle = ols(oracle_regressors, sample.response)
    oracle_truth = np.r_[ALPHA, BETA, spec.gamma[: spec.active]]
    oracle_se = ols_standard_errors(oracle_regressors, sample.response)

    pca_all = as_pca(coords)
    total = domain.area * np.sum((sample.surfaces - sample.surfaces.mean(axis=0)) ** 2) / n
    return {
        "theta": fit.theta,
        "boot_cover": (low <= truth) & (truth <= high),
        "boot_se": draws.std(axis=0, ddof=1),
        "naive_cover": np.abs(fit.theta - truth) <= 1.96 * naive_se,
        "naive_se": naive_se,
        "oracle": oracle,
        "oracle_cover": np.abs(oracle - oracle_truth) <= 1.96 * oracle_se,
        "omitted_beta": ols(design(sample.controls, np.empty((n, 0))), sample.response)[1:],
        "eigenvalues": pca_all.eigenvalues[: spec.active + 1],
        "m_pve": np.array(choose_m(pca_all.eigenvalues, total)),
    }


def monte_carlo(domain: Domain, modes: np.ndarray, psi: np.ndarray, spec: Design, n: int, m: int, runs: int,
                seed: int = 0, jobs: int = -1) -> dict[str, np.ndarray]:
    """`runs` replicates in parallel, stacked along a first axis. Each worker uses 1 BLAS thread."""
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits

    def one(run: int) -> dict[str, np.ndarray]:
        with threadpool_limits(1):
            return replicate(domain, modes, psi, spec, n, m, seed + run)

    results = Parallel(n_jobs=jobs)(delayed(one)(run) for run in range(runs))
    return {key: np.array([r[key] for r in results]) for key in results[0]}


def surface_image(domain: Domain, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(k grid, tau grid, values on the full grid with NaN outside the domain), for plots."""
    k_axis, k_index = np.unique(domain.points[:, 0], return_inverse=True)
    tau_axis, tau_index = np.unique(domain.points[:, 1], return_inverse=True)
    image = np.full((len(tau_axis), len(k_axis)), np.nan)
    image[tau_index, k_index] = values
    return k_axis, tau_axis, image
