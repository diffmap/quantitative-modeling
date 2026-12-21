import numpy as np
import pytest

from econometrics.causal_inference.functional_regression.hspcr import (Domain, as_pca, bspline_basis, choose_m, fit_hspcr,
                                                      orthonormalize, projection_diagnostic)
from econometrics.causal_inference.functional_regression.simulation import surface_domain, true_modes

DOMAIN = surface_domain(grid=40)
PSI = orthonormalize(DOMAIN, bspline_basis(DOMAIN, knots_per_axis=4))


def polynomial_modes(domain: Domain) -> np.ndarray:
    """3 orthonormal cubic polynomials, which lie in the span of the cubic spline basis."""
    k, tau = domain.points.T
    modes = []
    for f in [np.ones_like(k), k, k * tau**2]:
        for g in modes:
            f = f - domain.inner(f, g) * g
        modes.append(f / np.sqrt(domain.inner(f, f)))
    return np.array(modes)


def exact_sample(modes: np.ndarray, eigenvalues: np.ndarray) -> np.ndarray:
    """2m surfaces +-sqrt(m lambda_j) phi_j. Their mean is 0 and their covariance is sum_j lambda_j phi_j phi_j'."""
    m = len(eigenvalues)
    rows = np.sqrt(m * eigenvalues)[:, None] * modes
    return np.vstack([rows, -rows])


def test_whitened_basis_is_orthonormal_on_the_domain():
    assert DOMAIN.inner(PSI.T, PSI.T) == pytest.approx(np.eye(PSI.shape[1]), abs=1e-9)


def test_as_pca_recovers_exact_eigenpairs_in_the_basis_span():
    modes = polynomial_modes(DOMAIN)
    surfaces = exact_sample(modes, np.array([3.0, 2.0, 0.5]))

    pca = as_pca(DOMAIN.inner(surfaces, PSI.T))
    phi = (PSI @ pca.omega[:, :3]).T

    assert pca.eigenvalues[:4] == pytest.approx([3.0, 2.0, 0.5, 0.0], abs=1e-9)
    assert np.abs(DOMAIN.inner(phi, modes)) == pytest.approx(np.eye(3), abs=1e-9)


def test_as_pca_with_the_pixel_basis_is_the_pixel_level_pca():
    rng = np.random.default_rng(1)
    small = Domain(points=DOMAIN.points[:60], area=DOMAIN.area)
    surfaces = rng.standard_normal((25, 60))

    psi = orthonormalize(small, np.eye(60))
    pca = as_pca(small.inner(surfaces, psi.T))
    centered = surfaces - surfaces.mean(axis=0)
    expected = np.sort(np.linalg.eigvalsh(small.area * centered.T @ centered / 25))[::-1]

    assert pca.eigenvalues[:24] == pytest.approx(expected[:24], rel=1e-9)


def test_diagnostic_measures_the_part_outside_the_basis():
    modes = polynomial_modes(DOMAIN)
    bump = true_modes(DOMAIN)[5]
    outside = bump - PSI @ DOMAIN.inner(PSI.T, bump)
    outside_norm2 = DOMAIN.inner(outside, outside)

    rng = np.random.default_rng(3)
    inside = rng.standard_normal((400, 3)) @ modes
    weights = rng.standard_normal(400)
    rough = inside + np.outer(weights, outside)
    clean = projection_diagnostic(DOMAIN, inside, DOMAIN.inner(inside, PSI.T))
    dirty = projection_diagnostic(DOMAIN, rough, DOMAIN.inner(rough, PSI.T))

    assert clean.delta == pytest.approx(0.0, abs=1e-9)
    assert dirty.delta == pytest.approx(np.var(weights) * outside_norm2, rel=1e-6)
    assert dirty.p_value < 1e-6


def test_choose_m_uses_the_proportion_of_variance_explained():
    eigenvalues = np.array([3.5, 3.0, 2.5, 2.0, 1.5, 1.0])
    assert choose_m(eigenvalues, 13.5, tau=0.95) == 6
    assert choose_m(eigenvalues, 13.5, tau=0.90) == 5
    assert choose_m(eigenvalues, 13.5, tau=0.20) == 1


def test_hspcr_recovers_the_parameters_without_noise():
    rng = np.random.default_rng(2)
    modes = polynomial_modes(DOMAIN)
    n = 300
    scores = rng.standard_normal((n, 3)) * np.sqrt([3.0, 2.0, 0.5])
    surfaces = 0.04 + scores @ modes
    controls = rng.standard_normal((n, 2))
    gamma = np.array([1.5, -1.0, 2.0])
    response = 1.0 + controls @ np.array([0.5, -2.0]) + DOMAIN.inner(surfaces, gamma @ modes)

    coords = DOMAIN.inner(surfaces, PSI.T)
    fit = fit_hspcr(controls, coords, response, m=3, reference=DOMAIN.inner(PSI.T, modes))

    assert fit.beta == pytest.approx([0.5, -2.0], abs=1e-8)
    estimated_phi = (PSI @ fit.pca.omega[:, :3]).T
    assert fit.gamma == pytest.approx(DOMAIN.inner(estimated_phi, gamma @ modes), abs=1e-8)
    assert fit.alpha == pytest.approx(1.0, abs=1e-8)
    error = fit.gamma_function(PSI) - gamma @ modes
    assert DOMAIN.inner(error, error) < 1e-8 * DOMAIN.inner(gamma @ modes, gamma @ modes)
