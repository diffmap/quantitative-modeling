import numpy as np
import pytest
from scipy.integrate import solve_ivp

from term_structure.short_rate_models import pde_1d
from term_structure.short_rate_models.affine_one_factor import CIR
from term_structure.short_rate_models.multiscale_quadratic_cir import (
    QuadraticGaussian, cir_corrections, quadratic_corrections,
)

BUMP = 1e-4


def test_quadratic_closed_form_solves_the_riccati_equations():
    model = QuadraticGaussian(kappa=1.0, sigma=0.25)
    tau = np.linspace(0.0, 10.0, 41)

    path = solve_ivp(lambda _, y: [1 - 2 * y[0] - 2 * 0.0625 * y[0] ** 2, -0.0625 * y[0]], (0, 10), [0.0, 0.0],
                     t_eval=tau, rtol=1e-12, atol=1e-13).y

    np.testing.assert_allclose(model.b(tau), path[0], atol=1e-10)
    np.testing.assert_allclose(model.log_a(tau), path[1], atol=1e-10)


def test_quadratic_slow_d3_matches_figure_12_4():
    # Figure 12.4, bottom plot: D3 slow levels off at about -0.034 for kappa = V1 = V3 = 1, sigma = 0.25.
    corrections = quadratic_corrections(QuadraticGaussian(1.0, 0.25), v3=1.0, v1_tilde=1.0, tau=np.array([5.0]))

    assert corrections.d3_slow[-1] == pytest.approx(-0.034, abs=1e-3)


def quadratic_source(model: QuadraticGaussian, x, tau, v3, v1):
    """V3 d3P0/dx3 + V1 d2P0/(dx dsigma), the right side of du/dtau = generator u + source."""
    b = model.b(tau)
    fast = v3 * (12 * b**2 * x - 8 * b**3 * x**3) * model.bond_price(x, tau)
    up, down = QuadraticGaussian(model.kappa, model.sigma + BUMP), QuadraticGaussian(model.kappa, model.sigma - BUMP)
    slow = v1 * (-2 * up.b(tau) * x * up.bond_price(x, tau) + 2 * down.b(tau) * x * down.bond_price(x, tau)) / (2 * BUMP)
    return fast + slow


def test_quadratic_corrections_solve_the_source_problem():
    model, v3, v1, maturity = QuadraticGaussian(1.0, 0.25), 0.3, 0.2, 3.0
    x = np.linspace(-3.0, 3.0, 1201)

    u = pde_1d.solve(x, maturity, 1500, np.full_like(x, 0.5 * model.sigma**2), -model.kappa * x, x**2,
                     np.zeros_like(x), lambda t: quadratic_source(model, x, max(t, 1e-12), v3, v1))

    points = np.array([-0.5, 0.2, 0.6])
    expected = (quadratic_corrections(model, v3, v1, np.array([maturity])).factor(points)[:, 0] - 1) \
        * model.bond_price(points, maturity)
    np.testing.assert_allclose(np.interp(points, x, u), expected, atol=2e-5)


def cir_source(kappa, r_star, sigma, x, tau, v3, v1):
    """x V3 d3P0/dx3 + x V1 d2P0/(dx dsigma) for the CIR price P0 = A exp(-B x)."""
    def price(s, y):
        return CIR(kappa, r_star, s).bond_price(y, tau)

    b = -np.log(price(sigma, 1.0) / price(sigma, 0.0))
    fast = -x * v3 * b**3 * price(sigma, x)
    h = 1e-6
    cross = ((price(sigma + BUMP, x + h) - price(sigma + BUMP, x - h))
             - (price(sigma - BUMP, x + h) - price(sigma - BUMP, x - h))) / (4 * h * BUMP)
    return fast + x * v1 * cross


def test_cir_corrections_solve_the_source_problem():
    kappa, r_star, sigma, v3, v1, maturity = 1.0, 0.05, 0.2, 0.1, 0.1, 5.0
    x = np.linspace(0.0, 0.5, 801)

    u = pde_1d.solve(x, maturity, 2000, 0.5 * sigma**2 * x, kappa * (r_star - x), x, np.zeros_like(x),
                     lambda t: cir_source(kappa, r_star, sigma, x, max(t, 1e-12), v3, v1))

    points = np.array([0.02, 0.05, 0.1])
    expected = (cir_corrections(kappa, r_star, sigma, v3, v1, np.array([maturity])).factor(points)[:, 0] - 1) \
        * CIR(kappa, r_star, sigma).bond_price(points, maturity)
    np.testing.assert_allclose(np.interp(points, x, u), expected, rtol=1e-3)
