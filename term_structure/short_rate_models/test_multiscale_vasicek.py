import numpy as np
import pytest
from scipy.integrate import quad

from term_structure.short_rate_models.affine_one_factor import Vasicek, fit_to_curve as fit_vasicek
from term_structure.short_rate_models.multiscale_vasicek import MultiscaleVasicek, fit_to_curve

MATURITIES = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30], dtype=float)
TRUE = MultiscaleVasicek(a=0.4, r_star=0.045, sigma_star=0.01, v0=4e-6, v1=-2e-5, v3=4e-5)


def test_zero_corrections_give_the_vasicek_bond_price():
    model = MultiscaleVasicek(a=0.3, r_star=0.04, sigma_star=0.01, v0=0.0, v1=0.0, v3=0.0)

    np.testing.assert_allclose(model.bond_price(0.03, MATURITIES), Vasicek(0.3, 0.04, 0.01).bond_price(0.03, MATURITIES),
                               rtol=1e-15)


def test_correction_is_the_integral_of_its_maturity_derivative():
    m = MultiscaleVasicek(a=0.4, r_star=0.045, sigma_star=0.01, v0=3e-4, v1=-2e-3, v3=5e-3)

    def derivative(s):
        b = (1 - np.exp(-m.a * s)) / m.a
        return -(s * m.v0 + s * b * m.v1 - b**3 * m.v3)

    for tau in (0.1, 1.0, 5.0, 30.0):
        assert float(m.correction(tau)) == pytest.approx(quad(derivative, 0.0, tau)[0], rel=1e-10, abs=1e-14)


def test_fit_recovers_a_curve_made_by_the_model():
    assert np.max(np.abs(TRUE.correction(MATURITIES))) < 0.05
    zeros = TRUE.zero_rate(0.03, MATURITIES)
    start_model, start_r0 = fit_vasicek(Vasicek, MATURITIES, zeros, 0.01, (0.3, 0.045, 0.03))

    model, r0 = fit_to_curve(MATURITIES, zeros, 0.01, (start_model.kappa, start_model.theta, start_r0))

    assert np.max(np.abs(model.zero_rate(r0, MATURITIES) - zeros)) < 1e-7  # 0.001 bp; Vasicek misses by 1.1 bp


def test_fit_keeps_the_correction_small_and_is_never_worse_than_vasicek():
    # A humped curve that Vasicek cannot fit, like the GSW curve of 2024-05-02.
    zeros = 0.045 + 0.008 * np.exp(-MATURITIES / 1.5) - 0.006 * (MATURITIES / 4) * np.exp(-MATURITIES / 4)
    start_model, start_r0 = fit_vasicek(Vasicek, MATURITIES, zeros, 0.007, (0.3, 0.045, 0.053))
    vasicek_rmse = np.sqrt(np.mean((-np.log(start_model.bond_price(start_r0, MATURITIES)) / MATURITIES - zeros)**2))

    model, r0 = fit_to_curve(MATURITIES, zeros, 0.007, (start_model.kappa, start_model.theta, start_r0),
                             max_correction=0.05)

    rmse = np.sqrt(np.mean((model.zero_rate(r0, MATURITIES) - zeros)**2))
    assert rmse <= vasicek_rmse
    assert np.max(np.abs(model.correction(MATURITIES))) < 0.05 + 1e-3
