import numpy as np
import pandas as pd
import pytest

from derivatives_pricing.multiscale_volatility.perturbation import (
    GroupParameters, SkewTermStructure, fast_heston, from_skew, price, slow_heston, to_skew,
)
from derivatives_pricing.multiscale_volatility.skew_calibration import fit_fast_only, fit_slow_only, fit_two_factor
from qmcore import black_scholes, heston

SPOT, RATE, MATURITY = 100.0, 0.02, 1.0
STRIKES = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
# Figure 5.1 of the book: (a_eps, a_delta, b_delta, b*) = (-0.0791, -0.1183, 0.0141, 0.2328).
FIGURE_5_1 = SkewTermStructure(b_star=0.2328, b_delta=0.0141, a_eps=-0.0791, a_delta=-0.1183)


def implied_vols(prices) -> np.ndarray:
    return np.array([black_scholes.implied_vol(p, SPOT, k, MATURITY, RATE, 0.0, True) for p, k in zip(prices, STRIKES)])


def max_vol_error(h: heston.HestonParams, p: GroupParameters) -> tuple[float, float]:
    exact = implied_vols(heston.price(SPOT, STRIKES, MATURITY, RATE, 0.0, h))
    first_order = implied_vols(price(SPOT, STRIKES, MATURITY, RATE, 0.0, p, True))
    return float(np.max(np.abs(p.sigma_star - exact))), float(np.max(np.abs(first_order - exact)))


def test_fast_heston_correction_error_falls_like_one_over_kappa():
    # Section 10.2.1: kappa = 1/eps and sigma = nu sqrt(2 / eps), so V3 is of order sqrt(eps).
    errors = {}
    for kappa in (10.0, 40.0):
        h = heston.HestonParams(v0=0.04, kappa=kappa, theta=0.04, sigma=0.15 * np.sqrt(2 * kappa), rho=-0.5)
        errors[kappa] = max_vol_error(h, fast_heston(h))

    black_scholes_10, first_order_10 = errors[10.0]
    black_scholes_40, first_order_40 = errors[40.0]
    assert first_order_40 < 1e-3
    assert first_order_40 < black_scholes_40 / 5
    assert first_order_10 / first_order_40 == pytest.approx(4.0, rel=0.15)
    assert black_scholes_10 / black_scholes_40 == pytest.approx(2.0, rel=0.2)


def test_slow_heston_correction_error_falls_like_delta():
    # Section 10.2.3: kappa = delta and sigma = nu sqrt(2 delta). theta = v0 removes the drift of the variance.
    errors = {}
    for delta in (0.04, 0.01):
        h = heston.HestonParams(v0=0.04, kappa=delta, theta=0.04, sigma=0.2 * np.sqrt(2 * delta), rho=-0.5)
        errors[delta] = max_vol_error(h, slow_heston(h))

    assert errors[0.01][1] < 2e-4
    assert errors[0.04][1] / errors[0.01][1] == pytest.approx(4.0, rel=0.15)


def test_skew_formula_matches_the_implied_vol_of_the_first_order_price_near_the_money():
    h = heston.HestonParams(v0=0.04, kappa=160.0, theta=0.04, sigma=0.15 * np.sqrt(320.0), rho=-0.5)
    p = fast_heston(h)

    from_price = implied_vols(price(SPOT, STRIKES, MATURITY, RATE, 0.0, p, True))[1:4]
    from_formula = to_skew(p, RATE).implied_vol(SPOT, STRIKES[1:4], MATURITY)

    np.testing.assert_allclose(from_formula, from_price, atol=1e-5)


def test_zero_group_parameters_give_the_black_scholes_price():
    p = GroupParameters(sigma_star=0.2, v0=0.0, v1=0.0, v3=0.0)

    prices = price(SPOT, STRIKES, MATURITY, RATE, 0.01, p, False)

    np.testing.assert_allclose(prices, black_scholes.price(SPOT, STRIKES, MATURITY, RATE, 0.01, 0.2, False), rtol=1e-14)


def test_corrected_calls_and_puts_satisfy_put_call_parity():
    p = GroupParameters(sigma_star=0.2, v0=0.01, v1=-0.003, v3=-0.0004)

    calls = price(SPOT, STRIKES, MATURITY, RATE, 0.01, p, True)
    puts = price(SPOT, STRIKES, MATURITY, RATE, 0.01, p, False)

    np.testing.assert_allclose(calls - puts, SPOT * np.exp(-0.01) - STRIKES * np.exp(-RATE), atol=1e-12)


def test_calibration_formulas_invert_the_skew_formulas_to_first_order():
    p = from_skew(FIGURE_5_1, RATE)

    back = to_skew(p, RATE)

    assert p.sigma_star == pytest.approx(0.2328 - 0.0791 * (0.02 - 0.5 * 0.2328**2), abs=1e-12)
    assert p.v3 == pytest.approx(-0.0791 * 0.2328**3, abs=1e-12)
    for name in ("b_star", "b_delta", "a_eps", "a_delta"):
        assert getattr(back, name) == pytest.approx(getattr(FIGURE_5_1, name), abs=2e-3)


def synthetic_surface(model: SkewTermStructure) -> pd.DataFrame:
    rows = [{"spot": SPOT, "strike": k, "maturity": t} for t in (0.1, 0.25, 0.5, 1.0, 2.0)
            for k in np.linspace(80.0, 115.0, 8)]
    surface = pd.DataFrame(rows)
    surface["iv"] = model.implied_vol(surface.spot, surface.strike, surface.maturity)
    return surface


def test_two_factor_fit_recovers_the_parameters_of_an_exact_surface():
    fit = fit_two_factor(synthetic_surface(FIGURE_5_1))

    for name, value in (("b_star", 0.2328), ("b_delta", 0.0141), ("a_eps", -0.0791), ("a_delta", -0.1183)):
        assert getattr(fit.model, name) == pytest.approx(value, abs=1e-10)
    assert fit.rmse < 1e-12
    assert len(fit.per_expiry) == 5


def test_one_factor_fits_recover_their_own_special_cases():
    fast = SkewTermStructure(b_star=0.21, b_delta=0.0, a_eps=-0.08, a_delta=0.0)
    slow = SkewTermStructure(b_star=0.19, b_delta=0.02, a_eps=0.0, a_delta=-0.12)

    fast_fit = fit_fast_only(synthetic_surface(fast)).model
    slow_fit = fit_slow_only(synthetic_surface(slow)).model

    assert (fast_fit.b_star, fast_fit.a_eps) == pytest.approx((0.21, -0.08), abs=1e-10)
    assert (slow_fit.b_star, slow_fit.b_delta, slow_fit.a_delta) == pytest.approx((0.19, 0.02, -0.12), abs=1e-10)


def test_one_factor_fits_are_worse_than_the_two_factor_fit_on_a_two_factor_surface():
    surface = synthetic_surface(FIGURE_5_1)

    rmse = [f(surface).rmse for f in (fit_fast_only, fit_slow_only, fit_two_factor)]

    assert rmse[2] < 1e-12 < rmse[1] and 1e-12 < rmse[0]
