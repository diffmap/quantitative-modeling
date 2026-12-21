import numpy as np
import pytest

from numerical_methods.finite_differences.black_scholes_pde import AmericanSolver, gamma_profile, solve
from numerical_methods.finite_differences.heston_adi import ADIScheme, price_call
from numerical_methods.lattice_methods.binomial_trees import Contract, Market, Tree, price
from qmcore import black_scholes as bs
from qmcore import heston

MARKET = Market(100.0, 0.05, 0.02, 0.2)
EURO_CALL = Contract(105.0, 1.0, is_call=True, american=False)
AMER_PUT = Contract(105.0, 1.0, is_call=False, american=True)
HESTON = heston.HestonParams(v0=0.04, kappa=1.5, theta=0.04, sigma=0.3, rho=-0.9)


def test_lewis_formula_with_the_black_scholes_characteristic_function_gives_black_scholes():
    strikes = np.array([70.0, 100.0, 140.0])
    cf = heston.black_scholes_characteristic_function(heston.U_GRID - 0.5j, 0.5, 0.25)

    lewis = heston.lewis_call_price(100.0, strikes, 0.5, 0.03, 0.01, cf)

    np.testing.assert_allclose(lewis, bs.price(100.0, strikes, 0.5, 0.03, 0.01, 0.25, True), atol=1e-8)


def test_heston_fourier_price_matches_the_quantlib_value():
    # QuantLib AnalyticHestonEngine, flat rate 2.5%, no dividend, 1 year, strikes 80 / 100 / 120.
    prices = heston.price(100.0, [80.0, 100.0, 120.0], 1.0, 0.025, 0.0, HESTON)

    np.testing.assert_allclose(prices, [23.515721, 8.894869, 1.228323], atol=1e-6)


def test_lewis_formula_rejects_a_maturity_too_short_for_the_quadrature_range():
    with pytest.raises(ValueError, match="too short"):
        heston.price(100.0, 100.0, 1 / 365, 0.03, 0.0, HESTON)

    assert heston.price(100.0, 100.0, 5 / 365, 0.03, 0.0, HESTON)[0] > 0


def test_heston_put_call_parity():
    call = heston.price(100.0, 110.0, 0.5, 0.03, 0.01, HESTON, True)[0]
    put = heston.price(100.0, 110.0, 0.5, 0.03, 0.01, HESTON, False)[0]

    assert call - put == pytest.approx(100 * np.exp(-0.005) - 110 * np.exp(-0.015), abs=1e-10)


@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_theta_scheme_european_call_converges_to_black_scholes(theta):
    exact = float(bs.price(100, 105, 1.0, 0.05, 0.02, 0.2, True))

    result = solve(EURO_CALL, MARKET, 801, 800, theta=theta, rannacher_steps=2)

    assert result.price == pytest.approx(exact, abs=2e-3)
    assert result.delta == pytest.approx(float(bs.delta(100, 105, 1.0, 0.05, 0.02, 0.2, True)), abs=1e-4)
    assert result.gamma == pytest.approx(float(bs.gamma(100, 105, 1.0, 0.05, 0.02, 0.2)), abs=1e-5)


def test_explicit_scheme_blows_up_above_the_stability_limit():
    # dx = 10 * 0.2 / 200 = 0.01, so the limit is dt <= dx^2 / vol^2 = 0.0025: 400 steps.
    stable = solve(EURO_CALL, MARKET, 201, 500, theta=0.0).price
    unstable = solve(EURO_CALL, MARKET, 201, 300, theta=0.0).price

    assert stable == pytest.approx(float(bs.price(100, 105, 1.0, 0.05, 0.02, 0.2, True)), abs=5e-3)
    assert not abs(unstable) < 1e3


def test_rannacher_steps_remove_the_crank_nicolson_gamma_oscillation():
    contract = Contract(100.0, 0.25, is_call=True, american=False)
    market = Market(100.0, 0.05, 0.0, 0.2)
    plain = gamma_profile(solve(contract, market, 801, 20, theta=0.5))[1]
    damped = gamma_profile(solve(contract, market, 801, 20, theta=0.5, rannacher_steps=2))[1]

    assert plain.min() < -0.01
    assert damped.min() > -1e-4


def test_psor_and_penalty_give_the_same_american_put_price_as_a_fine_tree():
    reference = price(Tree.LEISEN_REIMER, AMER_PUT, MARKET, 10001)
    psor = solve(AMER_PUT, MARKET, 401, 200, rannacher_steps=2, american_solver=AmericanSolver.PSOR)
    penalty = solve(AMER_PUT, MARKET, 401, 200, rannacher_steps=2, american_solver=AmericanSolver.PENALTY)

    assert psor.price == pytest.approx(penalty.price, abs=1e-6)
    assert penalty.price == pytest.approx(reference, abs=2e-3)
    assert penalty.solver_iterations < psor.solver_iterations


@pytest.mark.parametrize("scheme", list(ADIScheme))
def test_every_adi_scheme_converges_to_the_fourier_price(scheme):
    exact = float(heston.price(100.0, 100.0, 1.0, 0.025, 0.0, HESTON)[0])

    assert price_call(100.0, 100.0, 1.0, 0.025, 0.0, HESTON, 201, 101, 100, scheme) == pytest.approx(exact, abs=3e-3)


def test_douglas_is_first_order_in_time_and_hundsdorfer_verwer_second_order_with_correlation():
    args = (100.0, 100.0, 1.0, 0.025, 0.0, HESTON, 61, 31)
    reference = price_call(*args, 2000, ADIScheme.HUNDSDORFER_VERWER, damping_steps=2)

    def order(scheme):
        coarse = abs(price_call(*args, 40, scheme, damping_steps=2) - reference)
        fine = abs(price_call(*args, 80, scheme, damping_steps=2) - reference)
        return np.log2(coarse / fine)

    assert order(ADIScheme.DOUGLAS) == pytest.approx(1.0, abs=0.3)
    assert order(ADIScheme.HUNDSDORFER_VERWER) > 1.6
