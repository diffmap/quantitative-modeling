import numpy as np
import pytest

from term_structure.short_rate_models.affine_one_factor import CIR, Vasicek
from term_structure.short_rate_models.bermudan_lsm import bermudan_swaption_lsm
from term_structure.short_rate_models.g2pp import G2PP
from term_structure.short_rate_models.hull_white import HullWhite, payment_schedule
from term_structure.short_rate_models.initial_curve import SvenssonCurve
from term_structure.short_rate_models.swaption_calibration import TRUE_G2PP, fit_g2pp, fit_hull_white, synthetic_matrix
from term_structure.short_rate_models.trinomial_tree import RateModel, ShortRateTree

# GSW parameters on 2024-05-02, so the tests need no data files.
CURVE = SvenssonCurve(0.01740158, 0.03721763, -0.00000188, 0.09060199, 2.559755, 16.177747)
HW = HullWhite(0.05, 0.012, CURVE)


def test_curve_forward_is_the_derivative_of_the_log_discount_factor():
    t, h = np.array([0.5, 3.0, 12.0, 25.0]), 1e-5
    numeric = -(np.log(CURVE.discount(t + h)) - np.log(CURVE.discount(t - h))) / (2 * h)

    np.testing.assert_allclose(CURVE.forward_rate(t), numeric, atol=1e-9)


def test_par_swap_rate_makes_the_swap_worth_zero():
    rate = CURVE.par_swap_rate(2.0, 7.0)
    times, accruals = payment_schedule(2.0, 7.0)

    assert rate * np.sum(accruals * CURVE.discount(times)) == pytest.approx(CURVE.discount(2.0) - CURVE.discount(7.0), abs=1e-14)


def test_vasicek_mle_recovers_the_parameters_of_a_simulated_path():
    truth = Vasicek(0.8, 0.04, 0.015)
    path = truth.simulate(0.02, 1 / 52, 52 * 200, 1, np.random.default_rng(0))[0]

    fit = Vasicek.fit_mle(path, 1 / 52)

    assert fit.kappa == pytest.approx(0.8, rel=0.2)
    assert fit.theta == pytest.approx(0.04, abs=0.003)
    assert fit.sigma == pytest.approx(0.015, rel=0.02)


def test_cir_exact_simulation_has_the_right_mean_and_the_mle_recovers_the_parameters():
    truth = CIR(0.8, 0.04, 0.1)
    paths = truth.simulate(0.02, 0.5, 4, 400_000, np.random.default_rng(1))
    path = truth.simulate(0.02, 1 / 52, 52 * 200, 1, np.random.default_rng(2))[0]

    fit = CIR.fit_mle(path, 1 / 52)

    assert paths[:, -1].mean() == pytest.approx(0.04 + (0.02 - 0.04) * np.exp(-0.8 * 2), abs=2e-4)
    assert paths.min() >= 0.0
    # The standard error of kappa over 200 years is about 0.09, and the estimate is biased down.
    assert fit.log_likelihood(path, 1 / 52) >= truth.log_likelihood(path, 1 / 52)
    assert fit.kappa == pytest.approx(0.8, abs=0.3)
    assert fit.sigma == pytest.approx(0.1, rel=0.02)


def test_affine_bond_prices_are_one_at_maturity_and_vasicek_matches_simulation():
    model = Vasicek(0.5, 0.04, 0.01)
    paths = model.simulate(0.03, 0.01, 300, 100_000, np.random.default_rng(3))
    integral = (0.5 * paths[:, 0] + paths[:, 1:-1].sum(axis=1) + 0.5 * paths[:, -1]) * 0.01

    assert CIR(0.5, 0.04, 0.1).bond_price(0.03, 0.0) == pytest.approx(1.0)
    assert np.exp(-integral).mean() == pytest.approx(float(model.bond_price(0.03, 3.0)), abs=3e-4)


def test_hull_white_fits_the_curve_and_satisfies_parities():
    strike = float(CURVE.discount(5.0) / CURVE.discount(2.0))
    call, put = HW.bond_option(2.0, 5.0, strike, True), HW.bond_option(2.0, 5.0, strike, False)
    rate = 0.045
    times, accruals = payment_schedule(2.0, 7.0)
    forward_swap = CURVE.discount(2.0) - CURVE.discount(7.0) - rate * np.sum(accruals * CURVE.discount(times))

    assert HW.bond_price(0.0, 7.0, 0.0) == pytest.approx(float(CURVE.discount(7.0)), abs=1e-14)
    assert call - put == pytest.approx(float(CURVE.discount(5.0) - strike * CURVE.discount(2.0)), abs=1e-14)
    assert HW.swaption(2.0, 7.0, rate, True) - HW.swaption(2.0, 7.0, rate, False) == pytest.approx(float(forward_swap), abs=1e-12)


def test_hull_white_simulation_reprices_the_curve():
    times = np.linspace(0.0, 6.0, 13)
    _, discount = HW.simulate(times, 200_000, np.random.default_rng(4))

    np.testing.assert_allclose(discount.mean(axis=0), CURVE.discount(times), atol=4e-4)


@pytest.mark.parametrize("model, sigma", [(RateModel.HULL_WHITE, 0.012), (RateModel.BLACK_KARASINSKI, 0.25)])
def test_tree_reprices_every_zero_coupon_bond(model, sigma):
    tree = ShortRateTree.build(model, 0.05, sigma, CURVE, 10.0, 24)

    for maturity in (0.5, 3.0, 10.0):
        assert tree.zero_coupon_bond(maturity) == pytest.approx(float(CURVE.discount(maturity)), abs=1e-12)
    if model is RateModel.BLACK_KARASINSKI:
        assert tree.rates.min() > 0.0


def test_tree_swaptions_match_jamshidian_and_bermudan_beats_every_european():
    rate = CURVE.par_swap_rate(1.0, 6.0)
    tree = ShortRateTree.build(RateModel.HULL_WHITE, 0.05, 0.012, CURVE, 6.0, 100)
    exercise = [1.0, 2.0, 3.0, 4.0, 5.0]

    assert tree.bermudan_swaption([1.0], 6.0, rate, True) == pytest.approx(HW.swaption(1.0, 6.0, rate, True), abs=2e-5)
    assert tree.bermudan_swaption(exercise, 6.0, rate, True) > max(HW.swaption(t, 6.0, rate, True) for t in exercise)


def test_lsm_bermudan_agrees_with_the_tree():
    rate = CURVE.par_swap_rate(1.0, 6.0)
    exercise = [1.0, 2.0, 3.0, 4.0, 5.0]
    tree = ShortRateTree.build(RateModel.HULL_WHITE, 0.05, 0.012, CURVE, 6.0, 100).bermudan_swaption(exercise, 6.0, rate, True)

    lsm = bermudan_swaption_lsm(HW, exercise, 6.0, rate, True, 100_000, seed=5)

    assert lsm.price == pytest.approx(tree, abs=4 * lsm.standard_error + 1e-4)


def test_callable_bond_is_worth_less_than_the_straight_bond():
    tree = ShortRateTree.build(RateModel.HULL_WHITE, 0.05, 0.012, CURVE, 10.0, 24)

    callable_price, straight = tree.callable_bond(10.0, 0.05, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])

    assert straight - callable_price > 0.01
    assert callable_price <= 1.0 + 0.05


def test_g2pp_swaption_matches_monte_carlo_and_parity():
    model = G2PP(curve=CURVE, **TRUE_G2PP)
    rate = CURVE.par_swap_rate(2.0, 7.0)
    rng = np.random.default_rng(6)
    paths, steps, dt = 100_000, 100, 0.02
    x, y, integral = np.zeros(paths), np.zeros(paths), np.zeros(paths)
    for _ in range(steps):
        z1 = rng.standard_normal(paths)
        z2 = model.rho * z1 + np.sqrt(1 - model.rho**2) * rng.standard_normal(paths)
        x_new = x - model.a * x * dt + model.sigma * np.sqrt(dt) * z1
        y_new = y - model.b * y * dt + model.eta * np.sqrt(dt) * z2
        integral += 0.5 * (x + y + x_new + y_new) * dt
        x, y = x_new, y_new
    discount = CURVE.discount(2.0) * np.exp(-0.5 * model.V(0.0, 2.0) - integral)
    times, accruals = payment_schedule(2.0, 7.0)
    cashflows = rate * accruals
    cashflows[-1] += 1.0
    fixed_leg = sum(cf * model.bond_price(2.0, t, x, y) for cf, t in zip(cashflows, times))
    payoff = discount * np.maximum(1.0 - fixed_leg, 0.0)

    price = model.swaption(2.0, 7.0, rate, True)

    assert price == pytest.approx(payoff.mean(), abs=4 * payoff.std() / np.sqrt(paths) + 5e-5)
    assert price - model.swaption(2.0, 7.0, rate, False) == pytest.approx(0.0, abs=1e-10)


def test_g2pp_recovers_the_synthetic_matrix_and_hull_white_does_not():
    matrix = synthetic_matrix(CURVE)
    _, hull_white = fit_hull_white(CURVE, matrix)
    g2pp, g2pp_result = fit_g2pp(CURVE, matrix)

    assert g2pp_result.vol_error_rmse < 0.6e-4
    assert hull_white.vol_error_rmse > 2 * g2pp_result.vol_error_rmse
    assert g2pp.rho == pytest.approx(TRUE_G2PP["rho"], abs=0.1)


def test_hull_white_bond_option_matches_quantlib_on_a_flat_curve():
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(2, 5, 2024)
    ql.Settings.instance().evaluationDate = today
    flat = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.04, ql.Actual365Fixed(), ql.Continuous))
    reference = ql.HullWhite(flat, 0.08, 0.011)
    model = HullWhite(0.08, 0.011, SvenssonCurve(0.04, 0.0, 0.0, 0.0, 1.0, 10.0))

    for strike in (0.85, 0.89, 0.93):
        for is_call, kind in ((True, ql.Option.Call), (False, ql.Option.Put)):
            expected = reference.discountBondOption(kind, strike, 2.0, 5.0)
            assert model.bond_option(2.0, 5.0, strike, is_call) == pytest.approx(expected, abs=1e-12)
