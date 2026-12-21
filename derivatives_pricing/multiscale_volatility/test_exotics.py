import numpy as np
import pytest

from derivatives_pricing.exotic_options import analytic
from derivatives_pricing.multiscale_volatility import exotics
from derivatives_pricing.multiscale_volatility.perturbation import GroupParameters, fast_heston, price
from qmcore import black_scholes, heston

SPOT, STRIKE, MATURITY, RATE, DIVIDEND = 100.0, 105.0, 0.75, 0.03, 0.01
GROUP = GroupParameters(sigma_star=0.2, v0=0.004, v1=-0.003, v3=-0.002)


def call(x):
    return np.maximum(x - STRIKE, 0.0)


def test_binary_call_is_minus_the_strike_derivative_of_the_first_order_call():
    bump = 1e-3
    up = price(SPOT, STRIKE + bump, MATURITY, RATE, DIVIDEND, GROUP, True)
    down = price(SPOT, STRIKE - bump, MATURITY, RATE, DIVIDEND, GROUP, True)

    binary = exotics.binary_call(SPOT, STRIKE, MATURITY, RATE, DIVIDEND, GROUP)

    assert binary.price == pytest.approx(-(up - down) / (2 * bump), rel=1e-7)
    assert binary.leading == pytest.approx(0.380434, abs=1e-6)


def test_source_problem_on_the_grid_gives_the_european_first_order_price():
    grid = exotics.log_price_pde(SPOT, call, MATURITY, RATE, DIVIDEND, GROUP)

    leading = black_scholes.price(SPOT, STRIKE, MATURITY, RATE, DIVIDEND, GROUP.sigma_star, True)
    correction = price(SPOT, STRIKE, MATURITY, RATE, DIVIDEND, GROUP, True) - leading
    assert grid.leading == pytest.approx(leading, rel=1e-4)
    assert grid.correction == pytest.approx(correction, rel=1e-3)


def test_barrier_leading_price_is_the_closed_form_and_a_far_barrier_changes_nothing():
    near = exotics.down_and_out_call(SPOT, STRIKE, 90.0, MATURITY, RATE, DIVIDEND, GROUP)
    far = exotics.down_and_out_call(SPOT, STRIKE, 50.0, MATURITY, RATE, DIVIDEND, GROUP)
    european = exotics.log_price_pde(SPOT, call, MATURITY, RATE, DIVIDEND, GROUP)

    closed_form = analytic.down_and_out_call(SPOT, STRIKE, 90.0, MATURITY, RATE, DIVIDEND, GROUP.sigma_star)
    assert near.leading == pytest.approx(closed_form, rel=1e-4)
    assert far.leading == pytest.approx(european.leading, rel=1e-4)
    assert far.correction == pytest.approx(european.correction, rel=1e-3)
    assert abs(near.correction - european.correction) > 0.02


def test_average_strike_leading_price_matches_black_scholes_monte_carlo():
    group = GroupParameters(0.2, 0.0, 0.0, 0.0)
    fake = heston.HestonParams(0.04, 1.0, 0.04, 1e-8, 0.0)
    _, paths = exotics.common_shock_paths(fake, 0.2, SPOT, RATE, MATURITY, 250, 100_000, np.random.default_rng(1))
    payoff = np.exp(-RATE * MATURITY) * np.maximum(paths.terminal - paths.average, 0.0)

    pde = exotics.average_strike_call(SPOT, MATURITY, RATE, 0.0, group)

    assert pde.correction == 0.0
    assert pde.leading == pytest.approx(payoff.mean(), abs=4 * payoff.std() / np.sqrt(payoff.size))


def test_barrier_correction_predicts_the_fast_heston_minus_black_scholes_price():
    # Section 10.2.1 scaling at kappa = 80. Common shocks make the Monte Carlo difference precise.
    h = heston.HestonParams(0.04, 80.0, 0.04, 0.15 * np.sqrt(160.0), -0.5)
    group = fast_heston(h)
    strike, barrier, maturity, rate = 110.0, 90.0, 0.5, 0.02
    steps = 1000
    shifted = analytic.bgk_barrier(barrier, group.sigma_star, maturity / steps, down=False)
    paths = exotics.common_shock_paths(h, group.sigma_star, SPOT, rate, maturity, steps, 40_000, np.random.default_rng(3))
    payoffs = [np.where(p.minimum > shifted, np.maximum(p.terminal - strike, 0.0), 0.0) for p in paths]
    difference = np.exp(-rate * maturity) * (payoffs[0] - payoffs[1])
    error = difference.std() / np.sqrt(difference.size)

    correction = exotics.down_and_out_call(SPOT, strike, barrier, maturity, rate, 0.0, group).correction

    assert abs(difference.mean()) > 5 * error
    assert correction == pytest.approx(difference.mean(), abs=4 * error)


def quantlib_american_put_difference(h: heston.HestonParams, strike, maturity_days, rate) -> float:
    """QuantLib finite-difference American put: Heston price minus Black-Scholes price at sqrt(theta)."""
    import QuantLib as ql

    today = ql.Date(2, 1, 2024)
    ql.Settings.instance().evaluationDate = today
    day_count = ql.Actual365Fixed()
    rates = ql.YieldTermStructureHandle(ql.FlatForward(today, rate, day_count))
    dividends = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, day_count))
    spot = ql.QuoteHandle(ql.SimpleQuote(SPOT))

    def put(engine):
        option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, strike),
                                  ql.AmericanExercise(today, today + maturity_days))
        option.setPricingEngine(engine)
        return option.NPV()

    process = ql.HestonProcess(rates, dividends, spot, h.v0, h.kappa, h.theta, h.sigma, h.rho)
    volatility = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), np.sqrt(h.theta), day_count))
    black = ql.BlackScholesMertonProcess(spot, dividends, rates, volatility)
    return put(ql.FdHestonVanillaEngine(ql.HestonModel(process), 400, 400, 100)) - put(ql.FdBlackScholesVanillaEngine(black, 800, 800))


def test_american_put_correction_is_the_sqrt_eps_term_of_fast_heston():
    # Heston - Black-Scholes = a / sqrt(kappa) + b / kappa + ...; P1 sqrt(kappa) must equal a.
    strike, rate = 100.0, 0.05
    kappas = np.array([80.0, 320.0])
    differences, corrections = [], []
    for kappa in kappas:
        h = heston.HestonParams(0.04, kappa, 0.04, 0.15 * np.sqrt(2 * kappa), -0.5)
        differences.append(quantlib_american_put_difference(h, strike, 365, rate))
        corrections.append(exotics.american_put(SPOT, strike, 1.0, rate, 0.0, fast_heston(h)).correction)

    a, _ = np.linalg.solve(np.c_[kappas**-0.5, 1 / kappas], differences)

    assert a == pytest.approx(corrections[0] * np.sqrt(80.0), rel=0.1)
    assert corrections[1] * np.sqrt(320.0) == pytest.approx(corrections[0] * np.sqrt(80.0), rel=1e-3)


def test_american_put_leading_price_matches_quantlib():
    import QuantLib as ql

    today = ql.Date(2, 1, 2024)
    ql.Settings.instance().evaluationDate = today
    day_count = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(SPOT)), ql.YieldTermStructureHandle(ql.FlatForward(today, DIVIDEND, day_count)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, RATE, day_count)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), 0.2, day_count)))
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, STRIKE), ql.AmericanExercise(today, today + 365))
    option.setPricingEngine(ql.FdBlackScholesVanillaEngine(process, 1000, 1000))

    grid = exotics.american_put(SPOT, STRIKE, 1.0, RATE, DIVIDEND, GroupParameters(0.2, 0.0, 0.0, 0.0))

    assert grid.leading == pytest.approx(option.NPV(), abs=1e-3)
    assert grid.correction == 0.0


def test_book_decomposition_agrees_with_the_grid_for_the_barrier():
    slow = GroupParameters(sigma_star=0.2, v0=0.004, v1=-0.003, v3=0.0)
    book = exotics.down_and_out_call_book(SPOT, STRIKE, 90.0, MATURITY, RATE, slow)
    grid = exotics.down_and_out_call(SPOT, STRIKE, 90.0, MATURITY, RATE, 0.0, slow)
    assert book.correction == pytest.approx(grid.correction, abs=1e-5)

    # The V3 term: the grid error is of first order in the grid step near the barrier, so compare with the
    # Richardson extrapolation 2 P1(fine) - P1(coarse).
    fast = GroupParameters(sigma_star=0.2, v0=0.0, v1=0.0, v3=-0.002)
    coarse = exotics.down_and_out_call(SPOT, 100.0, 95.0, 1.0, RATE, 0.0, fast, points=801, steps=400).correction
    fine = exotics.down_and_out_call(SPOT, 100.0, 95.0, 1.0, RATE, 0.0, fast, points=1601, steps=800).correction
    book = exotics.down_and_out_call_book(SPOT, 100.0, 95.0, 1.0, RATE, fast).correction
    assert book == pytest.approx(2 * fine - coarse, rel=3e-4)
    assert abs(book - coarse) > 1e-3
