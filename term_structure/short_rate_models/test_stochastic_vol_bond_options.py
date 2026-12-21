import numpy as np
import pytest

from term_structure.short_rate_models import bond_options
from term_structure.short_rate_models import stochastic_vol_bond_options as sv
from term_structure.short_rate_models.affine_one_factor import Vasicek

R0, EXPIRY, MATURITY = 0.04, 1.0, 5.0
TOY = Vasicek(0.3, 0.05, 0.01)
TOY_SOURCE = sv.SourceParameters(v3=-4e-8, v0_sigma=2e-4, v0_rate=1e-3, v1_sigma=-3e-4, v1_rate=2e-4)
EXERCISE_DATES = np.array([0.25, 0.5, 0.75, 1.0])


def fast_model(kappa: float) -> sv.FastVarianceVasicek:
    # Section 10.2.1 scaling: xi = nu sqrt(2 kappa), so the stationary law of v does not depend on kappa.
    return sv.FastVarianceVasicek(0.3, 0.05, kappa, 1e-4, 0.005 * np.sqrt(2 * kappa), -0.5)


def test_without_source_the_leading_price_is_the_vasicek_closed_form():
    for is_call, strike in ((True, 0.83), (False, 0.85)):
        grid = sv.option(TOY, sv.SourceParameters(), R0, EXPIRY, MATURITY, strike, is_call)

        assert grid.leading == pytest.approx(bond_options.forward_measure(TOY, R0, EXPIRY, MATURITY, strike, is_call), abs=1e-6)
        assert grid.correction == 0.0


def test_a_call_with_zero_strike_is_the_corrected_bond():
    grid = sv.option(TOY, TOY_SOURCE, R0, EXPIRY, MATURITY, 0.0)

    expected = sv.bond_correction(TOY, TOY_SOURCE, MATURITY) * float(TOY.bond_price(R0, MATURITY))
    assert grid.correction == pytest.approx(expected, rel=1e-4)
    assert grid.correction == pytest.approx(-1.8563e-3, rel=1e-3)


def test_bond_correction_is_the_sqrt_eps_term_of_the_exact_affine_bond():
    for kappa in (80.0, 320.0):
        model = fast_model(kappa)
        leading = model.leading_model()
        p0 = float(leading.bond_price(R0, 10.0))
        exact = float(model.bond_price(R0, model.theta, 10.0))

        first_order = sv.bond_correction(leading, model.source_parameters(), 10.0) * p0

        assert first_order == pytest.approx(exact - p0, rel=0.01)


def test_early_exercise_and_knock_out_order_the_leading_prices():
    european = sv.option(TOY, TOY_SOURCE, R0, EXPIRY, MATURITY, 0.83, is_call=False)
    bermudan = sv.option(TOY, TOY_SOURCE, R0, EXPIRY, MATURITY, 0.83, is_call=False, exercise_times=EXERCISE_DATES[:-1])
    american = sv.option(TOY, TOY_SOURCE, R0, EXPIRY, MATURITY, 0.83, is_call=False, american=True)
    far_barrier = sv.option(TOY, TOY_SOURCE, R0, EXPIRY, MATURITY, 0.83, knock_out_rate=0.12)
    call = sv.option(TOY, TOY_SOURCE, R0, EXPIRY, MATURITY, 0.83)

    assert european.leading < bermudan.leading < american.leading
    assert far_barrier.leading == pytest.approx(call.leading, rel=1e-4)
    # With these large source parameters, Q1 changes by up to 2.4e-3 (relative) between grids of 801, 1601 and
    # 3201 points, so the tolerance is 5e-3.
    assert far_barrier.correction == pytest.approx(call.correction, rel=5e-3)


def test_european_put_correction_predicts_the_fast_model_minus_vasicek():
    model = fast_model(80.0)
    leading = model.leading_model()
    paths = 50_000
    sv_paths, v_paths = sv.common_shock_paths(model, R0, [EXPIRY], 1 / 1600, paths, np.random.default_rng(2))
    strike = 0.82
    sv_bond = model.bond_price(sv_paths.rate[:, 0], sv_paths.variance[:, 0], MATURITY - EXPIRY)
    v_bond = leading.bond_price(v_paths.rate[:, 0], MATURITY - EXPIRY)
    difference = (sv_paths.discount[:, 0] * np.maximum(strike - sv_bond, 0.0)
                  - v_paths.discount[:, 0] * np.maximum(strike - v_bond, 0.0))
    error = difference.std() / np.sqrt(paths)

    correction = sv.option(leading, model.source_parameters(), R0, EXPIRY, MATURITY, strike, is_call=False).correction

    assert abs(difference.mean()) > 5 * error
    assert correction == pytest.approx(difference.mean(), abs=4 * error)


def test_bermudan_put_correction_predicts_the_fast_model_minus_vasicek():
    model = fast_model(80.0)
    leading = model.leading_model()
    strike, paths = 0.835, 50_000
    sv_paths, v_paths = sv.common_shock_paths(model, R0, EXERCISE_DATES, 1 / 1600, paths, np.random.default_rng(4))
    sv_exercise = [np.maximum(strike - model.bond_price(sv_paths.rate[:, j], sv_paths.variance[:, j], MATURITY - t), 0.0)
                   for j, t in enumerate(EXERCISE_DATES)]
    v_exercise = [np.maximum(strike - leading.bond_price(v_paths.rate[:, j], MATURITY - t), 0.0)
                  for j, t in enumerate(EXERCISE_DATES)]
    sv_states = [np.column_stack([(sv_paths.rate[:, j] - 0.05) / 0.01, (sv_paths.variance[:, j] - 1e-4) / 1e-4])
                 for j in range(EXERCISE_DATES.size)]
    v_states = [((v_paths.rate[:, j] - 0.05) / 0.01)[:, None] for j in range(EXERCISE_DATES.size)]
    sv_cash = sv.longstaff_schwartz(sv_states, sv_exercise, sv_paths.discount.T)
    v_cash = sv.longstaff_schwartz(v_states, v_exercise, v_paths.discount.T)
    difference = sv_cash - v_cash
    error = difference.std() / np.sqrt(paths)

    grid = sv.option(leading, model.source_parameters(), R0, EXPIRY, MATURITY, strike, is_call=False,
                     exercise_times=EXERCISE_DATES[:-1])

    assert v_cash.mean() == pytest.approx(grid.leading, rel=5e-3)
    assert grid.correction == pytest.approx(difference.mean(), abs=4 * error)
