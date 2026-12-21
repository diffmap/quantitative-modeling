import math

import pytest
import torch
from scipy.interpolate import CubicSpline

from term_structure.curve_construction.curve_fitting import (
    Interpolation,
    ParInstruments,
    ZeroCurve,
    bond_pv,
    cashflow_schedule,
    fit_par_curve,
    par_yield,
    quote_sensitivity,
    treasury_instruments,
)

METHODS = list(Interpolation)
TIMES = torch.tensor([0.25, 1.0, 2.0, 5.0, 10.0, 30.0], dtype=torch.float64)
ZEROS = torch.tensor([0.040, 0.042, 0.039, 0.041, 0.045, 0.047], dtype=torch.float64)

TREASURY_2024_12_31 = {
    "1 Mo": 4.40, "2 Mo": 4.39, "3 Mo": 4.37, "4 Mo": 4.32, "6 Mo": 4.24, "1 Yr": 4.16,
    "2 Yr": 4.25, "3 Yr": 4.27, "5 Yr": 4.38, "7 Yr": 4.48, "10 Yr": 4.58, "20 Yr": 4.86,
    "30 Yr": 4.78, "1.5 Month": float("nan"),
}


@pytest.mark.parametrize("method", METHODS)
def test_flat_curve_discounts_at_the_flat_rate_inside_and_outside_the_nodes(method):
    curve = ZeroCurve(TIMES, torch.full_like(TIMES, 0.03), method)
    t = [0.1, 0.25, 3.0, 30.0, 40.0]

    expected = [math.exp(-0.03 * x) for x in t]
    assert curve.discount(t).tolist() == pytest.approx(expected, abs=1e-14)
    assert curve.forward_rate(t).tolist() == pytest.approx([0.03] * 5, abs=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_reproduces_the_node_zero_rates(method):
    curve = ZeroCurve(TIMES, ZEROS, method)

    assert curve.zero_rate(TIMES).tolist() == pytest.approx(ZEROS.tolist(), abs=1e-14)


def test_cubic_zero_matches_scipy_natural_spline():
    curve = ZeroCurve(TIMES, ZEROS, Interpolation.CUBIC_ZERO)
    grid = torch.linspace(0.25, 30.0, 50, dtype=torch.float64)

    reference = CubicSpline(TIMES.numpy(), ZEROS.numpy(), bc_type="natural")(grid.numpy())
    assert curve.zero_rate(grid).tolist() == pytest.approx(reference.tolist(), abs=1e-14)


def test_log_linear_discount_has_constant_forward_equal_to_the_discrete_forward():
    times = torch.tensor([1.0, 2.0], dtype=torch.float64)
    curve = ZeroCurve(times, torch.tensor([0.02, 0.03], dtype=torch.float64),
                      Interpolation.LOG_LINEAR_DISCOUNT)

    assert curve.forward_rate([1.2, 1.5, 1.9]).tolist() == pytest.approx([0.04] * 3, abs=1e-13)
    assert curve.forward_rate([0.5]).tolist() == pytest.approx([0.02], abs=1e-13)


def test_monotone_convex_forward_is_continuous_at_the_nodes():
    curve = ZeroCurve(TIMES, ZEROS, Interpolation.MONOTONE_CONVEX)
    eps = 1e-7

    left = curve.forward_rate(TIMES - eps)
    right = curve.forward_rate(TIMES + eps)
    assert (left - right).abs().max().item() < 1e-6


def test_monotone_convex_is_local_but_the_cubic_spline_is_not():
    bumped = ZEROS.clone()
    bumped[2] += 1e-4
    far_points = [0.1, 20.0, 25.0, 40.0]

    def forward_change(method):
        before = ZeroCurve(TIMES, ZEROS, method).forward_rate(far_points)
        after = ZeroCurve(TIMES, bumped, method).forward_rate(far_points)
        return (after - before).abs().max().item()

    assert forward_change(Interpolation.MONOTONE_CONVEX) < 1e-15
    assert forward_change(Interpolation.CUBIC_ZERO) > 1e-7


def test_cashflow_schedule_has_a_short_first_period():
    times, accruals = cashflow_schedule(1.25)

    assert times.tolist() == pytest.approx([0.25, 0.75, 1.25])
    assert accruals.tolist() == pytest.approx([0.25, 0.5, 0.5])


def test_par_bond_on_a_flat_curve_prices_at_par():
    rate = 0.05
    curve = ZeroCurve(TIMES, torch.full_like(TIMES, rate), Interpolation.LINEAR_ZERO)
    par_coupon = 2.0 * (math.exp(rate / 2.0) - 1.0)

    assert bond_pv(curve, 10.0, par_coupon).item() == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_fitted_treasury_curve_reprices_every_instrument(method):
    instruments = treasury_instruments(TREASURY_2024_12_31)

    curve = fit_par_curve(instruments, method)

    assert instruments.maturities.numel() == 13
    assert instruments.residuals(curve.zeros, method).abs().max().item() < 1e-10
    for maturity, quote in zip(instruments.maturities.tolist(), instruments.quotes.tolist()):
        assert bond_pv(curve, maturity, quote).item() == pytest.approx(1.0, abs=1e-10)


def test_monotone_convex_fit_converges_when_the_short_end_is_flat():
    flat_front_2020_12_11 = {
        "1 Mo": 0.08, "2 Mo": 0.08, "3 Mo": 0.08, "6 Mo": 0.08, "1 Yr": 0.10, "2 Yr": 0.11,
        "3 Yr": 0.18, "5 Yr": 0.37, "7 Yr": 0.63, "10 Yr": 0.90, "20 Yr": 1.42, "30 Yr": 1.63,
    }
    instruments = treasury_instruments(flat_front_2020_12_11)

    curve = fit_par_curve(instruments, Interpolation.MONOTONE_CONVEX)

    residuals = instruments.residuals(curve.zeros, Interpolation.MONOTONE_CONVEX)
    assert residuals.abs().max().item() < 1e-10


@pytest.mark.parametrize("method", METHODS)
def test_par_yield_of_the_fitted_curve_returns_the_input_quotes(method):
    instruments = treasury_instruments(TREASURY_2024_12_31)
    curve = fit_par_curve(instruments, method)

    model = [par_yield(curve, m).item() for m in instruments.maturities.tolist()]
    assert model == pytest.approx(instruments.quotes.tolist(), abs=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_key_rate_dv01_of_an_input_bond_loads_only_on_its_own_quote(method):
    instruments = treasury_instruments(TREASURY_2024_12_31)
    curve = fit_par_curve(instruments, method)
    ten_year = instruments.maturities.tolist().index(10.0)
    coupon = instruments.quotes[ten_year].item()

    dv01 = quote_sensitivity(curve, instruments, lambda c: bond_pv(c, 10.0, coupon))

    times, accruals = cashflow_schedule(10.0)
    annuity = (accruals * curve.discount(times)).sum().item()
    expected = [0.0] * instruments.maturities.numel()
    expected[ten_year] = -annuity * 1e-4
    assert dv01.tolist() == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_autodiff_quote_risk_matches_a_bump_and_refit(method):
    instruments = treasury_instruments(TREASURY_2024_12_31)
    curve = fit_par_curve(instruments, method)
    value = lambda c: bond_pv(c, 8.5, 0.045)  # noqa: E731

    dv01 = quote_sensitivity(curve, instruments, value)

    seven_year = instruments.maturities.tolist().index(7.0)
    step = 1e-7
    quotes = instruments.quotes.clone()
    quotes[seven_year] += step
    bumped = fit_par_curve(ParInstruments.from_par_yields(instruments.maturities, quotes), method)
    finite_difference = (value(bumped) - value(curve)).item() / step * 1e-4
    assert dv01[seven_year].item() == pytest.approx(finite_difference, rel=1e-5)
