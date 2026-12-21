import numpy as np
import pytest
import QuantLib as ql

from term_structure.short_rate_models import bond_options
from term_structure.short_rate_models.affine_one_factor import Vasicek

MODEL, R0, EXPIRY, MATURITY = Vasicek(kappa=0.3, theta=0.06, sigma=0.05), 0.04, 1.0, 5.0


@pytest.mark.parametrize("strike", [0.7, 0.78, 0.85])
@pytest.mark.parametrize("is_call", [True, False])
def test_forward_measure_matches_quantlib(strike, is_call):
    option = ql.Option.Call if is_call else ql.Option.Put
    reference = ql.Vasicek(R0, 0.3, 0.06, 0.05, 0.0).discountBondOption(option, strike, EXPIRY, MATURITY)

    price = bond_options.forward_measure(MODEL, R0, EXPIRY, MATURITY, strike, is_call)

    assert price == pytest.approx(reference, abs=1e-10)


@pytest.mark.parametrize("is_call", [True, False])
def test_pde_and_monte_carlo_agree_with_the_forward_measure(is_call):
    exact = bond_options.forward_measure(MODEL, R0, EXPIRY, MATURITY, 0.78, is_call)

    pde = bond_options.pde(MODEL, R0, EXPIRY, MATURITY, 0.78, is_call)
    mc, error = bond_options.monte_carlo(MODEL, R0, EXPIRY, MATURITY, 0.78, is_call, 200_000, np.random.default_rng(3))

    assert pde == pytest.approx(exact, abs=1e-5)
    assert abs(mc - exact) < 4 * error


def test_calls_and_puts_satisfy_put_call_parity():
    call = bond_options.forward_measure(MODEL, R0, EXPIRY, MATURITY, 0.78, True)
    put = bond_options.forward_measure(MODEL, R0, EXPIRY, MATURITY, 0.78, False)

    assert call - put == pytest.approx(MODEL.bond_price(R0, MATURITY) - 0.78 * MODEL.bond_price(R0, EXPIRY), abs=1e-12)
