import numpy as np
import pandas as pd
import pytest

from numerical_methods.fourier_methods.characteristic_functions import EXAMPLES, BlackScholes
from numerical_methods.fourier_methods.fourier_pricers import carr_madan, cos_method, lewis
from numerical_methods.fourier_methods.spy_smile_calibration import model_prices
from qmcore import black_scholes as bs

STRIKES = np.array([80.0, 100.0, 120.0])
ARGS = (100.0, STRIKES, 1.0, 0.03, 0.01)
PRICERS = [carr_madan, cos_method, lewis]


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_characteristic_function_is_one_at_zero_and_martingale_at_minus_i(name):
    values = EXAMPLES[name].cf(np.array([0.0, -1j]), 0.7)

    np.testing.assert_allclose(values, [1.0, 1.0], atol=1e-12)


def test_black_scholes_cumulants():
    c1, c2, c4 = BlackScholes(0.3).cumulants(2.0)

    assert c1 == pytest.approx(-0.09, abs=1e-8)
    assert c2 == pytest.approx(0.18, abs=1e-6)
    assert c4 == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("pricer", PRICERS)
def test_every_pricer_gives_black_scholes(pricer):
    prices = pricer(EXAMPLES["Black-Scholes"], *ARGS)

    np.testing.assert_allclose(prices, bs.price(100.0, STRIKES, 1.0, 0.03, 0.01, 0.2, True), atol=1e-6)


@pytest.mark.parametrize("pricer", PRICERS)
@pytest.mark.parametrize("name, expected", [
    ("Bates", [23.5788413, 9.8682731, 2.2046123]),  # QuantLib BatesEngine
    ("Variance Gamma", [21.697777, 6.1988543, 0.4912774]),  # QuantLib VarianceGammaEngine
])
def test_pricers_match_quantlib(pricer, name, expected):
    np.testing.assert_allclose(pricer(EXAMPLES[name], *ARGS), expected, atol=1e-6)


def test_cos_converges_for_cgmy():
    coarse = cos_method(EXAMPLES["CGMY"], *ARGS, terms=256)
    fine = cos_method(EXAMPLES["CGMY"], *ARGS, terms=4096)

    np.testing.assert_allclose(coarse, fine, atol=1e-8)
    np.testing.assert_allclose(lewis(EXAMPLES["CGMY"], *ARGS, nodes=512, u_max=200), fine, atol=1e-6)


def test_model_prices_give_puts_below_the_forward_and_calls_above():
    surface = pd.DataFrame({"expiry": ["a", "a", "b"], "spot": 100.0, "maturity": [0.5, 0.5, 1.0],
                            "dividend": [0.01, 0.01, 0.02], "strike": [90.0, 110.0, 95.0],
                            "is_call": [False, True, False]})

    prices = model_prices(BlackScholes(0.25), surface, 0.04)

    expected = [bs.price(100, 90, 0.5, 0.04, 0.01, 0.25, False), bs.price(100, 110, 0.5, 0.04, 0.01, 0.25, True),
                bs.price(100, 95, 1.0, 0.04, 0.02, 0.25, False)]
    np.testing.assert_allclose(prices, np.array(expected, dtype=float), atol=1e-8)
