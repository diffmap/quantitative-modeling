import numpy as np
import pytest

from qmcore import black_scholes as bs
from qmcore.calibrate import calibrate

STRIKES = np.array([80.0, 90.0, 100.0, 110.0, 120.0])


def test_calibrate_recovers_the_volatility_of_black_scholes_prices():
    market = bs.price(100.0, STRIKES, 0.5, 0.03, 0.0, 0.27, True)
    vegas = bs.vega(100.0, STRIKES, 0.5, 0.03, 0.0, 0.27)

    result = calibrate(lambda x: bs.price(100.0, STRIKES, 0.5, 0.03, 0.0, x[0], True), market, vegas,
                       np.array([0.1]), np.array([0.01]), np.array([2.0]))

    assert result.parameters[0] == pytest.approx(0.27, abs=1e-8)
    assert result.vol_error_rmse < 1e-8


def test_calibrate_keeps_away_from_invalid_parameters():
    market = bs.price(100.0, STRIKES, 0.5, 0.03, 0.0, 0.2, True)
    vegas = bs.vega(100.0, STRIKES, 0.5, 0.03, 0.0, 0.2)

    def pricer(x):
        return None if x[0] > 0.5 else bs.price(100.0, STRIKES, 0.5, 0.03, 0.0, x[0], True)

    result = calibrate(pricer, market, vegas, np.array([0.3]), np.array([0.01]), np.array([2.0]))

    assert result.parameters[0] == pytest.approx(0.2, abs=1e-6)
