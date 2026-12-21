import numpy as np
import pytest

from numerical_methods.lattice_methods.binomial_trees import (
    Contract,
    Market,
    Tree,
    bbsr,
    price,
    price_binomial,
    price_trinomial,
)
from numerical_methods.lattice_methods.spy_early_exercise import american_implied_vol, american_price
from qmcore import black_scholes as bs

MARKET = Market(spot=100.0, rate=0.05, dividend=0.02, vol=0.2)
EURO_CALL = Contract(105.0, 1.0, is_call=True, american=False)
AMER_PUT = Contract(105.0, 1.0, is_call=False, american=True)


def test_black_scholes_textbook_values_and_put_call_parity():
    call = float(bs.price(100, 100, 1.0, 0.05, 0.0, 0.2, True))
    put = float(bs.price(100, 100, 1.0, 0.05, 0.0, 0.2, False))

    assert call == pytest.approx(10.450584, abs=1e-6)
    assert put == pytest.approx(5.573526, abs=1e-6)
    assert call - put == pytest.approx(100 - 100 * np.exp(-0.05), abs=1e-12)


def test_black_scholes_implied_vol_returns_the_input_vol():
    target = float(bs.price(100, 90, 0.5, 0.03, 0.01, 0.37, False))

    assert bs.implied_vol(target, 100, 90, 0.5, 0.03, 0.01, False) == pytest.approx(0.37, abs=1e-10)


def test_leisen_reimer_is_more_accurate_than_crr_for_a_european_call():
    exact = float(bs.price(100, 105, 1.0, 0.05, 0.02, 0.2, True))

    lr_error = abs(price(Tree.LEISEN_REIMER, EURO_CALL, MARKET, 201) - exact)
    crr_error = abs(price(Tree.CRR, EURO_CALL, MARKET, 201) - exact)

    assert lr_error < 2e-5
    assert crr_error > 100 * lr_error


def test_crr_price_jumps_between_even_and_odd_step_counts():
    even = price(Tree.CRR, EURO_CALL, MARKET, 50)
    odd = price(Tree.CRR, EURO_CALL, MARKET, 51)

    assert abs(odd - even) > 0.03


@pytest.mark.parametrize("tree", list(Tree))
def test_every_tree_converges_to_black_scholes(tree):
    exact = float(bs.price(100, 105, 1.0, 0.05, 0.02, 0.2, True))

    assert price(tree, EURO_CALL, MARKET, 2001) == pytest.approx(exact, abs=1e-3)


def test_american_call_without_dividend_equals_the_european_call():
    market = Market(100.0, 0.05, 0.0, 0.2)
    american = price_binomial(Tree.CRR, Contract(105.0, 1.0, True, True), market, 300).price
    european = price_binomial(Tree.CRR, Contract(105.0, 1.0, True, False), market, 300).price

    assert american == pytest.approx(european, abs=1e-12)


def test_american_put_is_worth_more_than_the_european_put_and_the_exercise_value():
    american = price(Tree.LEISEN_REIMER, AMER_PUT, MARKET, 501)
    european = float(bs.price(100, 105, 1.0, 0.05, 0.02, 0.2, False))

    assert american > european + 0.1
    assert american > 105.0 - 100.0


def test_bbsr_matches_a_fine_leisen_reimer_tree_for_the_american_put():
    reference = price(Tree.LEISEN_REIMER, AMER_PUT, MARKET, 10001)

    assert bbsr(AMER_PUT, MARKET, 1000) == pytest.approx(reference, abs=1e-4)
    assert price_trinomial(AMER_PUT, MARKET, 2000) == pytest.approx(reference, abs=1e-3)


def test_put_exercise_boundary_is_below_the_strike_and_rises_toward_maturity():
    result = price_binomial(Tree.CRR, AMER_PUT, MARKET, 400)
    boundary = result.boundary_spots[~np.isnan(result.boundary_spots)]

    assert boundary.max() < 105.0
    assert boundary[-1] > boundary[0]


def test_american_implied_vol_returns_the_input_vol():
    target = american_price(100.0, 110.0, 0.25, 0.05, 0.0, 0.3, False)

    assert american_implied_vol(target, 100.0, 110.0, 0.25, 0.05, 0.0, False) == pytest.approx(0.3, abs=1e-6)
