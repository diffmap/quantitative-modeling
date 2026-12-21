import numpy as np
import pandas as pd
import pytest

from derivatives_pricing.volatility_surface.heston_calibration import (
    fit_differential_evolution, fit_levenberg_marquardt, heston_prices,
)
from derivatives_pricing.volatility_surface.local_vol import LocalVolGrid, implied_vols_from_paths, simulate
from derivatives_pricing.volatility_surface.market_data import parity_forward, thin
from derivatives_pricing.volatility_surface.svi import (
    CHECK_GRID, SSVI, RawSVI, SliceSurface, fit_raw_svi, fit_slices, fit_ssvi, normalized_call, normalized_density,
)
from numerical_methods.fourier_methods.characteristic_functions import Heston
from qmcore import black_scholes

# Vogt's slice (Gatheral and Jacquier, 2014, example 3.1): a good fit to real data with butterfly arbitrage.
VOGT = RawSVI(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)


def slice_frame(svi: RawSVI, maturity: float, ks: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"maturity": maturity, "k": ks, "iv": np.sqrt(svi.w(ks) / maturity), "w": svi.w(ks)})


def test_parity_forward_recovers_the_forward_of_a_black_scholes_chain():
    spot, maturity, rate, dividend = 640.0, 0.5, 0.04, 0.012
    strikes = np.arange(600.0, 681.0, 5.0)
    rows = [{"strike": k, "is_call": c, "spot": spot, "maturity": maturity,
             "mid": black_scholes.price(spot, k, maturity, rate, dividend, 0.18, c)} for k in strikes for c in (True, False)]

    forward = parity_forward(pd.DataFrame(rows), rate)

    assert forward == pytest.approx(spot * np.exp((rate - dividend) * maturity), abs=1e-9)


def test_thin_keeps_the_ends_and_spreads_the_quotes_evenly():
    k = np.concatenate([np.linspace(-0.5, -0.1, 5), np.linspace(-0.1, 0.2, 200)])

    kept = thin(k, 10)

    assert kept.size <= 10
    assert k[kept].min() == k.min() and k[kept].max() == k.max()
    assert (k[kept] < -0.1).sum() >= 3
    assert np.array_equal(thin(k[:7], 10), np.arange(7))


def test_density_formula_matches_the_second_derivative_of_the_call_price():
    k, h = np.linspace(-0.6, 0.4, 11), 1e-4
    x = np.exp(k)
    w = VOGT.w

    def call_in_x(xx):
        return normalized_call(np.log(xx), w(np.log(xx)))

    numeric = (call_in_x(x + h) - 2 * call_in_x(x) + call_in_x(x - h)) / h**2

    np.testing.assert_allclose(normalized_density(k, w(k), VOGT.g(k)), numeric, atol=1e-5)


def test_vogt_slice_has_butterfly_arbitrage_and_the_penalized_fit_removes_it():
    data = slice_frame(VOGT, 1.0, np.linspace(-1.0, 1.0, 41))

    plain = fit_raw_svi(data.k.to_numpy(), data.iv.to_numpy(), 1.0)
    penalized = fit_slices(data, penalize=True).slices[0]

    assert VOGT.g(CHECK_GRID).min() < -0.03
    assert plain.g(CHECK_GRID).min() < -0.02
    assert penalized.g(CHECK_GRID).min() > -1e-6
    assert np.sqrt(np.mean((np.sqrt(penalized.w(data.k) / 1.0) - data.iv) ** 2)) < 0.01


def test_ssvi_slice_is_a_raw_svi_and_the_fit_obeys_the_no_arbitrage_conditions():
    truth = SSVI(-0.7, 1.2, 0.4, np.array([0.1, 0.5, 1.0, 2.0]), np.array([0.004, 0.017, 0.032, 0.06]))
    ks = np.linspace(-0.6, 0.3, 19)
    data = pd.concat([slice_frame(truth.slice(t), t, ks) for t in truth.maturities], ignore_index=True)

    fit = fit_ssvi(data)

    assert np.abs(truth.slice(0.5).w(ks) - truth.w(ks, 0.5)).max() < 1e-15
    assert fit.rho == pytest.approx(-0.7, abs=1e-3)
    assert fit.eta * (1 + abs(fit.rho)) <= 2 + 1e-12
    assert np.all(np.diff(fit.thetas) > 0)
    assert min(fit.g(CHECK_GRID, t).min() for t in truth.maturities) > 0


def test_slice_surface_reprices_its_slices_and_has_positive_local_variance():
    surface = SliceSurface(np.array([0.25, 1.0]), (RawSVI(0.004, 0.02, -0.7, 0.05, 0.1), RawSVI(0.02, 0.07, -0.6, 0.08, 0.2)))
    ks = np.linspace(-1.0, 0.5, 31)

    assert np.abs(surface.w(ks, 1.0) - surface.slices[1].w(ks)).max() < 1e-9
    assert all(surface.local_variance(ks, t).min() > 0 for t in (0.1, 0.25, 0.5, 0.99))


def test_local_volatility_monte_carlo_reprices_the_surface():
    surface = SliceSurface(np.array([0.25, 1.0]), (RawSVI(0.004, 0.02, -0.7, 0.05, 0.1), RawSVI(0.02, 0.07, -0.6, 0.08, 0.2)))
    grid = LocalVolGrid.build(surface, 1.0, 300, (0.25, 0.6, 1.0))
    times = (0.25, 0.6, 1.0)
    x = simulate(grid, [grid.step_ending_at(t) for t in times], 200_000, seed=3)

    for j, t in enumerate(times):
        ks = np.linspace(-0.4, 0.15, 6) * np.sqrt(t)
        error = implied_vols_from_paths(x[:, j], ks, t) - np.sqrt(surface.w(ks, t) / t)
        assert np.abs(error).max() < 0.003


def test_heston_optimizers_recover_known_parameters():
    truth = Heston(0.03, 2.5, 0.05, 0.8, -0.7)
    spot = 100.0
    rows = []
    for maturity in (0.25, 0.5, 1.0, 2.0):
        for k in np.linspace(80, 115, 8):
            rows.append({"maturity": maturity, "strike": k, "is_call": k >= spot, "spot": spot, "rate": 0.04,
                         "dividend": 0.01})
    surface = pd.DataFrame(rows)
    surface["mid"] = heston_prices(truth, surface)
    surface["vega"] = black_scholes.vega(spot, surface.strike, surface.maturity, 0.04, 0.01, 0.25)

    lm = fit_levenberg_marquardt(surface)
    de = fit_differential_evolution(surface, maxiter=30)

    for fit in (lm, de):
        assert fit.rmse < 1e-4
        assert fit.model.kappa == pytest.approx(2.5, rel=0.05)
        assert fit.model.rho == pytest.approx(-0.7, abs=0.01)
