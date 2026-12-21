import numpy as np
import pytest

from derivatives_pricing.exotic_options import analytic, simulation
from derivatives_pricing.volatility_surface.svi import RawSVI, SliceSurface, normalized_call
from numerical_methods.fourier_methods.characteristic_functions import Heston
from numerical_methods.fourier_methods.fourier_pricers import cos_method
from qmcore import black_scholes

S, K, H, T, R, Q, VOL = 100.0, 100.0, 85.0, 1.0, 0.04, 0.01, 0.2


def test_down_and_out_call_tends_to_the_vanilla_when_the_barrier_falls_away():
    vanilla = black_scholes.price(S, K, T, R, Q, VOL, True)

    assert analytic.down_and_out_call(S, K, 1e-6, T, R, Q, VOL) == pytest.approx(vanilla, abs=1e-10)
    assert analytic.down_and_out_call(S, K, H, T, R, Q, VOL) < vanilla


def test_bgk_correction_matches_a_monthly_barrier_and_a_monthly_lookback():
    times = np.linspace(0.0, T, 13)
    paths = simulation.black_scholes_paths(S, R, Q, VOL, times, 400_000, seed=1)
    barrier_mc, barrier_se = simulation.discounted_mean(simulation.down_and_out_call(paths, K, H), R, T)
    lookback_mc, _ = simulation.discounted_mean(simulation.floating_lookback_call(paths), R, T)

    corrected = analytic.down_and_out_call(S, K, analytic.bgk_barrier(H, VOL, T / 12), T, R, Q, VOL)
    continuous = analytic.down_and_out_call(S, K, H, T, R, Q, VOL)

    assert corrected == pytest.approx(barrier_mc, abs=4 * barrier_se)
    assert abs(continuous - barrier_mc) > 10 * barrier_se
    assert abs(analytic.discrete_lookback_bgk(S, T, R, Q, VOL, T / 12) - lookback_mc) < 0.15 * abs(
        analytic.floating_lookback_call(S, T, R, Q, VOL) - lookback_mc)


def test_turnbull_wakeman_is_close_to_monte_carlo():
    paths = simulation.black_scholes_paths(S, R, Q, VOL, np.linspace(0.0, T, 13), 400_000, seed=2)
    price, error = simulation.discounted_mean(simulation.asian_call(paths, K), R, T)

    assert analytic.turnbull_wakeman_asian_call(S, K, T, R, Q, VOL, 12) == pytest.approx(price, abs=max(5 * error, 0.03))


def test_heston_paths_reprice_the_cos_call():
    model = Heston(0.03, 2.0, 0.04, 0.6, -0.7)
    paths = simulation.heston_paths(model, S, R, Q, np.linspace(0.0, T, 53), 200_000, substeps=4, seed=3)

    price, error = simulation.discounted_mean(simulation.european_call(paths, K), R, T)

    assert price == pytest.approx(float(cos_method(model, S, np.array([K]), T, R, Q, 256)[0]), abs=4 * error + 0.02)


def test_local_vol_paths_reprice_the_surface_call():
    surface = SliceSurface(np.array([0.25, 1.0]), (RawSVI(0.004, 0.02, -0.7, 0.05, 0.1), RawSVI(0.02, 0.07, -0.6, 0.08, 0.2)))
    paths = simulation.local_vol_paths(surface, S, R, Q, np.linspace(0.0, T, 13), 200_000, steps=300, seed=4)
    forward = S * np.exp((R - Q) * T)

    for strike in (85.0, 100.0, 110.0):
        price, error = simulation.discounted_mean(simulation.european_call(paths, strike), R, T)
        k = np.log(strike / forward)
        expected = np.exp(-R * T) * forward * float(normalized_call(k, surface.w(k, T)))
        assert price == pytest.approx(expected, abs=4 * error + 0.03)


def test_payoffs_on_a_known_path():
    path = np.array([[100.0, 90.0, 84.0, 120.0]])

    assert simulation.down_and_out_call(path, 100.0, 85.0)[0] == 0.0
    assert simulation.down_and_out_call(path, 100.0, 80.0)[0] == 20.0
    assert simulation.asian_call(path, 90.0)[0] == pytest.approx(8.0)
    assert simulation.floating_lookback_call(path)[0] == 36.0
