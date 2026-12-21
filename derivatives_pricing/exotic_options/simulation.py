"""Price paths under 3 models, and the payoffs of the exotic options on those paths.

Each generator returns S at the monitoring times t_0 = 0 < t_1 < ... < t_m, shape (paths, m + 1).
  * Black-Scholes: exact lognormal steps.
  * Local volatility (the volatility surface project): Euler in x = ln(S / F_t) on a fine grid; S_t = F_t e^x.
  * Heston: Euler with full truncation (max(v, 0) in the drift and the diffusion), with `substeps`
    steps between monitoring times. The Feller ratio of the SPY fit is about 0.2, so v often reaches 0.
All generators use antithetic pairs.
"""

from __future__ import annotations

import numpy as np

from derivatives_pricing.volatility_surface.local_vol import LocalVolGrid, simulate
from numerical_methods.fourier_methods.characteristic_functions import Heston


def _normals(rng: np.random.Generator, paths: int, size) -> np.ndarray:
    z = rng.standard_normal((paths // 2,) + tuple(np.atleast_1d(size)))
    return np.concatenate([z, -z])


def black_scholes_paths(spot, rate, dividend, vol, times: np.ndarray, paths: int, seed: int = 0) -> np.ndarray:
    dt = np.diff(times)
    z = _normals(np.random.default_rng(seed), paths, dt.size)
    steps = (rate - dividend - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z
    return spot * np.exp(np.concatenate([np.zeros((z.shape[0], 1)), np.cumsum(steps, axis=1)], axis=1))


def local_vol_paths(surface, spot, rate, dividend, times: np.ndarray, paths: int, steps: int = 1000,
                    seed: int = 0) -> np.ndarray:
    grid = LocalVolGrid.build(surface, times[-1], steps, tuple(times[1:]))
    x = simulate(grid, [grid.step_ending_at(t) for t in times[1:]], paths, seed)
    forwards = spot * np.exp((rate - dividend) * times[1:])
    return np.concatenate([np.full((x.shape[0], 1), spot), forwards * np.exp(x)], axis=1)


def heston_paths(model: Heston, spot, rate, dividend, times: np.ndarray, paths: int, substeps: int = 4,
                 seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    half = paths // 2
    log_s = np.full(2 * half, np.log(spot))
    v = np.full(2 * half, model.v0)
    out = np.empty((2 * half, times.size))
    out[:, 0] = spot
    root = np.sqrt(1 - model.rho**2)
    for i, dt_total in enumerate(np.diff(times)):
        dt = dt_total / substeps
        for _ in range(substeps):
            z1, z2 = _normals(rng, 2 * half, 1)[:, 0], _normals(rng, 2 * half, 1)[:, 0]
            positive = np.maximum(v, 0.0)
            shock = np.sqrt(positive * dt)
            log_s += (rate - dividend - 0.5 * positive) * dt + shock * z1
            v += model.kappa * (model.theta - positive) * dt + model.sigma * shock * (model.rho * z1 + root * z2)
        out[:, i + 1] = np.exp(log_s)
    return out


def european_call(s: np.ndarray, strike: float) -> np.ndarray:
    return np.maximum(s[:, -1] - strike, 0.0)


def down_and_out_call(s: np.ndarray, strike: float, barrier: float) -> np.ndarray:
    alive = s.min(axis=1) > barrier
    return np.where(alive, np.maximum(s[:, -1] - strike, 0.0), 0.0)


def asian_call(s: np.ndarray, strike: float) -> np.ndarray:
    """Arithmetic average of the fixings t_1, ..., t_m (not t_0)."""
    return np.maximum(s[:, 1:].mean(axis=1) - strike, 0.0)


def geometric_asian_call(s: np.ndarray, strike: float) -> np.ndarray:
    return np.maximum(np.exp(np.log(s[:, 1:]).mean(axis=1)) - strike, 0.0)


def floating_lookback_call(s: np.ndarray) -> np.ndarray:
    return s[:, -1] - s.min(axis=1)


def discounted_mean(payoff: np.ndarray, rate: float, maturity: float) -> tuple[float, float]:
    """Price and standard error. Antithetic pairs are averaged first, so the error counts each pair once."""
    half = payoff.size // 2
    pairs = 0.5 * (payoff[:half] + payoff[half:2 * half]) * np.exp(-rate * maturity)
    return float(pairs.mean()), float(pairs.std() / np.sqrt(half))
