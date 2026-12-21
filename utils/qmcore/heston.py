"""The Heston stochastic volatility model: characteristic function and Fourier prices.

    dS = (r - q) S dt + sqrt(v) S dW1
    dv = kappa (theta - v) dt + sigma sqrt(v) dW2,     corr(dW1, dW2) = rho

Prices use the Lewis (2001) formula with one Fourier integral. The characteristic function uses the
form of Albrecher et al. (2007), which does not jump between branches of the complex logarithm.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Gauss-Legendre nodes on [0, U_MAX]. The integrand decays like exp(-v T u^2 / 2), so a short maturity or a
# low variance leaves a tail above U_MAX. lewis_call_price rejects a characteristic function that is above
# CF_TAIL_TOLERANCE at the last node. Then the truncation error is below sqrt(S K) / pi * 1e-8 / U_MAX,
# which is less than 1e-9 for S = K = 100.
U_MAX, N_NODES = 400.0, 512
CF_TAIL_TOLERANCE = 1e-8
_nodes, _weights = np.polynomial.legendre.leggauss(N_NODES)
U_GRID = 0.5 * U_MAX * (_nodes + 1.0)
U_WEIGHTS = 0.5 * U_MAX * _weights


@dataclass(frozen=True)
class HestonParams:
    v0: float  # current variance
    kappa: float  # speed of mean reversion of the variance
    theta: float  # long-run variance
    sigma: float  # volatility of the variance
    rho: float  # correlation between the stock and variance shocks

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / sigma^2. Above 1 the variance never reaches zero."""
        return 2.0 * self.kappa * self.theta / self.sigma**2


def characteristic_function(u: np.ndarray, maturity: float, p: HestonParams) -> np.ndarray:
    """E[exp(i u X)] for X = ln(S_T / S_0) - (r - q) T."""
    iu = 1j * u
    beta = p.kappa - p.rho * p.sigma * iu
    d = np.sqrt(beta**2 + p.sigma**2 * (iu + u**2))
    g = (beta - d) / (beta + d)
    decay = np.exp(-d * maturity)
    c = p.kappa * p.theta / p.sigma**2 * ((beta - d) * maturity
                                          - 2.0 * np.log((1.0 - g * decay) / (1.0 - g)))
    dd = (beta - d) / p.sigma**2 * (1.0 - decay) / (1.0 - g * decay)
    return np.exp(c + dd * p.v0)


def black_scholes_characteristic_function(u: np.ndarray, maturity: float, vol: float) -> np.ndarray:
    """The same quantity in the Black-Scholes model. Used to test the pricing formula."""
    return np.exp(-0.5 * vol**2 * maturity * (u**2 + 1j * u))


def lewis_call_price(spot: float, strikes: Sequence[float] | np.ndarray, maturity: float, rate: float,
                     dividend: float, cf_values: np.ndarray) -> np.ndarray:
    """Lewis formula for European calls. cf_values is the characteristic function at U_GRID - i/2."""
    tail = abs(cf_values[-1])
    if tail > CF_TAIL_TOLERANCE:
        raise ValueError(f"|characteristic function| = {tail:.1e} at u = {U_GRID[-1]:.0f}: the maturity "
                         f"{maturity} is too short for the quadrature range U_MAX = {U_MAX}")
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    k = np.log(spot / strikes) + (rate - dividend) * maturity
    integrand = (np.exp(1j * np.outer(k, U_GRID)) * cf_values).real / (U_GRID**2 + 0.25)
    integral = integrand @ U_WEIGHTS
    return (spot * np.exp(-dividend * maturity)
            - np.sqrt(spot * strikes) * np.exp(-0.5 * (rate + dividend) * maturity) * integral / np.pi)


def price(spot: float, strikes, maturity: float, rate: float, dividend: float, p: HestonParams,
          is_call: bool | np.ndarray = True) -> np.ndarray:
    """Return Heston prices of European calls or puts (put prices from put-call parity)."""
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    calls = lewis_call_price(spot, strikes, maturity, rate, dividend,
                             characteristic_function(U_GRID - 0.5j, maturity, p))
    puts = calls - spot * np.exp(-dividend * maturity) + strikes * np.exp(-rate * maturity)
    return np.where(is_call, calls, puts)

