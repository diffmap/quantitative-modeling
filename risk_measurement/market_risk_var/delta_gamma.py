"""VaR of an option position: delta-normal, delta-gamma with Cornish-Fisher, and Monte Carlo.

The position value V(S) changes with the price S of the underlying. Over a short horizon, with dS = S - S_0,
    dV ~ delta dS + 0.5 gamma dS^2.
With dS ~ N(0, s^2), write X = dS / s ~ N(0, 1), c = delta s and d = 0.5 gamma s^2. Then dV = c X + d X^2, and its
cumulants are exact:
    k1 = d,   k_n = 0.5 n! (2d)^(n-2) c^2 + (n - 1)! 2^(n-1) d^n   (n >= 2).
  * Delta-normal VaR ignores gamma: VaR = |c| z_q.
  * Delta-gamma normal VaR uses the mean and variance only.
  * Cornish-Fisher adds the skewness S and the excess kurtosis K to the normal quantile z:
        z_CF = z + (z^2 - 1) S / 6 + (z^3 - 3z) K / 24 - (2 z^3 - 5z) S^2 / 36.
  * Monte Carlo simulates S_T and either revalues the position in full or uses the delta-gamma formula.
All VaR values are losses (positive numbers).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.stats import norm

from qmcore import black_scholes


@dataclass(frozen=True)
class OptionBook:
    """Option positions on one underlying: lists of (quantity, strike, maturity in years, is_call)."""

    positions: tuple[tuple[float, float, float, bool], ...]
    rate: float
    dividend: float
    vol: float

    def value(self, spot, elapsed: float = 0.0):
        spot = np.asarray(spot, dtype=float)
        return sum(qty * black_scholes.price(spot, k, t - elapsed, self.rate, self.dividend, self.vol, call)
                   for qty, k, t, call in self.positions)

    def delta(self, spot: float) -> float:
        return float(sum(qty * black_scholes.delta(spot, k, t, self.rate, self.dividend, self.vol, call)
                         for qty, k, t, call in self.positions))

    def gamma(self, spot: float) -> float:
        return float(sum(qty * black_scholes.gamma(spot, k, t, self.rate, self.dividend, self.vol)
                         for qty, k, t, _ in self.positions))


def quadratic_cumulants(c: float, d: float, orders: int = 4) -> np.ndarray:
    """Cumulants k_1, ..., k_orders of c X + d X^2 with X ~ N(0, 1)."""
    out = [d]
    for n in range(2, orders + 1):
        out.append(0.5 * factorial(n) * (2 * d) ** (n - 2) * c**2 + factorial(n - 1) * 2 ** (n - 1) * d**n)
    return np.array(out)


def cornish_fisher_quantile(z: float, skew: float, excess_kurtosis: float) -> float:
    return (z + (z**2 - 1) * skew / 6 + (z**3 - 3 * z) * excess_kurtosis / 24
            - (2 * z**3 - 5 * z) * skew**2 / 36)


def var_methods(book: OptionBook, spot: float, horizon: float, q: float, paths: int = 400_000,
                seed: int = 0) -> dict[str, float]:
    """VaR of the change in book value over `horizon` years. The price move is lognormal with volatility book.vol
    for the full revaluation; the approximations use dS ~ N(0, s^2) with s = spot vol sqrt(horizon)."""
    s = spot * book.vol * np.sqrt(horizon)
    delta, gamma = book.delta(spot), book.gamma(spot)
    c, d = delta * s, 0.5 * gamma * s**2
    k1, k2, k3, k4 = quadratic_cumulants(c, d)
    skew, kurt = k3 / k2**1.5, k4 / k2**2
    z = norm.ppf(1 - q)  # lower tail of the value change
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(paths)
    s_t = spot * np.exp((book.rate - book.dividend - 0.5 * book.vol**2) * horizon + book.vol * np.sqrt(horizon) * x)
    full = book.value(s_t, horizon) - book.value(spot)
    approx = c * x + d * x**2
    return {
        "Delta-normal": -(abs(c) * z),
        "Delta-gamma normal": -(k1 + np.sqrt(k2) * z),
        "Delta-gamma Cornish-Fisher": -(k1 + np.sqrt(k2) * cornish_fisher_quantile(z, skew, kurt)),
        "Delta-gamma Monte Carlo": -float(np.quantile(approx, 1 - q)),
        "Full revaluation Monte Carlo": -float(np.quantile(full, 1 - q)),
        "skew": skew, "excess kurtosis": kurt,
    }
