"""European options on a zero-coupon bond under Vasicek, by the 3 methods of Fouque et al. (2011), 12.5.

The option expires at T and the bond matures at T0 > T. The payoff is (P(T, T0) - K)+ for a call.

    forward measure (12.104), (12.108)   Q = P(0, T) E^T[(P(T, T0) - K)+]. Under the T-forward measure
                                         r_T is Gaussian with mean r0 e^{-aT} + r_bar (1 - e^{-aT}) -
                                         sigma^2 B(T)^2 / 2 and variance sigma^2 B(2T) / 2.
    PDE (12.100)-(12.101)                the Vasicek pricing equation from T back to 0, with the
                                         terminal value h(P(T, r; T0)). Crank-Nicolson on a grid in r.
    Monte Carlo                          exact joint Gaussian draws of r_T and the integral of r from 0
                                         to T under the pricing measure.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from term_structure.short_rate_models import pde_1d
from term_structure.short_rate_models.affine_one_factor import Vasicek


def _b(a: float, tau) -> np.ndarray:
    return (1 - np.exp(-a * np.asarray(tau, dtype=float))) / a


def forward_measure(model: Vasicek, r0: float, expiry: float, maturity: float, strike, is_call: bool = True):
    a, r_bar, sigma = model.kappa, model.theta, model.sigma
    mean = r0 * np.exp(-a * expiry) + r_bar * (1 - np.exp(-a * expiry)) - 0.5 * sigma**2 * _b(a, expiry) ** 2
    std = sigma * np.sqrt(0.5 * _b(a, 2 * expiry))
    b_bond = _b(a, maturity - expiry)
    log_a_bond = np.log(model.bond_price(0.0, maturity - expiry))
    spread = b_bond * std
    d2 = (log_a_bond - b_bond * mean - np.log(strike)) / spread
    d1 = d2 + spread
    forward = np.exp(log_a_bond - b_bond * mean + 0.5 * spread**2)
    sign = 1.0 if is_call else -1.0
    undiscounted = sign * (forward * norm.cdf(sign * d1) - strike * norm.cdf(sign * d2))
    return model.bond_price(r0, expiry) * undiscounted


def pde(model: Vasicek, r0: float, expiry: float, maturity: float, strike: float, is_call: bool = True,
        points: int = 801, steps: int = 400, width: float = 8.0) -> float:
    a, r_bar, sigma = model.kappa, model.theta, model.sigma
    spread = width * sigma / np.sqrt(2 * a)
    r = np.linspace(min(r0, r_bar) - spread, max(r0, r_bar) + spread, points)
    bond = model.bond_price(r, maturity - expiry)
    terminal = np.maximum(bond - strike, 0.0) if is_call else np.maximum(strike - bond, 0.0)
    values = pde_1d.solve(r, expiry, steps, np.full_like(r, 0.5 * sigma**2), a * (r_bar - r), r, terminal)
    return float(np.interp(r0, r, values))


def monte_carlo(model: Vasicek, r0: float, expiry: float, maturity: float, strike: float, is_call: bool,
                paths: int, rng: np.random.Generator) -> tuple[float, float]:
    """Return the price and its standard error."""
    a, r_bar, sigma = model.kappa, model.theta, model.sigma
    decay = np.exp(-a * expiry)
    b_t = _b(a, expiry)
    mean_r = r_bar + (r0 - r_bar) * decay
    mean_integral = r_bar * expiry + (r0 - r_bar) * b_t
    var_r = sigma**2 * (1 - decay**2) / (2 * a)
    var_integral = sigma**2 / a**2 * (expiry - 2 * b_t + 0.5 * _b(a, 2 * expiry))
    covariance = sigma**2 / (2 * a**2) * (1 - decay) ** 2
    chol = np.linalg.cholesky([[var_r, covariance], [covariance, var_integral]])
    draws = rng.standard_normal((paths, 2)) @ chol.T
    rate, integral = mean_r + draws[:, 0], mean_integral + draws[:, 1]
    bond = model.bond_price(rate, maturity - expiry)
    payoff = np.maximum(bond - strike, 0.0) if is_call else np.maximum(strike - bond, 0.0)
    discounted = np.exp(-integral) * payoff
    return float(discounted.mean()), float(discounted.std(ddof=1) / np.sqrt(paths))
