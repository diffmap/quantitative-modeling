"""First-order prices and implied volatilities under multiscale stochastic volatility.

The model of Fouque, Papanicolaou, Sircar and Solna (2011), section 3.6, has a fast factor Y and a slow
factor Z, with the spot volatility f(Y, Z):

    dY = (1/eps) alpha(Y) dt + (1/sqrt(eps)) beta(Y) dW1          eps small: fast mean reversion
    dZ = delta c(Z) dt + sqrt(delta) g(Z) dW2                     delta small: slow variation

The first-order price (4.67), (5.4) needs only 4 group parameters (5.5), whatever f, alpha, beta, c, g are:

    P = P_BS(sigma*) + tau (V0 + V1 D1) dP_BS/dsigma + tau V3 D1 D2 P_BS,      D_k = x^k d^k/dx^k

V0 and V1 come from the slow factor (order sqrt(delta)). V3 comes from the fast factor (order sqrt(eps)).
The error is O(eps + delta). The implied volatility (5.18) is affine in LMMR = log(K/x) / tau:

    I = b* + tau b_delta + (a_eps + tau a_delta) LMMR

The book has no dividend. Here the carry r - q replaces r in every formula, because the Black-Scholes d1
contains r - q.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qmcore import black_scholes
from qmcore.heston import HestonParams


@dataclass(frozen=True)
class GroupParameters:
    sigma_star: float  # corrected effective volatility, sqrt(sigma_bar^2 + 2 V2) (4.62)
    v0: float  # V0^delta, slow factor, multiplies the Vega
    v1: float  # V1^delta, slow factor, multiplies D1 of the Vega
    v3: float  # V3^epsilon, fast factor, multiplies D1 D2 of the price


@dataclass(frozen=True)
class SkewTermStructure:
    b_star: float
    b_delta: float
    a_eps: float
    a_delta: float

    def implied_vol(self, spot, strike, maturity) -> np.ndarray:
        """Formula (5.18)."""
        maturity = np.asarray(maturity, dtype=float)
        lmmr = np.log(np.asarray(strike) / np.asarray(spot)) / maturity
        return self.b_star + maturity * self.b_delta + (self.a_eps + maturity * self.a_delta) * lmmr


def _skew_factor(spot, strike, maturity, carry, vol) -> np.ndarray:
    """(D1 Vega) / Vega = 1 - d1 / (vol sqrt(tau)), from the derivative of (5.9) with respect to x."""
    total_vol = vol * np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (carry + 0.5 * vol**2) * maturity) / total_vol
    return 1.0 - d1 / total_vol


def price(spot, strike, maturity, rate, dividend, p: GroupParameters, is_call) -> np.ndarray:
    """First-order price (5.4) of a European call or put. Calls and puts have the same Vega and Gamma,
    so put-call parity holds for the corrected prices.

    The correction is linear in the Vega. It is accurate only when the implied volatility correction is
    small compared to sigma*. On the SPY surface of 2025-08-15, the implied volatility of this price and
    formula (5.18) differ by 0.43 vol points or less for |log(K/x)| / sqrt(tau) <= 0.1. Further out, the
    corrected price of a deep out-of-the-money call can be negative. Use SkewTermStructure.implied_vol for
    the wings."""
    spot, strike, maturity = (np.asarray(a, dtype=float) for a in (spot, strike, maturity))
    vega = black_scholes.vega(spot, strike, maturity, rate, dividend, p.sigma_star)
    d1_vega = vega * _skew_factor(spot, strike, maturity, rate - dividend, p.sigma_star)
    correction = maturity * (p.v0 * vega + p.v1 * d1_vega) + p.v3 / p.sigma_star * d1_vega
    return black_scholes.price(spot, strike, maturity, rate, dividend, p.sigma_star, is_call) + correction


def to_skew(p: GroupParameters, carry: float) -> SkewTermStructure:
    """Formulas (5.19) and (5.20)."""
    level = 1.0 - 2.0 * carry / p.sigma_star**2
    return SkewTermStructure(b_star=p.sigma_star + p.v3 / (2.0 * p.sigma_star) * level,
                             b_delta=p.v0 + 0.5 * p.v1 * level,
                             a_eps=p.v3 / p.sigma_star**3,
                             a_delta=p.v1 / p.sigma_star**2)


def from_skew(s: SkewTermStructure, carry: float) -> GroupParameters:
    """Calibration formulas (5.21) and (5.22). They invert to_skew to first order in sqrt(eps) and
    sqrt(delta)."""
    shift = carry - 0.5 * s.b_star**2
    return GroupParameters(sigma_star=s.b_star + s.a_eps * shift,
                           v0=s.b_delta + s.a_delta * shift,
                           v1=s.a_delta * s.b_star**2,
                           v3=s.a_eps * s.b_star**3)


def fast_heston(h: HestonParams) -> GroupParameters:
    """Heston with large kappa (section 10.2.1, (10.26)-(10.27)): sigma_bar^2 = theta, V3 = rho theta sigma
    / (2 kappa), and V0 = V1 = V2 = 0. The current variance v0 does not enter at this order."""
    return GroupParameters(np.sqrt(h.theta), 0.0, 0.0, h.rho * h.theta * h.sigma / (2.0 * h.kappa))


def slow_heston(h: HestonParams) -> GroupParameters:
    """Heston with small kappa and sigma (section 10.2.3, (10.32)-(10.33)): sigma_bar^2 = v0 and
    V1 = rho sigma sqrt(v0) / 4. The book ignores the drift of the variance, so V0 = 0."""
    return GroupParameters(np.sqrt(h.v0), 0.0, h.rho * h.sigma * np.sqrt(h.v0) / 4.0, 0.0)
