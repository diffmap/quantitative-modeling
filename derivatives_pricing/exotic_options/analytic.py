"""Black-Scholes closed forms and approximations for 3 exotic options.

  * Down-and-out call with a continuously monitored barrier H <= K (Merton, 1973; Reiner and Rubinstein, 1991).
  * Floating-strike lookback call, payoff S_T - min S, continuously monitored (Goldman, Sosin, and Gatto, 1979).
  * Arithmetic Asian call by moment matching to a lognormal (Turnbull and Wakeman, 1991).

Real contracts check the barrier or the minimum only on a set of dates, with spacing dt. The continuity
correction of Broadie, Glasserman, and Kou (1997) prices the discrete contract with the continuous formula:
the barrier moves away from the spot by the factor exp(beta sigma sqrt(dt)), beta = -zeta(1/2) / sqrt(2 pi).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from qmcore import black_scholes

BETA = 0.5825971579390106  # -zeta(1/2) / sqrt(2 pi)


def down_and_out_call(spot, strike, barrier, maturity, rate, dividend, vol):
    """Continuous barrier, barrier <= strike: the vanilla call minus the down-and-in call."""
    lam = (rate - dividend + 0.5 * vol**2) / vol**2
    root = vol * np.sqrt(maturity)
    y = np.log(barrier**2 / (spot * strike)) / root + lam * root
    ratio = barrier / spot
    down_and_in = (spot * np.exp(-dividend * maturity) * ratio ** (2 * lam) * norm.cdf(y)
                   - strike * np.exp(-rate * maturity) * ratio ** (2 * lam - 2) * norm.cdf(y - root))
    vanilla = black_scholes.price(spot, strike, maturity, rate, dividend, vol, True)
    return vanilla - down_and_in


def bgk_barrier(barrier, vol, dt, down: bool = True):
    """The shifted barrier for a contract that checks the barrier every dt years."""
    return barrier * np.exp((-1 if down else 1) * BETA * vol * np.sqrt(dt))


def floating_lookback_call(spot, maturity, rate, dividend, vol):
    """E[e^{-rT} (S_T - min S)] with the minimum over [0, T] and min S_0 = spot."""
    carry = rate - dividend
    root = vol * np.sqrt(maturity)
    a1 = (carry + 0.5 * vol**2) * maturity / root
    a2 = a1 - root
    a3 = (-carry + 0.5 * vol**2) * maturity / root
    share = vol**2 / (2 * carry)
    growth = spot * np.exp(-dividend * maturity)
    return (growth * norm.cdf(a1) - growth * share * norm.cdf(-a1)
            - spot * np.exp(-rate * maturity) * (norm.cdf(a2) - share * norm.cdf(-a3)))


def discrete_lookback_bgk(spot, maturity, rate, dividend, vol, dt):
    """The minimum checked every dt is higher than the continuous one by about exp(beta sigma sqrt(dt))
    (Broadie, Glasserman, and Kou, 1999). The call pays S_T - min, so
        price ~ S e^{-qT} - exp(beta sigma sqrt(dt)) (S e^{-qT} - continuous price)."""
    growth = spot * np.exp(-dividend * maturity)
    continuous = floating_lookback_call(spot, maturity, rate, dividend, vol)
    return growth - np.exp(BETA * vol * np.sqrt(dt)) * (growth - continuous)


def turnbull_wakeman_asian_call(spot, strike, maturity, rate, dividend, vol, fixings: int):
    """The average of the fixings at T/n, 2T/n, ..., T has the 2 moments M1 and M2 below. A lognormal with
    the same moments gives a Black-type price."""
    t = maturity * np.arange(1, fixings + 1) / fixings
    forwards = spot * np.exp((rate - dividend) * t)
    m1 = forwards.mean()
    m2 = np.mean(np.outer(forwards, forwards) * np.exp(vol**2 * np.minimum.outer(t, t)))
    total_variance = np.log(m2 / m1**2)
    d1 = (np.log(m1 / strike) + 0.5 * total_variance) / np.sqrt(total_variance)
    return np.exp(-rate * maturity) * (m1 * norm.cdf(d1) - strike * norm.cdf(d1 - np.sqrt(total_variance)))
