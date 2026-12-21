"""Black-Scholes prices, Greeks, and implied volatility for European options.

Rates and the dividend yield are continuously compounded. Time is in years. All functions accept
numpy arrays and broadcast them.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1_d2(spot, strike, maturity, rate, dividend, vol):
    spot, strike, maturity, vol = map(np.asarray, (spot, strike, maturity, vol))
    total_vol = vol * np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (rate - dividend + 0.5 * vol**2) * maturity) / total_vol
    return d1, d1 - total_vol


def price(spot, strike, maturity, rate, dividend, vol, is_call):
    """Return the Black-Scholes price of a European call (is_call True) or put."""
    d1, d2 = _d1_d2(spot, strike, maturity, rate, dividend, vol)
    forward_discount = np.asarray(spot) * np.exp(-dividend * np.asarray(maturity))
    strike_discount = np.asarray(strike) * np.exp(-rate * np.asarray(maturity))
    call = forward_discount * norm.cdf(d1) - strike_discount * norm.cdf(d2)
    put = strike_discount * norm.cdf(-d2) - forward_discount * norm.cdf(-d1)
    return np.where(is_call, call, put)


def delta(spot, strike, maturity, rate, dividend, vol, is_call):
    d1, _ = _d1_d2(spot, strike, maturity, rate, dividend, vol)
    carry = np.exp(-dividend * np.asarray(maturity))
    return np.where(is_call, carry * norm.cdf(d1), carry * (norm.cdf(d1) - 1.0))


def gamma(spot, strike, maturity, rate, dividend, vol):
    d1, _ = _d1_d2(spot, strike, maturity, rate, dividend, vol)
    return np.exp(-dividend * maturity) * norm.pdf(d1) / (spot * vol * np.sqrt(maturity))


def vega(spot, strike, maturity, rate, dividend, vol):
    """Return the price change for a change of 1.0 (100 percentage points) in volatility."""
    d1, _ = _d1_d2(spot, strike, maturity, rate, dividend, vol)
    return spot * np.exp(-dividend * maturity) * norm.pdf(d1) * np.sqrt(maturity)


def implied_vol(target_price, spot, strike, maturity, rate, dividend, is_call,
                low: float = 1e-4, high: float = 5.0) -> float:
    """Return the volatility that gives the target price, or NaN if no volatility in the range does."""
    def gap(vol: float) -> float:
        return float(price(spot, strike, maturity, rate, dividend, vol, is_call)) - target_price

    if gap(low) > 0 or gap(high) < 0:
        return float("nan")
    return brentq(gap, low, high, xtol=1e-12)
