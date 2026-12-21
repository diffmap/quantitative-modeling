"""3 Fourier methods for European call prices from a characteristic function.

    Carr-Madan (1999)       Damp the call price by exp(alpha k), take its Fourier transform, and invert
                            it with one FFT on a grid of log strikes. A cubic spline moves the prices to
                            the requested strikes.
    COS (Fang-Oosterlee)    Expand the density of the log price in a cosine series on a range [a, b] set
                            by the cumulants. The put has closed-form cosine coefficients.
    Lewis (2001)            One real integral per strike, along the line Im(u) = -1/2, with
                            Gauss-Legendre nodes on [0, u_max].

All 3 take a model from characteristic_functions and return call prices for an array of strikes.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from numerical_methods.fourier_methods.characteristic_functions import Model


def _forward_log_moneyness(spot, strikes, maturity, rate, dividend):
    return np.log(spot / np.asarray(strikes, dtype=float)) + (rate - dividend) * maturity


def carr_madan(model: Model, spot: float, strikes, maturity: float, rate: float, dividend: float,
               points: int = 4096, eta: float = 0.25, alpha: float = 1.5) -> np.ndarray:
    """Carr-Madan FFT with Simpson weights. The log-strike spacing is 2 pi / (points * eta)."""
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    spacing = 2 * np.pi / (points * eta)
    j = np.arange(points)
    v = eta * j
    centre = np.log(spot) + (rate - dividend) * maturity  # E[ln S_T] up to the convexity term
    log_strikes = centre - 0.5 * points * spacing + spacing * j
    u = v - (alpha + 1) * 1j
    cf_log_s = np.exp(1j * u * centre) * model.cf(u, maturity)
    psi = np.exp(-rate * maturity) * cf_log_s / (alpha**2 + alpha - v**2 + 1j * (2 * alpha + 1) * v)
    simpson = (3 + (-1.0) ** (j + 1)) / 3.0
    simpson[0] = 1.0 / 3.0
    transformed = np.fft.fft(np.exp(1j * v * (0.5 * points * spacing - centre)) * psi * eta * simpson)
    calls = np.exp(-alpha * log_strikes) / np.pi * transformed.real
    return CubicSpline(log_strikes, calls)(np.log(strikes))


def cos_method(model: Model, spot: float, strikes, maturity: float, rate: float, dividend: float,
               terms: int = 256, width: float = 10.0) -> np.ndarray:
    """COS method. Prices puts with the cosine expansion, then calls by put-call parity.

    The range for y = ln(S_T / K) is [a, b] = [min(x) + c1 - h, max(x) + c1 + h], with
    h = width * sqrt(c2 + sqrt(c4)), x the forward log-moneyness of each strike, and c1, c2, c4 the
    cumulants of X. One range for all strikes means one evaluation of the characteristic function
    and one set of put coefficients; only the phase exp(i u (x - a)) depends on the strike."""
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    x = _forward_log_moneyness(spot, strikes, maturity, rate, dividend)
    c1, c2, c4 = model.cumulants(maturity)
    half = width * np.sqrt(abs(c2) + np.sqrt(abs(c4)))
    a, b = x.min() + c1 - half, x.max() + c1 + half
    k = np.arange(terms)
    u = k * np.pi / (b - a)
    d = min(b, 0.0)  # the put pays on y < 0
    chi = (np.cos(u * (d - a)) * np.exp(d) - np.exp(a) + u * np.sin(u * (d - a)) * np.exp(d)) / (1 + u**2)
    psi = np.where(k == 0, d - a, np.sin(u * (d - a)) / np.where(k == 0, 1.0, u))
    put_coefficients = 2.0 / (b - a) * (psi - chi)
    put_coefficients[0] *= 0.5
    terms_cf = model.cf(u, maturity) * put_coefficients
    puts = np.exp(-rate * maturity) * strikes * (np.exp(1j * np.outer(x - a, u)) @ terms_cf).real
    return puts + spot * np.exp(-dividend * maturity) - strikes * np.exp(-rate * maturity)


def lewis(model: Model, spot: float, strikes, maturity: float, rate: float, dividend: float,
          nodes: int = 256, u_max: float = 200.0) -> np.ndarray:
    """Lewis formula with Gauss-Legendre quadrature on [0, u_max]. numpy's Gauss-Legendre weights lose
    accuracy above about 1,000 nodes, so a finer integral needs a larger u_max split into panels."""
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    z, w = np.polynomial.legendre.leggauss(nodes)
    u = 0.5 * u_max * (z + 1.0)
    weights = 0.5 * u_max * w
    k = _forward_log_moneyness(spot, strikes, maturity, rate, dividend)
    integrand = (np.exp(1j * np.outer(k, u)) * model.cf(u - 0.5j, maturity)).real / (u**2 + 0.25)
    return (spot * np.exp(-dividend * maturity)
            - np.sqrt(spot * strikes) * np.exp(-0.5 * (rate + dividend) * maturity) * (integrand @ weights) / np.pi)
