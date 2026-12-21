"""The fractional difference operator (1 - L)^d.

The binomial expansion gives (1 - L)^d = sum_k w_k L^k with w_0 = 1 and w_k = -w_{k-1} (d - k + 1) / k.
For 0 < d < 1 the weights decay like k^(-d-1), so the operator keeps a long memory of past levels.

Two versions on a finite sample x_0..x_{n-1}:
  * expanding window (type II): y_t = sum_{k=0}^{t} w_k x_{t-k}. This is the exact operator when x_s = 0 for s < 0.
    For a fixed d, these versions compose exactly: (1 - L)^a (1 - L)^b x = (1 - L)^(a+b) x.
  * fixed-width window (FFD; Lopez de Prado 2018, section 5.5): drop the weights with |w_k| < threshold. All y_t then
    use the same window, and the first (window - 1) values are undefined.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def weights(d: float, size: int) -> np.ndarray:
    """w_0..w_{size-1} of (1 - L)^d."""
    k = np.arange(1, size)
    return np.cumprod(np.r_[1.0, (k - 1 - d) / k])


def ffd_weights(d: float, threshold: float = 1e-4, max_size: int = 100_000) -> np.ndarray:
    """The weights up to the first one with |w_k| < threshold."""
    w = weights(d, max_size)
    small = np.flatnonzero(np.abs(w) < threshold)
    return w[: small[0]] if small.size else w


def frac_diff(x: np.ndarray, d: float) -> np.ndarray:
    """The expanding-window (type II) fractional difference of x."""
    x = np.asarray(x, float)
    return fftconvolve(x, weights(d, len(x)))[: len(x)]


def ffd(x: np.ndarray, d: float, threshold: float = 1e-4) -> np.ndarray:
    """The fixed-width-window fractional difference. The first (window - 1) values are NaN."""
    x = np.asarray(x, float)
    w = ffd_weights(d, threshold)
    out = np.full(len(x), np.nan)
    if len(w) <= len(x):
        out[len(w) - 1 :] = fftconvolve(x, w, mode="valid")
    return out
