"""ARFIMA simulation and 3 semiparametric estimators of the memory parameter d.

ARFIMA(1, d, 0): (1 - phi L)(1 - L)^d x_t = u_t. For |d| < 1/2 the process is stationary. For d >= 1/2 this module
integrates a stationary path: x = cumsum of an ARFIMA(1, d - 1, 0) path.

The estimators use only the m lowest Fourier frequencies lambda_j = 2 pi j / n, where the spectral density behaves
like G lambda^(-2d). The bandwidth m trades bias (short-memory terms at higher frequencies) against variance.
  * GPH (Geweke and Porter-Hudak 1983): OLS of log I(lambda_j) on -log(4 sin^2(lambda_j / 2)). The slope is d,
    and the asymptotic standard error is pi / sqrt(24 m).
  * Local Whittle (Robinson 1995): d minimizes R(d) = log(mean_j lambda_j^(2d) I(lambda_j)) - 2d mean_j log lambda_j.
    The standard error is 1 / (2 sqrt(m)). It is consistent for d < 1, and its limit is normal only for d < 3/4.
  * Exact local Whittle (Shimotsu and Phillips 2005): the same objective on the periodogram of (1 - L)^d (x - mu).
    It is consistent and normal for any d, with the same standard error. The mean mu follows Shimotsu (2010):
    the sample mean for d <= 1/2, the first observation for d >= 3/4, and a cosine blend between.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.special import gammaln

from econometrics.financial_econometrics.fractional_differencing.fracdiff import frac_diff


def arfima_autocovariance(d: float, lags: int) -> np.ndarray:
    """gamma(0..lags) of ARFIMA(0, d, 0) with unit innovation variance, |d| < 1/2.

    gamma(0) = Gamma(1 - 2d) / Gamma(1 - d)^2 and gamma(k) = gamma(k - 1) (k - 1 + d) / (k - d).
    """
    k = np.arange(1, lags + 1)
    gamma0 = np.exp(gammaln(1 - 2 * d) - 2 * gammaln(1 - d))
    return gamma0 * np.cumprod(np.r_[1.0, (k - 1 + d) / (k - d)])


def fractional_noise(n: int, d: float, rng: np.random.Generator) -> np.ndarray:
    """An exact ARFIMA(0, d, 0) path, |d| < 1/2, by the Davies-Harte circulant embedding."""
    gamma = arfima_autocovariance(d, n)
    eigenvalues = np.fft.fft(np.r_[gamma, gamma[-2:0:-1]]).real
    if eigenvalues.min() < -1e-8 * eigenvalues.max():
        raise ValueError(f"the circulant embedding is not positive semidefinite for d = {d}")
    z = rng.standard_normal(2 * n) + 1j * rng.standard_normal(2 * n)
    return np.fft.fft(np.sqrt(np.clip(eigenvalues, 0, None) / (2 * n)) * z).real[:n]


def simulate_arfima(n: int, d: float, rng: np.random.Generator, phi: float = 0.0, burn: int = 500) -> np.ndarray:
    """An ARFIMA(1, d, 0) path of length n, for -1/2 < d < 5/2."""
    integrations = int(np.floor(d + 0.5))
    u = fractional_noise(n + burn, d - integrations, rng)
    x = lfilter([1.0], [1.0, -phi], u)[burn:]
    for _ in range(integrations):
        x = np.cumsum(x)
    return x


def periodogram(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lambda_j, I(lambda_j)) for j = 1..n // 2, with I = |sum_t x_t exp(-i lambda_j t)|^2 / (2 pi n)."""
    n = len(x)
    j = np.arange(1, n // 2 + 1)
    return 2 * np.pi * j / n, np.abs(np.fft.fft(x)[j]) ** 2 / (2 * np.pi * n)


def bandwidth(n: int, power: float = 0.65) -> int:
    return int(n**power)


@dataclass(frozen=True)
class Estimate:
    d: float
    se: float
    m: int

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        return self.d - z * self.se, self.d + z * self.se


def gph(x: np.ndarray, m: int | None = None) -> Estimate:
    m = m or bandwidth(len(x))
    lam, power = periodogram(np.asarray(x, float) - np.mean(x))
    regressor = -np.log(4 * np.sin(lam[:m] / 2) ** 2)
    slope = np.polyfit(regressor, np.log(power[:m]), 1)[0]
    return Estimate(float(slope), float(np.pi / np.sqrt(24 * m)), m)


def _whittle(lam: np.ndarray, power: np.ndarray, d: float) -> float:
    return float(np.log(np.mean(lam ** (2 * d) * power)) - 2 * d * np.mean(np.log(lam)))


def local_whittle(x: np.ndarray, m: int | None = None, bounds: tuple[float, float] = (-0.49, 1.49)) -> Estimate:
    m = m or bandwidth(len(x))
    lam, power = periodogram(np.asarray(x, float) - np.mean(x))
    result = minimize_scalar(lambda d: _whittle(lam[:m], power[:m], d), bounds=bounds, method="bounded",
                             options={"xatol": 1e-6})
    return Estimate(float(result.x), float(1 / (2 * np.sqrt(m))), m)


def _shimotsu_mean(x: np.ndarray, d: float) -> float:
    weight = 1.0 if d <= 0.5 else 0.0 if d >= 0.75 else (1 + np.cos(4 * np.pi * d)) / 2
    return weight * float(np.mean(x)) + (1 - weight) * float(x[0])


def exact_local_whittle(x: np.ndarray, m: int | None = None,
                        bounds: tuple[float, float] = (-0.49, 2.49)) -> Estimate:
    x = np.asarray(x, float)
    m = m or bandwidth(len(x))

    def objective(d: float) -> float:
        lam, power = periodogram(frac_diff(x - _shimotsu_mean(x, d), d))
        return float(np.log(np.mean(power[:m])) - 2 * d * np.mean(np.log(lam[:m])))

    result = minimize_scalar(objective, bounds=bounds, method="bounded", options={"xatol": 1e-6})
    return Estimate(float(result.x), float(1 / (2 * np.sqrt(m))), m)


ESTIMATORS = {"GPH": gph, "local Whittle": local_whittle, "exact local Whittle": exact_local_whittle}
