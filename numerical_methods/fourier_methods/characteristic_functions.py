"""Characteristic functions of 5 stock price models.

Each model gives phi(u) = E[exp(i u X)] for X = ln(S_T / S_0) - (r - q) T. Every model includes the
drift correction that makes E[exp(X)] = 1, so the discounted stock price is a martingale.

    Black-Scholes   normal X
    Heston          stochastic variance (qmcore.heston)
    Bates           Heston plus lognormal jumps (Merton) at rate lam
    Variance Gamma  Brownian motion with drift theta, run on a gamma clock with variance rate nu
    CGMY            pure-jump Levy process; Y < 1 gives finite variation, Y in (1, 2) infinite variation

The cumulants c1, c2, c4 of X set the truncation range of the COS method.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields
from typing import ClassVar

import numpy as np
from scipy.special import gamma as gamma_function

from qmcore import heston


@dataclass(frozen=True)
class Model:
    """Base class: subclasses define the fields, the bounds, and log_cf."""

    LOWER: ClassVar[tuple[float, ...]]
    UPPER: ClassVar[tuple[float, ...]]

    def log_cf(self, u: np.ndarray, maturity: float) -> np.ndarray:
        raise NotImplementedError

    def cf(self, u, maturity: float) -> np.ndarray:
        return np.exp(self.log_cf(np.asarray(u, dtype=complex), maturity))

    def is_valid(self) -> bool:
        return True

    @classmethod
    def names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    def vector(self) -> np.ndarray:
        return np.array(astuple(self), dtype=float)

    def cumulants(self, maturity: float, h: float = 0.05) -> tuple[float, float, float]:
        """c1, c2, c4 of X from finite differences of the cumulant generating function log E[exp(s X)]."""
        s = h * np.arange(-2, 3)
        k = self.log_cf(-1j * s.astype(complex), maturity).real
        c1 = (k[3] - k[1]) / (2 * h)
        c2 = (k[3] - 2 * k[2] + k[1]) / h**2
        c4 = (k[4] - 4 * k[3] + 6 * k[2] - 4 * k[1] + k[0]) / h**4
        return float(c1), float(c2), float(c4)


@dataclass(frozen=True)
class BlackScholes(Model):
    vol: float
    LOWER: ClassVar = (0.01,)
    UPPER: ClassVar = (2.0,)

    def log_cf(self, u, maturity):
        return -0.5 * self.vol**2 * maturity * (u**2 + 1j * u)


@dataclass(frozen=True)
class Heston(Model):
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float
    LOWER: ClassVar = (1e-4, 1e-2, 1e-4, 1e-2, -0.999)
    UPPER: ClassVar = (1.0, 20.0, 1.0, 5.0, 0.999)

    def log_cf(self, u, maturity):
        params = heston.HestonParams(self.v0, self.kappa, self.theta, self.sigma, self.rho)
        with np.errstate(divide="ignore"):  # phi underflows to 0 at large u; log(0) = -inf is harmless
            return np.log(heston.characteristic_function(u, maturity, params))


@dataclass(frozen=True)
class Bates(Model):
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float
    lam: float  # jump intensity per year
    jump_mean: float  # mean of the log jump size
    jump_vol: float  # standard deviation of the log jump size
    LOWER: ClassVar = Heston.LOWER + (0.0, -0.5, 0.01)
    UPPER: ClassVar = Heston.UPPER + (5.0, 0.2, 0.5)

    def log_cf(self, u, maturity):
        diffusion = Heston(self.v0, self.kappa, self.theta, self.sigma, self.rho).log_cf(u, maturity)
        mean_jump = np.exp(self.jump_mean + 0.5 * self.jump_vol**2) - 1.0
        jumps = np.exp(1j * u * self.jump_mean - 0.5 * self.jump_vol**2 * u**2) - 1.0 - 1j * u * mean_jump
        return diffusion + self.lam * maturity * jumps


@dataclass(frozen=True)
class VarianceGamma(Model):
    sigma: float
    nu: float
    theta: float
    LOWER: ClassVar = (0.01, 1e-3, -1.0)
    UPPER: ClassVar = (1.0, 5.0, 0.5)

    def is_valid(self):
        return 1.0 - self.theta * self.nu - 0.5 * self.sigma**2 * self.nu > 0.0

    def log_cf(self, u, maturity):
        omega = np.log(1.0 - self.theta * self.nu - 0.5 * self.sigma**2 * self.nu) / self.nu
        return (1j * u * omega * maturity
                - maturity / self.nu * np.log(1.0 - 1j * u * self.theta * self.nu + 0.5 * self.sigma**2 * self.nu * u**2))


@dataclass(frozen=True)
class CGMY(Model):
    C: float
    G: float
    M: float
    Y: float
    LOWER: ClassVar = (1e-3, 0.1, 1.01, 0.05)
    UPPER: ClassVar = (50.0, 50.0, 50.0, 1.95)

    def is_valid(self):
        return abs(self.Y - 1.0) > 1e-6 and self.M > 1.0

    def log_cf(self, u, maturity):
        c, g, m, y = self.C, self.G, self.M, self.Y
        scale = c * gamma_function(-y)
        omega = -scale * ((m - 1.0) ** y - m**y + (g + 1.0) ** y - g**y)
        return maturity * (scale * ((m - 1j * u) ** y - m**y + (g + 1j * u) ** y - g**y) + 1j * u * omega)


MODELS: dict[str, type[Model]] = {
    "Black-Scholes": BlackScholes,
    "Heston": Heston,
    "Bates": Bates,
    "Variance Gamma": VarianceGamma,
    "CGMY": CGMY,
}

# Test parameters: Heston from the finite differences and Monte Carlo projects; VG from Madan, Carr, and Chang (1998);
# CGMY from Fang and Oosterlee (2008).
EXAMPLES: dict[str, Model] = {
    "Black-Scholes": BlackScholes(0.2),
    "Heston": Heston(0.04, 1.5, 0.04, 0.3, -0.9),
    "Bates": Bates(0.04, 1.5, 0.04, 0.3, -0.9, 0.5, -0.1, 0.15),
    "Variance Gamma": VarianceGamma(0.12, 0.2, -0.14),
    "CGMY": CGMY(1.0, 5.0, 5.0, 0.5),
}
