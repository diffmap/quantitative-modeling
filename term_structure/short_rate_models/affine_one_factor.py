"""Vasicek and CIR short-rate models: bond prices, exact simulation, and estimation.

    Vasicek  dr = kappa (theta - r) dt + sigma dW          r is normal; it can be negative
    CIR      dr = kappa (theta - r) dt + sigma sqrt(r) dW  r stays positive if 2 kappa theta >= sigma^2 (Feller)

Both are affine: P(t, T) = A(tau) exp(-B(tau) r_t) with tau = T - t. Over a step dt the Vasicek rate is
normal and the CIR rate is a scaled noncentral chi-square, so both can be simulated and estimated exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import least_squares, minimize


@dataclass(frozen=True)
class Vasicek:
    kappa: float
    theta: float
    sigma: float

    def bond_price(self, r, tau) -> np.ndarray:
        tau = np.asarray(tau, dtype=float)
        b = (1 - np.exp(-self.kappa * tau)) / self.kappa
        log_a = ((self.theta - self.sigma**2 / (2 * self.kappa**2)) * (b - tau)
                 - self.sigma**2 * b**2 / (4 * self.kappa))
        return np.exp(log_a - b * r)

    def transition(self, r, dt) -> tuple[np.ndarray, float]:
        """Mean and standard deviation of r_{t+dt} given r_t."""
        decay = np.exp(-self.kappa * dt)
        return self.theta + (r - self.theta) * decay, self.sigma * np.sqrt((1 - decay**2) / (2 * self.kappa))

    def simulate(self, r0: float, dt: float, steps: int, paths: int, rng: np.random.Generator) -> np.ndarray:
        r = np.empty((paths, steps + 1))
        r[:, 0] = r0
        for k in range(steps):
            mean, std = self.transition(r[:, k], dt)
            r[:, k + 1] = mean + std * rng.standard_normal(paths)
        return r

    @classmethod
    def fit_mle(cls, rates: np.ndarray, dt: float) -> Vasicek:
        """Exact MLE: the rate is an AR(1), so least squares on r_{t+1} = c + phi r_t + e is the MLE."""
        x, y = rates[:-1], rates[1:]
        phi, c = np.polyfit(x, y, 1)
        residual_std = np.std(y - (c + phi * x))
        kappa = -np.log(phi) / dt
        return cls(kappa, c / (1 - phi), residual_std * np.sqrt(2 * kappa / (1 - phi**2)))


@dataclass(frozen=True)
class CIR:
    kappa: float
    theta: float
    sigma: float

    @property
    def feller_ratio(self) -> float:
        return 2 * self.kappa * self.theta / self.sigma**2

    def bond_price(self, r, tau) -> np.ndarray:
        tau = np.asarray(tau, dtype=float)
        h = np.sqrt(self.kappa**2 + 2 * self.sigma**2)
        growth = np.exp(h * tau) - 1
        denominator = 2 * h + (self.kappa + h) * growth
        b = 2 * growth / denominator
        a = (2 * h * np.exp((self.kappa + h) * tau / 2) / denominator) ** (2 * self.kappa * self.theta / self.sigma**2)
        return a * np.exp(-b * r)

    def _chi_square_terms(self, r, dt):
        """r_{t+dt} = scale * X with X noncentral chi-square(degrees, noncentrality)."""
        decay = np.exp(-self.kappa * dt)
        scale = self.sigma**2 * (1 - decay) / (4 * self.kappa)
        degrees = 4 * self.kappa * self.theta / self.sigma**2
        return scale, degrees, r * decay / scale

    def simulate(self, r0: float, dt: float, steps: int, paths: int, rng: np.random.Generator) -> np.ndarray:
        r = np.empty((paths, steps + 1))
        r[:, 0] = r0
        for k in range(steps):
            scale, degrees, noncentrality = self._chi_square_terms(r[:, k], dt)
            r[:, k + 1] = scale * rng.noncentral_chisquare(degrees, noncentrality)
        return r

    def simulate_euler(self, r0: float, dt: float, steps: int, paths: int, rng: np.random.Generator) -> np.ndarray:
        """Euler with full truncation: max(r, 0) in the drift and the diffusion."""
        r = np.empty((paths, steps + 1))
        r[:, 0] = r0
        for k in range(steps):
            positive = np.maximum(r[:, k], 0.0)
            r[:, k + 1] = (r[:, k] + self.kappa * (self.theta - positive) * dt
                           + self.sigma * np.sqrt(positive * dt) * rng.standard_normal(paths))
        return r

    def log_likelihood(self, rates: np.ndarray, dt: float) -> float:
        scale, degrees, noncentrality = self._chi_square_terms(rates[:-1], dt)
        return float(np.sum(stats.ncx2.logpdf(rates[1:] / scale, degrees, noncentrality) - np.log(scale)))

    @classmethod
    def fit_mle(cls, rates: np.ndarray, dt: float) -> CIR:
        """Exact MLE with the noncentral chi-square transition density, started from the Vasicek fit."""
        start = Vasicek.fit_mle(rates, dt)
        sigma0 = start.sigma / np.sqrt(max(np.mean(rates), 1e-4))

        def negative(x):
            model = cls(*np.exp(x))
            value = model.log_likelihood(rates, dt)
            return -value if np.isfinite(value) else 1e12

        fit = minimize(negative, np.log([start.kappa, max(start.theta, 1e-4), sigma0]), method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000})
        return cls(*np.exp(fit.x))


def fit_to_curve(model_class: type[Vasicek] | type[CIR], maturities: np.ndarray, zero_rates: np.ndarray,
                 sigma: float, start: tuple[float, float, float]) -> tuple[Vasicek | CIR, float]:
    """Choose (kappa, theta, r0) so that the model zero rates match today's curve, with sigma fixed
    (for example at its time-series estimate). Returns the model and r0."""
    def residuals(x):
        model = model_class(x[0], x[1], sigma)
        return -np.log(model.bond_price(x[2], maturities)) / maturities - zero_rates

    floor = -0.05 if model_class is Vasicek else 1e-5
    fit = least_squares(residuals, start, bounds=([1e-3, floor, floor], [5.0, 0.3, 0.3]))
    return model_class(fit.x[0], fit.x[1], sigma), float(fit.x[2])
