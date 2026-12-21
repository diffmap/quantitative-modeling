"""The Hull-White one-factor model, fitted exactly to today's curve.

    r_t = x_t + phi(t),   dx = -a x dt + sigma dW,   x_0 = 0

phi(t) is chosen so that the model reproduces every discount factor P(0, T) of the initial curve.
Bond prices are P(t, T) = A(t, T) exp(-B(t, T) x_t), so a zero-coupon bond option has a Black-type
formula, and a swaption is a sum of bond options (Jamshidian, 1989).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from term_structure.short_rate_models.initial_curve import SvenssonCurve


def payment_schedule(start: float, end: float, frequency: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Payment times and accrual fractions of a fixed leg from start to end."""
    times = np.arange(start + 1 / frequency, end + 1e-9, 1 / frequency)
    return times, np.full(times.size, 1 / frequency)


@dataclass(frozen=True)
class HullWhite:
    a: float
    sigma: float
    curve: SvenssonCurve

    def B(self, t, T):
        return (1 - np.exp(-self.a * (np.asarray(T) - np.asarray(t)))) / self.a

    def variance_of_integral(self, t, T):
        """Var of the integral of x from t to T given x_t (the V(t, T) of Brigo and Mercurio)."""
        tau = np.asarray(T) - np.asarray(t)
        a = self.a
        return self.sigma**2 / a**2 * (tau + 2 / a * np.exp(-a * tau) - np.exp(-2 * a * tau) / (2 * a) - 1.5 / a)

    def A(self, t, T):
        p = self.curve.discount
        v = self.variance_of_integral
        return p(T) / p(t) * np.exp(0.5 * (v(t, T) - v(0, T) + v(0, t)))

    def bond_price(self, t, T, x):
        return self.A(t, T) * np.exp(-self.B(t, T) * x)

    def bond_option(self, expiry: float, maturity: float, strike, is_call: bool):
        """European option at `expiry` on the zero-coupon bond that matures at `maturity`."""
        p = self.curve.discount
        vol = self.sigma * np.sqrt((1 - np.exp(-2 * self.a * expiry)) / (2 * self.a)) * self.B(expiry, maturity)
        h = np.log(p(maturity) / (strike * p(expiry))) / vol + vol / 2
        if is_call:
            return p(maturity) * norm.cdf(h) - strike * p(expiry) * norm.cdf(h - vol)
        return strike * p(expiry) * norm.cdf(vol - h) - p(maturity) * norm.cdf(-h)

    def swaption(self, expiry: float, end: float, fixed_rate: float, payer: bool, frequency: int = 1) -> float:
        """European swaption by Jamshidian's decomposition: a payer swaption is a put on a coupon bond."""
        times, accruals = payment_schedule(expiry, end, frequency)
        cashflows = fixed_rate * accruals
        cashflows[-1] += 1.0

        def coupon_bond(x):
            return float(np.sum(cashflows * self.bond_price(expiry, times, x))) - 1.0

        x_star = brentq(coupon_bond, -1.0, 1.0)
        strikes = self.bond_price(expiry, times, x_star)
        options = self.bond_option(expiry, times, strikes, is_call=not payer)
        return float(np.sum(cashflows * options))

    def simulate(self, times: np.ndarray, paths: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Exact joint simulation of x and the discount factor D(0, t) = exp(-integral of r) on `times`.
        Returns (x, discount), each of shape (paths, len(times)); times[0] must be 0."""
        a, s = self.a, self.sigma
        x = np.zeros((paths, times.size))
        integral = np.zeros((paths, times.size))
        for k in range(1, times.size):
            dt = times[k] - times[k - 1]
            e = np.exp(-a * dt)
            var_x = s**2 / (2 * a) * (1 - e**2)
            var_i = float(self.variance_of_integral(0.0, dt))
            cov = s**2 / (2 * a**2) * (1 - e) ** 2
            z1, z2 = rng.standard_normal(paths), rng.standard_normal(paths)
            shock_x = np.sqrt(var_x) * z1
            shock_i = cov / np.sqrt(var_x) * z1 + np.sqrt(max(var_i - cov**2 / var_x, 0.0)) * z2
            x[:, k] = x[:, k - 1] * e + shock_x
            integral[:, k] = integral[:, k - 1] + x[:, k - 1] * (1 - e) / a + shock_i
        # exp(-integral of phi from 0 to t) = P(0, t) exp(-V(0, t) / 2)
        deterministic = self.curve.discount(times) * np.exp(-0.5 * self.variance_of_integral(0.0, times))
        return x, deterministic * np.exp(-integral)
