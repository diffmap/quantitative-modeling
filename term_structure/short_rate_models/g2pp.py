"""The G2++ two-factor Gaussian model (Brigo and Mercurio, 2006, chapter 4.2).

    r_t = x_t + y_t + phi(t)
    dx = -a x dt + sigma dW1,   dy = -b y dt + eta dW2,   corr(dW1, dW2) = rho

With 2 factors, rates of different maturities are not perfectly correlated. A negative rho and 2
different speeds a and b make short and long rates move partly apart, which a one-factor model cannot do.
The European swaption price is a one-dimensional integral over x (Brigo and Mercurio, eq. 4.31). The
integral uses Gauss-Hermite nodes, and the inner root y_bar(x) uses a vectorized Newton iteration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from term_structure.short_rate_models.hull_white import payment_schedule
from term_structure.short_rate_models.initial_curve import SvenssonCurve

HERMITE_NODES, HERMITE_WEIGHTS = np.polynomial.hermite_e.hermegauss(64)  # weight exp(-z^2 / 2)


def _b(k: float, tau):
    return (1 - np.exp(-k * np.asarray(tau))) / k


@dataclass(frozen=True)
class G2PP:
    a: float
    sigma: float
    b: float
    eta: float
    rho: float
    curve: SvenssonCurve

    def V(self, t, T):
        tau = np.asarray(T) - np.asarray(t)
        a, b, s, e, r = self.a, self.b, self.sigma, self.eta, self.rho

        def single(k, vol):
            return vol**2 / k**2 * (tau + 2 / k * np.exp(-k * tau) - np.exp(-2 * k * tau) / (2 * k) - 1.5 / k)

        cross = 2 * r * s * e / (a * b) * (tau + (np.exp(-a * tau) - 1) / a + (np.exp(-b * tau) - 1) / b
                                           - (np.exp(-(a + b) * tau) - 1) / (a + b))
        return single(a, s) + single(b, e) + cross

    def A(self, t, T):
        p = self.curve.discount
        return p(T) / p(t) * np.exp(0.5 * (self.V(t, T) - self.V(0, T) + self.V(0, t)))

    def bond_price(self, t, T, x, y):
        return self.A(t, T) * np.exp(-_b(self.a, np.asarray(T) - t) * x - _b(self.b, np.asarray(T) - t) * y)

    def swaption(self, expiry: float, end: float, fixed_rate: float, payer: bool, frequency: int = 1) -> float:
        a, b, s, e, r, T = self.a, self.b, self.sigma, self.eta, self.rho, expiry
        times, accruals = payment_schedule(expiry, end, frequency)
        c = fixed_rate * accruals
        c[-1] += 1.0
        omega = 1.0 if payer else -1.0

        mu_x = (-(s**2 / a**2 + r * s * e / (a * b)) * (1 - np.exp(-a * T)) + s**2 / (2 * a**2) * (1 - np.exp(-2 * a * T))
                + r * s * e / (b * (a + b)) * (1 - np.exp(-(a + b) * T)))
        mu_y = (-(e**2 / b**2 + r * s * e / (a * b)) * (1 - np.exp(-b * T)) + e**2 / (2 * b**2) * (1 - np.exp(-2 * b * T))
                + r * s * e / (a * (a + b)) * (1 - np.exp(-(a + b) * T)))
        sd_x = s * np.sqrt((1 - np.exp(-2 * a * T)) / (2 * a))
        sd_y = e * np.sqrt((1 - np.exp(-2 * b * T)) / (2 * b))
        rho_xy = r * s * e / ((a + b) * sd_x * sd_y) * (1 - np.exp(-(a + b) * T))
        root = np.sqrt(1 - rho_xy**2)

        x = mu_x + sd_x * HERMITE_NODES  # (nodes,)
        ba, bb = _b(a, times - T), _b(b, times - T)  # (payments,)
        lam = c * self.A(T, times) * np.exp(-np.outer(x, ba))  # (nodes, payments)

        # y_bar(x): sum_i lam_i exp(-bb_i y) = 1. The left side falls and is convex in y, so Newton
        # started below the root increases monotonically to it.
        y_bar = np.full(x.size, -1.0)
        for _ in range(100):
            terms = lam * np.exp(-np.outer(y_bar, bb))
            value, slope = terms.sum(axis=1) - 1.0, -(terms * bb).sum(axis=1)
            step = value / slope
            y_bar = y_bar - step
            if np.max(np.abs(step)) < 1e-14:
                break

        h1 = (y_bar - mu_y) / (sd_y * root) - rho_xy * (x - mu_x) / (sd_x * root)
        h2 = h1[:, None] + bb * sd_y * root
        kappa = -bb * (mu_y - 0.5 * root**2 * sd_y**2 * bb + rho_xy * sd_y * (x[:, None] - mu_x) / sd_x)
        inner = norm.cdf(-omega * h1) - np.sum(lam * np.exp(kappa) * norm.cdf(-omega * h2), axis=1)
        integral = np.sum(HERMITE_WEIGHTS * inner) / np.sqrt(2 * np.pi)
        return float(omega * self.curve.discount(T) * integral)
