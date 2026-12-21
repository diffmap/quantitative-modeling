"""Vasicek bond prices and yields with multiscale stochastic volatility (Fouque et al. 2011, section 12.2).

    dr = a (r_inf - r) dt + f(Y, Z) dW0,    Y fast mean-reverting (eps), Z slowly varying (delta)

To first order in sqrt(eps) and sqrt(delta), the zero-coupon bond price is a Vasicek price at the reduced
parameters (sigma~*, r~*) of (12.63)-(12.64), multiplied by a deterministic factor (12.67):

    P(tau) = (1 + D(tau)) A*(tau; sigma~*, r~*) exp(-B(tau) r),          B(tau) = (1 - e^{-a tau}) / a
    dD/dtau = -(tau V0 + tau B(tau) V1 - B(tau)^3 V3),   D(0) = 0

V0 and V1 are the slow-scale parameters V~0,r,sigma and V~1,r,sigma. V3 is the combined parameter V~3^eps,delta.
The yield is R(tau) = -log P(tau) / tau. At short maturities D is approximately -V0 tau^2 / 2. At long
maturities D grows like tau^2, so the correction to the yield grows linearly in tau.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from term_structure.short_rate_models.affine_one_factor import Vasicek


@dataclass(frozen=True)
class MultiscaleVasicek:
    a: float  # speed of mean reversion of the short rate
    r_star: float  # reduced rate level r~*
    sigma_star: float  # reduced volatility sigma~*
    v0: float
    v1: float
    v3: float

    @property
    def leading_order(self) -> Vasicek:
        return Vasicek(self.a, self.r_star, self.sigma_star)

    def correction(self, tau) -> np.ndarray:
        """D(tau), the closed-form integral of (12.68)."""
        tau = np.asarray(tau, dtype=float)
        a = self.a
        b = (1.0 - np.exp(-a * tau)) / a
        integral_tau = tau**2 / 2.0
        integral_tau_b = tau**2 / (2.0 * a) - (b * (a * tau + 1.0) - tau) / a**2
        integral_b3 = (tau - b) / a**3 - b**2 / (2.0 * a**2) - b**3 / (3.0 * a)
        return -self.v0 * integral_tau - self.v1 * integral_tau_b + self.v3 * integral_b3

    def bond_price(self, r, tau) -> np.ndarray:
        return (1.0 + self.correction(tau)) * self.leading_order.bond_price(r, tau)

    def zero_rate(self, r, tau) -> np.ndarray:
        return -np.log(self.bond_price(r, tau)) / np.asarray(tau, dtype=float)


PENALTY_WEIGHT = 10.0  # residual per unit of |D| above the limit; zero-rate residuals are about 1e-3


def fit_to_curve(maturities: np.ndarray, zero_rates: np.ndarray, sigma_star: float,
                 start: tuple[float, float, float], max_correction: float = 0.05) -> tuple[MultiscaleVasicek, float]:
    """Choose (a, r~*, r0, V0, V1, V3) so that the model zero rates match today's curve, with sigma~* fixed,
    as in affine_one_factor.fit_to_curve. Returns the model and r0.

    The expansion is valid only when |D(tau)| is small. Without a limit, the fit uses D as a free curve
    shape: on GSW curves it gives |D| above 1, and then (1 + D) can be negative. A penalty keeps
    |D| <= max_correction at the quoted maturities. start must be the Vasicek fit (kappa, theta, r0).
    There D = 0, so the start is feasible and the fit cannot be worse than Vasicek."""
    def model(x) -> MultiscaleVasicek:
        return MultiscaleVasicek(x[0], x[1], sigma_star, *x[3:])

    def residuals(x):
        m = model(x)
        with np.errstate(invalid="ignore"):
            error = m.zero_rate(x[2], maturities) - zero_rates
        excess = np.maximum(np.abs(m.correction(maturities)) - max_correction, 0.0)
        return np.concatenate([np.where(np.isfinite(error), error, 1.0), PENALTY_WEIGHT * excess])

    lower = [1e-3, -0.05, -0.05, -0.05, -0.05, -0.05]
    upper = [5.0, 0.3, 0.3, 0.05, 0.05, 0.05]
    fit = least_squares(residuals, np.clip([*start, 0.0, 0.0, 0.0], lower, upper), bounds=(lower, upper),
                        x_scale="jac")
    return model(fit.x), float(fit.x[2])
