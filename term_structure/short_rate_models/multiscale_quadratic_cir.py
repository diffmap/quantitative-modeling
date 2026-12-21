"""Quadratic Gaussian and CIR bond prices with multiscale stochastic volatility (Fouque et al. 2011, 12.3-12.4).

Quadratic model   r = X^2,  dX = -kappa X dt + f(Y, Z) dW            P0 = A(tau) exp(-B(tau) x^2)
CIR model         dr = kappa (r* - r) dt + sqrt(r) f(Y, Z) dW          P0 = A(tau) exp(-B(tau) x)

The leading-order price P0 uses the effective volatility sigma_bar. The fast and slow corrections solve
the constant-volatility pricing equation with a source and a zero terminal condition:

    quadratic (12.82), (12.84)   L_Q P1 = -V3 d^3 P0/dx^3          L_Q P01 = -V1~ d^2 P0/(dx dsigma)
    CIR (section 12.4)           L_CIR P1 = -x V3 d^3 P0/dx^3      L_CIR P01 = -x V1~ d^2 P0/(dx dsigma)

V1~ = sigma_bar'(z) V1 turns the z-derivative into a sigma-derivative. A polynomial ansatz in x turns each
problem into linear ODEs in tau for the correction factors:

    quadratic   P1 + P01 = (x D1 + x^3 D3) P0     (12.85)-(12.88), one set of factors for each scale
    CIR         P1 + P01 = (D0 + D1 x + D2 x^2) P0    (12.98)

The factors need dB/dsigma and dlog(A)/dsigma. This module integrates them as part of the same ODE system.
The book states the ODE right-hand sides with signs that the PDF text does not show clearly. The
right-hand sides below come from the ansatz and the source terms above. The tests check them against a
finite difference solution of the source problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

ODE_TOLERANCE = 1e-11


@dataclass(frozen=True)
class QuadraticGaussian:
    kappa: float
    sigma: float

    def b(self, tau) -> np.ndarray:
        """Solution of the Riccati equation dB/dtau = 1 - 2 kappa B - 2 sigma^2 B^2, B(0) = 0."""
        tau = np.asarray(tau, dtype=float)
        h = np.sqrt(self.kappa**2 + 2 * self.sigma**2)
        growth = np.expm1(2 * h * tau)
        return growth / ((h + self.kappa) * growth + 2 * h)

    def log_a(self, tau) -> np.ndarray:
        """Solution of dlog(A)/dtau = -sigma^2 B, A(0) = 1."""
        tau = np.asarray(tau, dtype=float)
        h = np.sqrt(self.kappa**2 + 2 * self.sigma**2)
        return 0.5 * ((h + self.kappa) * tau + np.log(2 * h)
                      - np.log((h + self.kappa) * np.expm1(2 * h * tau) + 2 * h))

    def bond_price(self, x, tau) -> np.ndarray:
        return np.exp(self.log_a(tau) - self.b(tau) * np.asarray(x, dtype=float) ** 2)


@dataclass(frozen=True)
class QuadraticCorrections:
    tau: np.ndarray
    d1_fast: np.ndarray
    d3_fast: np.ndarray
    d1_slow: np.ndarray
    d3_slow: np.ndarray

    def factor(self, x) -> np.ndarray:
        """1 + x (D1 fast + D1 slow) + x^3 (D3 fast + D3 slow), the ratio of the corrected price to P0."""
        x = np.asarray(x, dtype=float)[..., None]
        return 1 + x * (self.d1_fast + self.d1_slow) + x**3 * (self.d3_fast + self.d3_slow)


def quadratic_corrections(model: QuadraticGaussian, v3: float, v1_tilde: float, tau: np.ndarray) -> QuadraticCorrections:
    k, s = model.kappa, model.sigma

    def rhs(_, y):
        b, _, b_s, log_a_s, d1e, d3e, d1d, d3d = y
        decay = -2 * s**2 * b - k
        return [1 - 2 * k * b - 2 * s**2 * b**2,
                -(s**2) * b,
                -4 * s * b**2 - 4 * s**2 * b * b_s - 2 * k * b_s,
                -2 * s * b - s**2 * b_s,
                decay * d1e + 3 * s**2 * d3e + 12 * v3 * b**2,
                3 * decay * d3e - 8 * v3 * b**3,
                decay * d1d + 3 * s**2 * d3d - 2 * v1_tilde * (b_s + b * log_a_s),
                3 * decay * d3d + 2 * v1_tilde * b * b_s]

    tau = np.asarray(tau, dtype=float)
    path = solve_ivp(rhs, (0.0, tau.max()), np.zeros(8), t_eval=tau, rtol=ODE_TOLERANCE, atol=ODE_TOLERANCE).y
    return QuadraticCorrections(tau, *path[4:])


@dataclass(frozen=True)
class CIRCorrections:
    tau: np.ndarray
    d0: np.ndarray
    d1: np.ndarray
    d2: np.ndarray

    def factor(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)[..., None]
        return 1 + self.d0 + self.d1 * x + self.d2 * x**2


def cir_corrections(kappa: float, r_star: float, sigma: float, v3: float, v1_tilde: float,
                    tau: np.ndarray) -> CIRCorrections:
    """Factors of the ansatz (12.98) for the CIR model at effective volatility sigma."""
    def rhs(_, y):
        b, _, b_s, log_a_s, _, d1, d2 = y
        decay = kappa + sigma**2 * b
        return [1 - kappa * b - 0.5 * sigma**2 * b**2,
                -kappa * r_star * b,
                -sigma * b**2 - sigma**2 * b * b_s - kappa * b_s,
                -kappa * r_star * b_s,
                kappa * r_star * d1,
                -decay * d1 + (2 * kappa * r_star + sigma**2) * d2 - v3 * b**3 - v1_tilde * (b_s + b * log_a_s),
                -2 * decay * d2 + v1_tilde * b * b_s]

    tau = np.asarray(tau, dtype=float)
    path = solve_ivp(rhs, (0.0, tau.max()), np.zeros(7), t_eval=tau, rtol=ODE_TOLERANCE, atol=ODE_TOLERANCE).y
    return CIRCorrections(tau, *path[4:])
