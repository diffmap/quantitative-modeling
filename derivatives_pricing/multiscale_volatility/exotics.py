"""First-order multiscale prices of binary, barrier, and Asian options (Fouque et al. 2011, chapter 6).

The leading price P0 solves the Black-Scholes equation of the contract at the volatility sigma*. The
correction P1 solves the same equation with a source and a zero terminal value (4.65), (6.5):

    L P1 = -H P0,      H = 2 V0 d/dsigma + 2 V1 D1 d/dsigma + V3 D1 D2,      D_k = x^k d^k/dx^k

For a European payoff the solution is P1 = tau (V0 + V1 D1) dP0/dsigma + tau V3 D1 D2 P0 (equation 5.4). A
barrier adds the condition P1 = 0 at the barrier. An Asian option adds the term x dP/dI to L. The same
group parameters (sigma*, V0, V1, V3) from the European smile price all 3 contracts.

  * binary_call: the closed form of 5.4 for the payoff Q 1{x > K} (section 6.1).
  * log_price_pde: the source problem on a grid in log x, for any European payoff, with an optional
    down-and-out barrier (section 6.2).
  * down_and_out_call_book: the decomposition (6.8)-(6.15) of the book, P1 = P_A + P_C + P_D, with P_D from the
    first-passage integral (6.13). For the V3 term near the barrier it is more accurate than the grid: the grid
    error is of first order in the grid step, because the third derivative is one-sided at the barrier.
  * american_put: the same source problem in the continuation region of the Black-Scholes American put at
    sigma*, with P1 = 0 on its exercise boundary (chapter 7, (7.17)-(7.18)).
  * average_strike_call: the payoff (X_T - I_T / T)+ with I_T the integral of X (section 6.3). With
    P = x u(t, I / x) the equation has one space variable. The book shows the fast correction only. The
    slow terms use the same source H.

The derivatives d/dsigma are central differences of 3 leading solutions. The first 4 time steps are
implicit Euler half steps (Rannacher), so the kink or jump of the payoff does not cause oscillations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.stats import norm

from derivatives_pricing.multiscale_volatility.perturbation import GroupParameters
from qmcore.heston import HestonParams
from term_structure.short_rate_models.pde_1d import Operator

SIGMA_BUMP = 1e-4
SMOOTHING_STEPS = 4


@dataclass(frozen=True)
class FirstOrderPrice:
    leading: float
    correction: float

    @property
    def price(self) -> float:
        return self.leading + self.correction


def binary_call(spot, strike, maturity, rate, dividend, p: GroupParameters, payout: float = 1.0) -> FirstOrderPrice:
    """Cash-or-nothing call, payoff Q 1{x > K}. Equation 5.4 applied to P0 = Q exp(-r tau) N(d2)."""
    s, tau = p.sigma_star, maturity
    d1 = (np.log(spot / strike) + (rate - dividend + 0.5 * s**2) * tau) / (s * np.sqrt(tau))
    d2 = d1 - s * np.sqrt(tau)
    scale = payout * np.exp(-rate * tau) * norm.pdf(d2)
    correction = -scale * (tau * p.v0 * d1 / s
                           + (1 - d1 * d2) * (p.v1 * np.sqrt(tau) / s**2 + p.v3 / (s**3 * np.sqrt(tau))))
    return FirstOrderPrice(float(payout * np.exp(-rate * tau) * norm.cdf(d2)), float(correction))


def _first_order(make_operator: Callable[[float], Operator], terminal: np.ndarray,
                 d1: Callable[[np.ndarray], np.ndarray], d2: Callable[[np.ndarray], np.ndarray],
                 p: GroupParameters, maturity: float, steps: int,
                 obstacle: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """March P0 at sigma* and sigma* (1 +- SIGMA_BUMP) together with P1. Returns (P0, P1) at maturity.

    With an obstacle (American exercise), each P0 is projected onto max(P0, obstacle) after each step, and P1
    is 0 where the P0 at sigma* is exercised (7.14), (7.15).
    """
    sigmas = p.sigma_star * np.array([1 - SIGMA_BUMP, 1.0, 1 + SIGMA_BUMP])
    operators = [make_operator(s) for s in sigmas]

    def source(leading):
        vega = (leading[2] - leading[0]) / (2 * SIGMA_BUMP * p.sigma_star)
        return 2 * p.v0 * vega + 2 * p.v1 * d1(vega) + p.v3 * d1(d2(leading[1]))

    leading = [terminal.astype(float).copy() for _ in sigmas]
    correction = np.zeros_like(leading[0])
    source_old = np.zeros_like(correction)
    dt = maturity / steps
    for n in range(steps):
        substeps, theta = (2, 1.0) if n < SMOOTHING_STEPS else (1, 0.5)
        for _ in range(substeps):
            leading = [op.step(u, dt / substeps, theta=theta) for op, u in zip(operators, leading)]
            exercised = None
            if obstacle is not None:
                leading = [np.maximum(u, obstacle) for u in leading]
                exercised = (leading[1] <= obstacle) & (obstacle > 0)
            source_new = source(leading)
            correction = operators[1].step(correction, dt / substeps, source_old, source_new, theta, exercised)
            source_old = source_new
    return leading[1], correction


def log_price_pde(spot, payoff: Callable[[np.ndarray], np.ndarray], maturity, rate, dividend, p: GroupParameters,
                  barrier: float | None = None, points: int = 801, steps: int = 400,
                  width: float = 7.0) -> FirstOrderPrice:
    """First-order price on a grid in xi = log x. With a barrier, P0 = P1 = 0 at x = barrier."""
    spread = width * p.sigma_star * np.sqrt(maturity)
    lower = np.log(barrier) if barrier is not None else np.log(spot) - spread
    xi = np.linspace(lower, np.log(spot) + spread, points)
    h = xi[1] - xi[0]

    def make_operator(s):
        return Operator(xi, np.full(points, 0.5 * s**2), np.full(points, rate - dividend - 0.5 * s**2),
                        np.full(points, float(rate)), lower_value=0.0 if barrier is not None else None)

    def d1(w):
        return np.gradient(w, h)

    def d2(w):
        return np.gradient(np.gradient(w, h), h) - np.gradient(w, h)

    terminal = payoff(np.exp(xi))
    if barrier is not None:
        terminal[0] = 0.0
    leading, correction = _first_order(make_operator, terminal, d1, d2, p, maturity, steps)
    at_spot = np.log(spot)
    return FirstOrderPrice(float(CubicSpline(xi, leading)(at_spot)), float(CubicSpline(xi, correction)(at_spot)))


def american_put(spot, strike, maturity, rate, dividend, p: GroupParameters, points: int = 801, steps: int = 800,
                 width: float = 7.0) -> FirstOrderPrice:
    """American put (chapter 7). P0 is the Black-Scholes American put at sigma*, found by Crank-Nicolson with
    projection onto the payoff. P1 solves the source problem in the continuation region and is 0 on the
    exercise boundary x0(t) of P0 and in the exercise region."""
    spread = width * p.sigma_star * np.sqrt(maturity)
    xi = np.linspace(np.log(spot) - spread, np.log(spot) + spread, points)
    h = xi[1] - xi[0]

    def make_operator(s):
        return Operator(xi, np.full(points, 0.5 * s**2), np.full(points, rate - dividend - 0.5 * s**2),
                        np.full(points, float(rate)))

    def d1(w):
        return np.gradient(w, h)

    def d2(w):
        return np.gradient(np.gradient(w, h), h) - np.gradient(w, h)

    payoff = np.maximum(strike - np.exp(xi), 0.0)
    leading, correction = _first_order(make_operator, payoff, d1, d2, p, maturity, steps, obstacle=payoff)
    at_spot = np.log(spot)
    return FirstOrderPrice(float(CubicSpline(xi, leading)(at_spot)), float(CubicSpline(xi, correction)(at_spot)))


def down_and_out_call_book(spot, strike, barrier, maturity, rate, p: GroupParameters) -> FirstOrderPrice:
    """Down-and-out call by the decomposition of section 6.2 (6.8)-(6.15). No dividend, as in the book.

    P1 = P_A + P_C + P_D with
      P_A = tau H P0. It solves L P_A = -H P0 - tau sigma (2 V0 D2 + 2 V1 D1 D2) P0.
      P_C = -tau^2 / 2 sigma (2 V0 D2 + 2 V1 D1 D2) P0. It removes the second source, because D2 P0 and D1 D2 P0
            solve the Black-Scholes equation.
      P_D solves the Black-Scholes equation with P_D = 0 at expiry and P_D = g(t) = -(P_A + P_C) at the barrier.
    With k = 2 r / sigma^2 and P_D = x^((1 - k) / 2) exp(-sigma^2 (1 + k)^2 (T - t) / 8) u(t, log x), u solves the
    heat equation, and (6.13) gives u as an integral of its barrier value against the first-passage density.
    P0 is the closed-form barrier price. Its derivatives in log x and sigma are central differences.
    """
    from derivatives_pricing.exotic_options import analytic

    s, k = p.sigma_star, 2 * rate / p.sigma_star**2
    h_x, h_s = 1e-3, 1e-4

    def leading(x, tau, sigma=s):
        return analytic.down_and_out_call(x, strike, barrier, tau, rate, 0.0, sigma)

    def operators(x, tau):
        """(dP0/dsigma, D1 dP0/dsigma, D2 P0, D1 D2 P0) at x and time to expiry tau, with D1 = d/dlog x."""
        xi = np.log(x) + h_x * np.arange(-2, 3)
        values = leading(np.exp(xi), tau)
        vega = (leading(np.exp(xi), tau, s + h_s) - leading(np.exp(xi), tau, s - h_s)) / (2 * h_s)
        first = (values[3] - values[1]) / (2 * h_x)
        second = (values[3] - 2 * values[2] + values[1]) / h_x**2
        third = (values[4] - 2 * values[3] + 2 * values[1] - values[0]) / (2 * h_x**3)
        return vega[2], (vega[3] - vega[1]) / (2 * h_x), second - first, third - second

    def a_plus_c(x, tau):
        vega, d1_vega, d2, d1d2 = operators(x, tau)
        p_a = tau * (2 * p.v0 * vega + 2 * p.v1 * d1_vega + p.v3 * d1d2)
        p_c = -0.5 * tau**2 * s * (2 * p.v0 * d2 + 2 * p.v1 * d1d2)
        return p_a + p_c

    def boundary(t):
        """g~(t) of (6.12): the barrier value -(P_A + P_C) in the variables of the heat equation."""
        tau = maturity - t
        if tau <= 0:
            return 0.0
        return -a_plus_c(barrier, tau) * np.exp(s**2 * (1 + k) ** 2 * tau / 8) * barrier ** ((k - 1) / 2)

    distance = np.log(spot) - np.log(barrier)

    def integrand(t):
        return distance / t**1.5 * np.exp(-(distance**2) / (2 * s**2 * t)) * boundary(t)

    u = quad(integrand, 0.0, maturity, epsabs=1e-12, epsrel=1e-8, limit=200)[0] / (s * np.sqrt(2 * np.pi))
    p_d = spot ** ((1 - k) / 2) * np.exp(-(s**2) * (1 + k) ** 2 * maturity / 8) * u
    return FirstOrderPrice(float(leading(spot, maturity)), float(a_plus_c(spot, maturity) + p_d))


def down_and_out_call(spot, strike, barrier, maturity, rate, dividend, p: GroupParameters,
                      points: int = 801, steps: int = 400) -> FirstOrderPrice:
    """Down-and-out call with a continuously monitored barrier below the strike (section 6.2)."""
    return log_price_pde(spot, lambda x: np.maximum(x - strike, 0.0), maturity, rate, dividend, p,
                         barrier=barrier, points=points, steps=steps)


@dataclass(frozen=True)
class PathSummary:
    """For each path: the final price, the minimum price, and the time average (trapezoid rule) of the price."""
    terminal: np.ndarray
    minimum: np.ndarray
    average: np.ndarray


def common_shock_paths(h: HestonParams, sigma_star: float, spot, rate, maturity, steps: int, paths: int,
                       rng: np.random.Generator) -> tuple[PathSummary, PathSummary]:
    """Heston paths (Euler, full truncation) and Black-Scholes paths at sigma_star with the same stock shocks.

    The difference of 2 payoff means estimates the price difference Heston - Black-Scholes, which the
    correction P1 predicts, with a much smaller variance than either mean. Only the running minimum and the
    running sum are kept, so the memory does not grow with the number of steps.
    """
    dt = maturity / steps
    log_h, log_b = np.full(paths, np.log(spot)), np.full(paths, np.log(spot))
    v = np.full(paths, h.v0)
    low_h, low_b = np.full(paths, float(spot)), np.full(paths, float(spot))
    sum_h, sum_b = np.full(paths, 0.5 * spot), np.full(paths, 0.5 * spot)
    root = np.sqrt(1 - h.rho**2)
    for n in range(steps):
        z1, z2 = rng.standard_normal(paths), rng.standard_normal(paths)
        positive = np.maximum(v, 0.0)
        log_h += (rate - 0.5 * positive) * dt + np.sqrt(positive * dt) * z1
        log_b += (rate - 0.5 * sigma_star**2) * dt + sigma_star * np.sqrt(dt) * z1
        v += h.kappa * (h.theta - positive) * dt + h.sigma * np.sqrt(positive * dt) * (h.rho * z1 + root * z2)
        x_h, x_b = np.exp(log_h), np.exp(log_b)
        np.minimum(low_h, x_h, out=low_h)
        np.minimum(low_b, x_b, out=low_b)
        weight = 0.5 if n == steps - 1 else 1.0
        sum_h += weight * x_h
        sum_b += weight * x_b
    return (PathSummary(np.exp(log_h), low_h, sum_h / steps), PathSummary(np.exp(log_b), low_b, sum_b / steps))


def average_strike_call(spot, maturity, rate, dividend, p: GroupParameters, points: int = 801, steps: int = 400,
                        max_ratio: float = 4.0) -> FirstOrderPrice:
    """Payoff (X_T - I_T / T)+ with I_t the integral of X from 0 to t, priced at t = 0 (section 6.3).

    With P = x u(t, xi), xi = I / x, the pricing equation is
        u_t + 0.5 sigma^2 xi^2 u_xixi + (1 - (r - q) xi) u_xi - q u = 0,      u(T, xi) = (1 - xi / T)+,
    and D1 (x w) = x (w - xi w'), D2 (x w) = x xi^2 w''. At t = 0, I = 0, so P = spot u(0, 0).
    """
    xi = np.linspace(0.0, max_ratio * maturity, points)
    h = xi[1] - xi[0]

    def make_operator(s):
        return Operator(xi, 0.5 * s**2 * xi**2, 1 - (rate - dividend) * xi, np.full(points, float(dividend)))

    def d1(w):
        return w - xi * np.gradient(w, h)

    def d2(w):
        return xi**2 * np.gradient(np.gradient(w, h), h)

    leading, correction = _first_order(make_operator, np.maximum(1 - xi / maturity, 0.0), d1, d2, p, maturity, steps)
    return FirstOrderPrice(float(spot * leading[0]), float(spot * correction[0]))
