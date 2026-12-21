"""Options on a zero-coupon bond when the short rate has multiscale stochastic volatility (Fouque et al. 2011, 12.5.4).

    dr = a (r_bar - r) dt + f(Y, Z) dW,    Y fast mean-reverting, Z slowly varying

To first order, the price of a contract with payoff h(P(T, r; T0)) is Q0 + Q1. Q0 is the Vasicek price at
(a, r_bar*, sigma*). Q1 solves the Vasicek pricing equation with the source of (12.57)-(12.58),

    L_V Q1 = -H Q0,    H = V3 d^3/dx^3 + V0s d/dsigma + V0r d/dr_bar + V1s d^2/(dx dsigma) + V1r d^2/(dx dr_bar),

and the terminal value Q1(T) = h'(P0) P1(T, x; T0) of (12.109), where P1 = D P0 is the correction of the
underlying bond. For the bond, H P0 = h(tau) P0 with
    h(tau) = -V3 B^3 + (V0s - V1s B) dlogA/dsigma + (V0r - V1r B) dlogA/dr_bar,
so D(tau) is the integral of h from 0 to tau.

Section 12.2.8 of the book states that a contract other than the bond needs these 5 source parameters. Section
12.5.4 states that 6 yield-curve parameters are sufficient for the bond option, but omits the derivation, and the
further reduction of section 12.2.7 uses the form A exp(-B x) of the bond price. This module uses the 5
parameters. Its V3 follows the sign of (12.58). The yield-curve fit in multiscale_vasicek.py uses the sign of
(12.68), which is the opposite.

Early exercise and a knock-out barrier change only the boundary conditions:
  * American or Bermudan: in the exercise region of Q0 the option is worth the exercise value h(P), so Q1 is
    the correction of the exercise value, h'(P0) D P0, and not 0.
  * Knock-out when the short rate reaches a level (the bond price falls to a barrier): Q0 = Q1 = 0 there.

FastVarianceVasicek is a reference model with an exact affine bond price. Its fast limit gives sigma* = sqrt(theta)
and V3 = rho xi theta / (2 kappa).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline

from term_structure.short_rate_models.affine_one_factor import Vasicek
from term_structure.short_rate_models.pde_1d import Operator

BUMP = 1e-4  # relative bump of sigma and r_bar for the parameter derivatives
SMOOTHING_STEPS = 4


@dataclass(frozen=True)
class SourceParameters:
    """The 5 parameters of the source operator (12.58)."""
    v3: float = 0.0
    v0_sigma: float = 0.0
    v0_rate: float = 0.0
    v1_sigma: float = 0.0
    v1_rate: float = 0.0


@dataclass(frozen=True)
class FirstOrderPrice:
    leading: float
    correction: float

    @property
    def price(self) -> float:
        return self.leading + self.correction


def _log_a_derivatives(model: Vasicek, tau) -> tuple[np.ndarray, np.ndarray]:
    """d log A / d sigma and d log A / d r_bar of the Vasicek bond price A exp(-B x)."""
    a, s = model.kappa, model.sigma
    b = (1 - np.exp(-a * tau)) / a
    return -s * (b - tau) / a**2 - s * b**2 / (2 * a), b - tau


def bond_correction(model: Vasicek, s: SourceParameters, tau: float) -> float:
    """D(tau) with P1 = D P0 for the zero-coupon bond."""
    def h(t):
        b = (1 - np.exp(-model.kappa * t)) / model.kappa
        d_sigma, d_rate = _log_a_derivatives(model, t)
        return -s.v3 * b**3 + (s.v0_sigma - s.v1_sigma * b) * d_sigma + (s.v0_rate - s.v1_rate * b) * d_rate

    return float(quad(h, 0.0, tau, epsabs=1e-14, epsrel=1e-12)[0]) if tau > 0 else 0.0


def option(model: Vasicek, s: SourceParameters, r0: float, expiry: float, maturity: float, strike: float,
           is_call: bool = True, american: bool = False, exercise_times: Sequence[float] = (),
           knock_out_rate: float | None = None, points: int = 801, steps: int = 400,
           width: float = 8.0) -> FirstOrderPrice:
    """First-order price of a call or put with expiry `expiry` on the bond maturing at `maturity`.

    american: exercise at any time. exercise_times: the early exercise dates of a Bermudan option, in years
    from today. knock_out_rate: the option is worth 0 once the short rate reaches this level from below.
    """
    a, r_bar, sigma = model.kappa, model.theta, model.sigma
    spread = width * sigma / np.sqrt(2 * a)
    lower = min(r0, r_bar) - spread
    upper = knock_out_rate if knock_out_rate is not None else max(r0, r_bar) + spread
    x = np.linspace(lower, upper, points)
    h = x[1] - x[0]
    sign = 1.0 if is_call else -1.0
    variants = [model,
                Vasicek(a, r_bar, sigma * (1 - BUMP)), Vasicek(a, r_bar, sigma * (1 + BUMP)),
                Vasicek(a, r_bar - BUMP * abs(r_bar), sigma), Vasicek(a, r_bar + BUMP * abs(r_bar), sigma)]
    operators = [Operator(x, np.full(points, 0.5 * m.sigma**2), a * (m.theta - x), x.copy()) for m in variants]
    knocked = np.zeros(points, dtype=bool)
    if knock_out_rate is not None:
        knocked[-1] = True

    def payoff(bond):
        return np.maximum(sign * (bond - strike), 0.0)

    def exercise_correction(remaining):
        bond = model.bond_price(x, remaining)
        return sign * (sign * (bond - strike) > 0) * bond_correction(model, s, remaining) * bond

    def source(q):
        d_sigma = (q[2] - q[1]) / (2 * BUMP * sigma)
        d_rate = (q[4] - q[3]) / (2 * BUMP * abs(r_bar))
        third = np.gradient(np.gradient(np.gradient(q[0], h), h), h)
        return (s.v3 * third + s.v0_sigma * d_sigma + s.v0_rate * d_rate
                + s.v1_sigma * np.gradient(d_sigma, h) + s.v1_rate * np.gradient(d_rate, h))

    leading = [payoff(m.bond_price(x, maturity - expiry)) for m in variants]
    correction = exercise_correction(maturity - expiry)
    for q in [*leading, correction]:
        q[knocked] = 0.0
    dt = expiry / steps
    exercise_steps = {round((expiry - t) / dt) for t in exercise_times if 0 < t < expiry}
    source_old = np.zeros(points)
    elapsed = 0.0
    for n in range(steps):
        substeps, theta = (2, 1.0) if n < SMOOTHING_STEPS else (1, 0.5)
        for _ in range(substeps):
            elapsed += dt / substeps
            leading = [op.step(q, dt / substeps, theta=theta, pinned=knocked) for op, q in zip(operators, leading)]
            pinned, values = knocked.copy(), np.zeros(points)
            if american or (n + 1 in exercise_steps and _ == substeps - 1):
                remaining = maturity - expiry + elapsed
                obstacles = [payoff(m.bond_price(x, remaining)) for m in variants]
                leading = [np.where(knocked, 0.0, np.maximum(q, o)) for q, o in zip(leading, obstacles)]
                exercised = (leading[0] <= obstacles[0]) & (obstacles[0] > 0) & ~knocked
                pinned |= exercised
                values = np.where(exercised, exercise_correction(remaining), 0.0)
            source_new = source(leading)
            correction = operators[0].step(correction, dt / substeps, source_old, source_new, theta, pinned, values)
            source_old = source_new
    return FirstOrderPrice(float(CubicSpline(x, leading[0])(r0)), float(CubicSpline(x, correction)(r0)))


@dataclass(frozen=True)
class FastVarianceVasicek:
    """dr = a (r_bar - r) dt + sqrt(v) dW0,  dv = kappa (theta - v) dt + xi sqrt(v) dW1,  d<W0, W1> = rho dt.

    The model is affine: P(tau, r, v) = exp(alpha(tau) - B(tau) r - C(tau) v) with
        B' = 1 - a B,   C' = -B^2 / 2 - kappa C - xi^2 C^2 / 2 - rho xi B C,   alpha' = -a r_bar B - kappa theta C.
    With kappa large and xi = nu sqrt(2 kappa), the first-order approximation has sigma* = sqrt(theta) and
    V3 = rho xi theta / (2 kappa) (derivation as for fast Heston in section 10.2.1).
    """
    a: float
    r_bar: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def leading_model(self) -> Vasicek:
        return Vasicek(self.a, self.r_bar, np.sqrt(self.theta))

    def source_parameters(self) -> SourceParameters:
        return SourceParameters(v3=self.rho * self.xi * self.theta / (2 * self.kappa))

    def bond_coefficients(self, tau: float) -> tuple[float, float, float]:
        """(alpha, B, C) at time to maturity tau."""
        def rhs(_, y):
            _, b, c = y
            return [-self.a * self.r_bar * b - self.kappa * self.theta * c, 1 - self.a * b,
                    -0.5 * b**2 - self.kappa * c - 0.5 * self.xi**2 * c**2 - self.rho * self.xi * b * c]

        if tau <= 0:
            return 0.0, 0.0, 0.0
        y = solve_ivp(rhs, (0.0, tau), [0.0, 0.0, 0.0], rtol=1e-11, atol=1e-13).y[:, -1]
        return float(y[0]), float(y[1]), float(y[2])

    def bond_price(self, r, v, tau: float) -> np.ndarray:
        alpha, b, c = self.bond_coefficients(tau)
        return np.exp(alpha - b * np.asarray(r) - c * np.asarray(v))


@dataclass(frozen=True)
class RecordedPaths:
    """Values at the recorded times only, each of shape (paths, len(times)): the short rate, the variance,
    the discount factor exp(-int_0^t r ds), and the largest short rate on [0, t]."""
    times: np.ndarray
    rate: np.ndarray
    variance: np.ndarray
    discount: np.ndarray
    max_rate: np.ndarray


def common_shock_paths(m: FastVarianceVasicek, r0: float, record_times: Sequence[float], dt: float, paths: int,
                       rng: np.random.Generator) -> tuple[RecordedPaths, RecordedPaths]:
    """Paths of the reference model and of its Vasicek leading model with the same rate shocks (Euler, full
    truncation of v). The variance of the Vasicek paths is theta.

    Only the current state of each path is kept, and values are stored at `record_times` only (for example
    the expiry and the exercise dates). The memory is therefore of order paths * len(record_times), whatever
    the number of time steps.
    """
    times = np.sort(np.asarray(record_times, dtype=float))
    steps = int(np.ceil(times[-1] / dt))
    dt = times[-1] / steps
    record_steps = np.rint(times / dt).astype(int)
    root, sigma = np.sqrt(1 - m.rho**2), np.sqrt(m.theta)
    r_sv, r_v = np.full(paths, float(r0)), np.full(paths, float(r0))
    v = np.full(paths, m.theta)
    int_sv, int_v = np.zeros(paths), np.zeros(paths)
    top_sv, top_v = r_sv.copy(), r_v.copy()
    out = {key: np.empty((paths, times.size)) for key in ("r_sv", "r_v", "v", "d_sv", "d_v", "m_sv", "m_v")}
    column = 0
    for n in range(1, steps + 1):
        z0, z1 = rng.standard_normal(paths), rng.standard_normal(paths)
        positive = np.maximum(v, 0.0)
        new_sv = r_sv + m.a * (m.r_bar - r_sv) * dt + np.sqrt(positive * dt) * z0
        new_v = r_v + m.a * (m.r_bar - r_v) * dt + sigma * np.sqrt(dt) * z0
        v = v + m.kappa * (m.theta - positive) * dt + m.xi * np.sqrt(positive * dt) * (m.rho * z0 + root * z1)
        int_sv += 0.5 * dt * (r_sv + new_sv)
        int_v += 0.5 * dt * (r_v + new_v)
        r_sv, r_v = new_sv, new_v
        np.maximum(top_sv, r_sv, out=top_sv)
        np.maximum(top_v, r_v, out=top_v)
        while column < times.size and record_steps[column] == n:
            out["r_sv"][:, column], out["r_v"][:, column], out["v"][:, column] = r_sv, r_v, v
            out["d_sv"][:, column], out["d_v"][:, column] = np.exp(-int_sv), np.exp(-int_v)
            out["m_sv"][:, column], out["m_v"][:, column] = top_sv, top_v
            column += 1
    return (RecordedPaths(times, out["r_sv"], out["v"], out["d_sv"], out["m_sv"]),
            RecordedPaths(times, out["r_v"], np.full_like(out["v"], m.theta), out["d_v"], out["m_v"]))


def longstaff_schwartz(states, exercise, discount):
    """Longstaff-Schwartz cash flow of each path, discounted to today, for exercise dates j = 0, 1, ...

    states[j]: regressors (paths, k); exercise[j]: exercise value; discount[j]: exp(-int r) to date j. The
    continuation value is a cubic regression on each state, plus the cross term for 2 states. The regression and
    the cash flows use the same paths (in-sample), which is accurate enough for a difference of 2 models with
    common shocks.
    """
    cash = exercise[-1] * discount[-1]
    for j in range(len(exercise) - 2, -1, -1):
        itm = exercise[j] > 0
        x = states[j][itm]
        columns = [np.ones(len(x))] + [x[:, i] ** p for i in range(x.shape[1]) for p in (1, 2, 3)]
        if x.shape[1] > 1:
            columns.append(x[:, 0] * x[:, 1])
        basis = np.column_stack(columns)
        coefficients = np.linalg.lstsq(basis, cash[itm], rcond=None)[0]
        now = exercise[j][itm] * discount[j][itm]
        stop = now > basis @ coefficients
        cash[np.flatnonzero(itm)[stop]] = now[stop]
    return cash
