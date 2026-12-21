"""Finite difference solvers for the Black-Scholes PDE in one space dimension.

With x = ln S and tau = time to maturity, the option value u(x, tau) solves

    u_tau = 0.5 vol^2 u_xx + (r - q - 0.5 vol^2) u_x - r u,      u(x, 0) = payoff(e^x)

on a uniform x grid. The theta scheme steps from tau to tau + dt:

    (I - theta dt L) u_new = (I + (1 - theta) dt L) u_old + boundary terms

theta = 0 is explicit Euler, theta = 1 is implicit Euler, and theta = 1/2 is Crank-Nicolson.
Rannacher time-stepping replaces the first Crank-Nicolson steps with implicit half steps, which
damp the oscillations that the payoff kink causes.

American options add the constraint u >= payoff. Each step then solves a linear complementarity
problem, with projected SOR (PSOR) or with the penalty method of Forsyth and Vetzal (2002).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numba
import numpy as np
from scipy.linalg import solve_banded

from numerical_methods.lattice_methods.binomial_trees import Contract, Market

PENALTY = 1e8


class AmericanSolver(StrEnum):
    PSOR = "PSOR"
    PENALTY = "Penalty"


@dataclass(frozen=True)
class PDEResult:
    price: float
    delta: float
    gamma: float
    spots: np.ndarray  # the grid in stock price
    values: np.ndarray  # the option value on the grid at tau = maturity
    solver_iterations: int  # total PSOR sweeps or penalty iterations over all steps


def log_grid(market: Market, contract: Contract, points: int, width: float = 5.0) -> np.ndarray:
    """A uniform grid in ln S, centered on the spot, over +-width standard deviations."""
    if points % 2 == 0:
        raise ValueError("Use an odd number of points, so that the spot is a grid node.")
    half = width * market.vol * np.sqrt(contract.maturity)
    return np.log(market.spot) + np.linspace(-half, half, points)


def _boundary_values(contract: Contract, market: Market, s_low: float, s_high: float,
                     tau: float) -> tuple[float, float]:
    growth, discount = np.exp(-market.dividend * tau), np.exp(-market.rate * tau)
    if contract.is_call:
        return 0.0, s_high * growth - contract.strike * discount
    low = contract.strike - s_low if contract.american else contract.strike * discount - s_low * growth
    return low, 0.0


@numba.njit(cache=True)
def _psor(lower, diag, upper, rhs, floor, start, omega, tolerance, max_sweeps):
    """Projected SOR for the tridiagonal system with the constraint u >= floor."""
    u = start.copy()
    n = u.size
    for sweep in range(1, max_sweeps + 1):
        change = 0.0
        for i in range(n):
            residual = rhs[i] - diag[i] * u[i]
            if i > 0:
                residual -= lower[i] * u[i - 1]
            if i < n - 1:
                residual -= upper[i] * u[i + 1]
            new = max(floor[i], u[i] + omega * residual / diag[i])
            change = max(change, abs(new - u[i]))
            u[i] = new
        if change < tolerance:
            return u, sweep
    return u, max_sweeps


def solve(contract: Contract, market: Market, space_points: int, time_steps: int, theta: float = 0.5,
          rannacher_steps: int = 0, american_solver: AmericanSolver = AmericanSolver.PENALTY,
          psor_omega: float = 1.2) -> PDEResult:
    """Solve the PDE and return the price, delta, and gamma at the spot."""
    x = log_grid(market, contract, space_points)
    dx = x[1] - x[0]
    spots = np.exp(x)
    payoff = contract.payoff(spots)
    a, b, c = 0.5 * market.vol**2, market.rate - market.dividend - 0.5 * market.vol**2, -market.rate
    lo, mid, up = a / dx**2 - b / (2 * dx), -2 * a / dx**2 + c, a / dx**2 + b / (2 * dx)

    dt = contract.maturity / time_steps
    # Each entry is (step size, theta). Rannacher: 2 implicit half steps for each of the first steps.
    schedule = [(0.5 * dt, 1.0)] * (2 * rannacher_steps) + [(dt, theta)] * (time_steps - rannacher_steps)
    u = payoff.copy()
    interior = slice(1, -1)
    floor = payoff[interior]
    n = space_points - 2
    tau, iterations = 0.0, 0
    for step, th in schedule:
        tau += step
        new_low, new_high = _boundary_values(contract, market, spots[0], spots[-1], tau)
        ui = u[interior]
        explicit = ui + (1 - th) * step * (mid * ui + lo * u[:-2] + up * u[2:])
        explicit[0] += th * step * lo * new_low
        explicit[-1] += th * step * up * new_high
        if th == 0.0:
            new = explicit
            if contract.american:
                new = np.maximum(new, floor)
        else:
            lower = np.full(n, -th * step * lo)
            diag = np.full(n, 1.0 - th * step * mid)
            upper = np.full(n, -th * step * up)
            banded = np.vstack([np.r_[0.0, upper[:-1]], diag, np.r_[lower[1:], 0.0]])
            if not contract.american:
                new = solve_banded((1, 1), banded, explicit)
            elif american_solver is AmericanSolver.PSOR:
                new, sweeps = _psor(lower, diag, upper, explicit, floor, np.maximum(ui, floor),
                                    psor_omega, 1e-10, 10_000)
                iterations += sweeps
            else:
                new, active = ui, None
                for _ in range(50):
                    iterations += 1
                    now_active = new < floor
                    if active is not None and np.array_equal(now_active, active):
                        break
                    active = now_active
                    penalized = banded.copy()
                    penalized[1] += PENALTY * active
                    new = solve_banded((1, 1), penalized, explicit + PENALTY * active * floor)
        u = np.r_[new_low, new, new_high]

    centre = space_points // 2
    du = (u[centre + 1] - u[centre - 1]) / (2 * dx)
    d2u = (u[centre + 1] - 2 * u[centre] + u[centre - 1]) / dx**2
    s = spots[centre]
    return PDEResult(float(u[centre]), float(du / s), float((d2u - du) / s**2), spots, u, iterations)


def gamma_profile(result: PDEResult) -> tuple[np.ndarray, np.ndarray]:
    """Return the stock prices and gamma at every interior grid node."""
    x = np.log(result.spots)
    dx = x[1] - x[0]
    u = result.values
    du = (u[2:] - u[:-2]) / (2 * dx)
    d2u = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    s = result.spots[1:-1]
    return s, (d2u - du) / s**2
