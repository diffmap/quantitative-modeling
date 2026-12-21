"""Theta-scheme solver for a one-factor pricing equation in time to maturity tau.

    du/dtau = 0.5 s(x)^2 u_xx + m(x) u_x - k(x) u + q(tau, x),     u(0, x) = terminal(x)

At the 2 ends of the grid the second derivative is set to zero (linear extrapolation), which is the usual
condition for bond and bond-option prices on a wide grid. A fixed value at the lower end replaces this
condition when the contract has a barrier there.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import solve_banded


class Operator:
    """The tridiagonal right-hand side 0.5 s^2 u_xx + m u_x - k u on the uniform grid x."""

    def __init__(self, x: np.ndarray, half_variance: np.ndarray, drift: np.ndarray, kill: np.ndarray,
                 lower_value: float | None = None):
        h = x[1] - x[0]
        self.lower_value = lower_value
        self.lower = half_variance / h**2 - drift / (2 * h)
        self.upper = half_variance / h**2 + drift / (2 * h)
        self.diag = -2 * half_variance / h**2 - kill
        self.lower[-1], self.diag[-1], self.upper[-1] = -drift[-1] / h, -kill[-1] + drift[-1] / h, 0.0
        self.lower[0], self.diag[0], self.upper[0] = 0.0, -kill[0] - drift[0] / h, drift[0] / h

    def apply(self, u: np.ndarray) -> np.ndarray:
        out = self.diag * u
        out[1:] += self.lower[1:] * u[:-1]
        out[:-1] += self.upper[:-1] * u[1:]
        return out

    def step(self, u: np.ndarray, dt: float, source_old=0.0, source_new=0.0, theta: float = 0.5,
             pinned: np.ndarray | None = None, pinned_values=0.0) -> np.ndarray:
        """One step of (u_new - u) / dt = theta (L u_new + q_new) + (1 - theta) (L u + q_old).

        theta = 0.5 is Crank-Nicolson. theta = 1 is implicit Euler, which damps the oscillations that a kink in
        the terminal value causes in the first Crank-Nicolson steps. At the nodes in the boolean mask `pinned`,
        u_new is `pinned_values` (a number or an array on the grid), for example the exercise value in the
        exercise region of an American option.
        """
        banded = np.zeros((3, u.size))
        banded[0, 1:] = -theta * dt * self.upper[:-1]
        banded[1] = 1 - theta * dt * self.diag
        banded[2, :-1] = -theta * dt * self.lower[1:]
        rhs = u + (1 - theta) * dt * self.apply(u) + dt * (theta * source_new + (1 - theta) * source_old)
        if self.lower_value is not None:
            banded[1, 0], banded[0, 1], rhs[0] = 1.0, 0.0, self.lower_value
        if pinned is not None:
            banded[1, pinned] = 1.0
            banded[0, 1:][pinned[:-1]] = 0.0
            banded[2, :-1][pinned[1:]] = 0.0
            rhs[pinned] = np.broadcast_to(pinned_values, u.shape)[pinned]
        return solve_banded((1, 1), banded, rhs)


def solve(x: np.ndarray, tau: float, steps: int, half_variance: np.ndarray, drift: np.ndarray,
          kill: np.ndarray, terminal: np.ndarray,
          source: Callable[[float], np.ndarray] | None = None) -> np.ndarray:
    """Return u(tau, x) on the uniform grid x by Crank-Nicolson. half_variance is 0.5 s(x)^2."""
    operator = Operator(x, half_variance.astype(float), drift.astype(float), kill.astype(float))
    dt = tau / steps
    u = terminal.astype(float).copy()
    for n in range(steps):
        if source is None:
            u = operator.step(u, dt)
        else:
            u = operator.step(u, dt, source(n * dt), source((n + 1) * dt))
    return u
