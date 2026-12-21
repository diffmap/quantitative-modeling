"""ADI finite difference schemes for the Heston PDE in 2 space dimensions.

With x = ln S, variance v, and tau = time to maturity, the call value u(x, v, tau) solves

    u_tau = A0 u + A1 u + A2 u
    A0 u = rho sigma v u_xv                                          (mixed term)
    A1 u = 0.5 v u_xx + (r - q - 0.5 v) u_x - 0.5 r u                (x direction)
    A2 u = 0.5 sigma^2 v u_vv + kappa (theta - v) u_v - 0.5 r u      (v direction)

An ADI scheme treats A0 explicitly and A1, A2 implicitly, one direction at a time. Each implicit
stage is a solve with a matrix that couples only one direction, so the work per step is linear in
the number of grid nodes. The 4 schemes follow in 't Hout and Foulon (2010):

    Douglas (Do)                    theta = 1/2          order 1 when rho != 0
    Craig-Sneyd (CS)                theta = 1/2          order 2
    Modified Craig-Sneyd (MCS)      theta = 1/3          order 2
    Hundsdorfer-Verwer (HV)         theta = 1/2 + sqrt(3)/6   order 2

Both grids are non-uniform: the x grid is dense near the strike, and the v grid is dense near v = 0.
Boundaries: Dirichlet in x, the degenerate PDE at v = 0, and u_v = 0 at the largest v.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy import sparse
from scipy.interpolate import RectBivariateSpline
from scipy.sparse.linalg import splu

from qmcore.heston import HestonParams


class ADIScheme(StrEnum):
    DOUGLAS = "Douglas"
    CRAIG_SNEYD = "Craig-Sneyd"
    MODIFIED_CRAIG_SNEYD = "Modified Craig-Sneyd"
    HUNDSDORFER_VERWER = "Hundsdorfer-Verwer"


SCHEME_THETA = {
    ADIScheme.DOUGLAS: 0.5,
    ADIScheme.CRAIG_SNEYD: 0.5,
    ADIScheme.MODIFIED_CRAIG_SNEYD: 1.0 / 3.0,
    ADIScheme.HUNDSDORFER_VERWER: 0.5 + np.sqrt(3.0) / 6.0,
}


@dataclass(frozen=True)
class HestonGrid:
    x: np.ndarray
    v: np.ndarray

    @classmethod
    def build(cls, spot: float, strike: float, maturity: float, p: HestonParams, x_points: int,
              v_points: int, v_max: float = 1.0) -> HestonGrid:
        vol = np.sqrt(max(p.v0, p.theta))
        half_width = 8.0 * vol * np.sqrt(maturity) + abs(np.log(spot / strike))
        c = half_width / 5.0
        xi = np.linspace(np.arcsinh(-half_width / c), np.arcsinh(half_width / c), x_points)
        d = v_max / 500.0
        eta = np.linspace(0.0, np.arcsinh(v_max / d), v_points)
        return cls(np.log(strike) + c * np.sinh(xi), d * np.sinh(eta))


def _central_weights(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3-point weights for the first and second derivative at each interior node."""
    h1, h2 = np.diff(grid)[:-1], np.diff(grid)[1:]
    first = np.stack([-h2 / (h1 * (h1 + h2)), (h2 - h1) / (h1 * h2), h1 / (h2 * (h1 + h2))], axis=1)
    second = np.stack([2 / (h1 * (h1 + h2)), -2 / (h1 * h2), 2 / (h2 * (h1 + h2))], axis=1)
    return first, second


def _difference_matrices(grid: np.ndarray, kind: str) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """First and second derivative matrices. kind 'x': boundary rows are zero (Dirichlet).
    kind 'v': a one-sided first derivative at v = 0, and u_v = 0 at the largest v."""
    n = grid.size
    first_w, second_w = _central_weights(grid)
    first, second = sparse.lil_matrix((n, n)), sparse.lil_matrix((n, n))
    for i in range(1, n - 1):
        first[i, i - 1:i + 2] = first_w[i - 1]
        second[i, i - 1:i + 2] = second_w[i - 1]
    if kind == "v":
        h1, h2 = grid[1] - grid[0], grid[2] - grid[1]
        first[0, 0:3] = [-(2 * h1 + h2) / (h1 * (h1 + h2)), (h1 + h2) / (h1 * h2), -h1 / (h2 * (h1 + h2))]
        h = grid[-1] - grid[-2]
        second[n - 1, n - 2:n] = [2 / h**2, -2 / h**2]
    return first.tocsr(), second.tocsr()


def heston_operators(grid: HestonGrid, rate: float, dividend: float, p: HestonParams):
    """Return the sparse matrices A0, A1, A2 on the full grid (x outer, v inner)."""
    nx, nv = grid.x.size, grid.v.size
    dx, dxx = _difference_matrices(grid.x, "x")
    dv, dvv = _difference_matrices(grid.v, "v")
    ix, iv = sparse.identity(nx), sparse.identity(nv)
    v = np.tile(grid.v, nx)
    interior = np.ones(nx * nv)
    interior[:nv] = interior[-nv:] = 0.0
    diag = sparse.diags
    half_rate = 0.5 * rate * sparse.identity(nx * nv)
    a0 = diag(p.rho * p.sigma * v) @ sparse.kron(dx, dv)
    a1 = diag(0.5 * v) @ sparse.kron(dxx, iv) + diag(rate - dividend - 0.5 * v) @ sparse.kron(dx, iv) - half_rate
    a2 = (diag(0.5 * p.sigma**2 * v) @ sparse.kron(ix, dvv)
          + diag(p.kappa * (p.theta - v)) @ sparse.kron(ix, dv) - half_rate)
    mask = diag(interior)
    return [(mask @ a).tocsr() for a in (a0, a1, a2)]


def price_call(spot: float, strike: float, maturity: float, rate: float, dividend: float, p: HestonParams,
               x_points: int, v_points: int, time_steps: int, scheme: ADIScheme,
               damping_steps: int = 0) -> float:
    """Price a European call on the Heston model with an ADI scheme.

    damping_steps: the first steps are replaced by 2 Douglas half steps with theta = 1 each
    (implicit in both directions), which damp the error from the payoff kink.
    """
    grid = HestonGrid.build(spot, strike, maturity, p, x_points, v_points)
    a0, a1, a2 = heston_operators(grid, rate, dividend, p)
    total = a0 + a1 + a2
    nv = grid.v.size
    s_high = np.exp(grid.x[-1])

    def apply_boundary(u: np.ndarray, tau: float) -> np.ndarray:
        u[:nv] = 0.0
        u[-nv:] = s_high * np.exp(-dividend * tau) - strike * np.exp(-rate * tau)
        return u

    identity = sparse.identity(total.shape[0], format="csc")
    factor_cache = {}

    def solvers(theta: float, dt: float):
        key = (theta, dt)
        if key not in factor_cache:
            factor_cache[key] = (splu((identity - theta * dt * a1).tocsc()),
                                 splu((identity - theta * dt * a2).tocsc()))
        return factor_cache[key]

    def douglas_stages(y0, base, theta, dt, tau_new, solve1, solve2):
        y1 = solve1.solve(apply_boundary(y0 - theta * dt * (a1 @ base), tau_new))
        return solve2.solve(apply_boundary(y1 - theta * dt * (a2 @ base), tau_new))

    u = np.maximum(np.exp(grid.x)[:, None] - strike, 0.0).repeat(nv, axis=1).ravel()
    dt = maturity / time_steps
    schedule = [(0.5 * dt, ADIScheme.DOUGLAS, 1.0)] * (2 * damping_steps)
    schedule += [(dt, scheme, SCHEME_THETA[scheme])] * (time_steps - damping_steps)
    tau = 0.0
    for step, sch, theta in schedule:
        tau += step
        solve1, solve2 = solvers(theta, step)
        f_u = total @ u
        y0 = u + step * f_u
        y2 = douglas_stages(y0, u, theta, step, tau, solve1, solve2)
        if sch is ADIScheme.DOUGLAS:
            u = y2
        elif sch is ADIScheme.CRAIG_SNEYD:
            z0 = y0 + 0.5 * step * (a0 @ (y2 - u))
            u = douglas_stages(z0, u, theta, step, tau, solve1, solve2)
        elif sch is ADIScheme.MODIFIED_CRAIG_SNEYD:
            z0 = y0 + theta * step * (a0 @ (y2 - u))
            z0 = z0 + (0.5 - theta) * step * (total @ y2 - f_u)
            u = douglas_stages(z0, u, theta, step, tau, solve1, solve2)
        else:
            z0 = y0 + 0.5 * step * (total @ y2 - f_u)
            u = douglas_stages(z0, y2, theta, step, tau, solve1, solve2)

    surface = RectBivariateSpline(grid.x, grid.v, u.reshape(grid.x.size, nv), kx=3, ky=3)
    return float(surface(np.log(spot), p.v0)[0, 0])
