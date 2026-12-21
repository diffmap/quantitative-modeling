"""Monte Carlo simulation of the Dupire local volatility model.

The state is x_t = ln(S_t / F_t), the log of the spot over its forward. Under the pricing measure,
    dx = -sigma_loc^2(x, t) / 2 dt + sigma_loc(x, t) dW,
so e^x is a martingale. sigma_loc^2(k, T) comes from the implied volatility surface (Dupire, 1994;
Gatheral, 2006, eq. 1.10). By Dupire's result, this model reprices every European option of the surface,
which is the test of the whole chain: data -> SVI -> local volatility -> paths -> prices.

The local variance is tabulated once on a grid of (t, x) and interpolated linearly in x at each step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from derivatives_pricing.volatility_surface.svi import implied_total_variance

X_GRID = np.linspace(-2.0, 1.0, 601)
MAX_VARIANCE = 4.0  # caps sigma_loc at 200% where the density underflows in the far wings


class LocalVarianceSurface(Protocol):
    def local_variance(self, k, maturity: float): ...


@dataclass(frozen=True)
class LocalVolGrid:
    times: np.ndarray  # step start times t_0 = 0, t_1, ..., t_{n-1}
    dt: np.ndarray
    variance: np.ndarray  # (steps, len(X_GRID))

    @classmethod
    def build(cls, surface: LocalVarianceSurface, horizon: float, steps: int,
              fixed: tuple[float, ...] = ()) -> LocalVolGrid:
        """Step edges t = horizon u^2 for u uniform, so the steps are small near t = 0, where the short
        expiries are. The times in `fixed` (for example the expiries) are added as extra edges."""
        edges = np.unique(np.concatenate([horizon * np.linspace(0.0, 1.0, steps + 1) ** 2, fixed]))
        midpoints = 0.5 * (edges[1:] + edges[:-1])
        variance = np.array([surface.local_variance(X_GRID, t) for t in midpoints])
        variance = np.clip(np.nan_to_num(variance, nan=MAX_VARIANCE, posinf=MAX_VARIANCE), 0.0, MAX_VARIANCE)
        return cls(edges[:-1], np.diff(edges), variance)

    def step_ending_at(self, time: float) -> int:
        return int(np.argmin(np.abs(self.times + self.dt - time)))


def simulate(grid: LocalVolGrid, observe: list[int], paths: int, seed: int = 0) -> np.ndarray:
    """Return x at the end of the steps in `observe` (step indices, increasing), shape (paths, len(observe)).
    Antithetic pairs: the second half of the paths uses -Z."""
    rng = np.random.default_rng(seed)
    half = paths // 2
    x = np.zeros(2 * half)
    out = np.empty((2 * half, len(observe)))
    targets = {step: j for j, step in enumerate(observe)}
    for n in range(len(grid.dt)):
        variance = np.interp(x, X_GRID, grid.variance[n])
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
        x = x - 0.5 * variance * grid.dt[n] + np.sqrt(variance * grid.dt[n]) * z
        if n in targets:
            out[:, targets[n]] = x
    return out


def implied_vols_from_paths(x_t: np.ndarray, ks: np.ndarray, maturity: float) -> np.ndarray:
    """Implied volatilities of the simulated normalized calls E[(e^x - e^k)^+], after dividing e^x by its
    sample mean (a moment match that removes the Monte Carlo error in the forward)."""
    s = np.exp(x_t) / np.exp(x_t).mean()
    prices = np.maximum(s[:, None] - np.exp(ks)[None, :], 0.0).mean(axis=0)
    return np.sqrt(implied_total_variance(ks, prices) / maturity)
