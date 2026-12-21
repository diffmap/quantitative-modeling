"""Brownian paths from pseudo-random and quasi-random (Sobol) numbers.

A path on n equal time steps needs n standard normals. The standard construction uses normal k for
the increment of step k. The Brownian bridge construction uses normal 1 for W(T), normal 2 for W(T/2),
and then fills in the midpoints. With Sobol points the first coordinates are the most uniform, so the
bridge gives them the largest share of the path variance.
"""

from __future__ import annotations

from enum import StrEnum

import torch

DTYPE = torch.float64


class Sampler(StrEnum):
    PSEUDO = "Pseudo-random"
    ANTITHETIC = "Antithetic"
    SOBOL = "Sobol"
    SOBOL_BRIDGE = "Sobol + bridge"


def standard_normals(sampler: Sampler, paths: int, dims: int, seed: int) -> torch.Tensor:
    """Return a (paths, dims) tensor of standard normals. Sobol points are scrambled with the seed."""
    if sampler in (Sampler.SOBOL, Sampler.SOBOL_BRIDGE):
        engine = torch.quasirandom.SobolEngine(dims, scramble=True, seed=seed)
        u = engine.draw(paths, dtype=DTYPE).clamp(1e-12, 1 - 1e-12)
        return torch.special.ndtri(u)
    generator = torch.Generator().manual_seed(seed)
    if sampler is Sampler.ANTITHETIC:
        half = torch.randn(paths // 2, dims, generator=generator, dtype=DTYPE)
        return torch.cat([half, -half])
    return torch.randn(paths, dims, generator=generator, dtype=DTYPE)


def bridge_order(steps: int) -> list[tuple[int, int, int]]:
    """For a power-of-2 step count, the midpoint fill order as (point, left, right) indices on 0..steps,
    after W(T) is set. Point 0 is W(0) = 0."""
    if steps & (steps - 1):
        raise ValueError("The Brownian bridge needs a power-of-2 number of steps.")
    order = []
    width = steps
    while width > 1:
        half = width // 2
        order += [(left + half, left, left + width) for left in range(0, steps, width)]
        width = half
    return order


def brownian_paths(sampler: Sampler, paths: int, steps: int, maturity: float, seed: int) -> torch.Tensor:
    """Return W at t_k = k T / steps, k = 1..steps, as a (paths, steps) tensor."""
    z = standard_normals(sampler, paths, steps, seed)
    dt = maturity / steps
    if sampler is not Sampler.SOBOL_BRIDGE:
        return torch.cumsum(z * dt**0.5, dim=1)
    w = torch.zeros(paths, steps + 1, dtype=DTYPE)
    w[:, steps] = maturity**0.5 * z[:, 0]
    for column, (point, left, right) in enumerate(bridge_order(steps), start=1):
        t, tl, tr = point * dt, left * dt, right * dt
        mean = ((tr - t) * w[:, left] + (t - tl) * w[:, right]) / (tr - tl)
        std = ((t - tl) * (tr - t) / (tr - tl)) ** 0.5
        w[:, point] = mean + std * z[:, column]
    return w[:, 1:]
