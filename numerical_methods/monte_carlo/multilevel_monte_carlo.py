"""Multilevel Monte Carlo (Giles, 2008) for a European call, with 2 discretization schemes.

    Scheme.GBM_MILSTEIN   Geometric Brownian motion with the Milstein step (vol = sqrt(v0)).
                          Strong order 1, so the level variance falls like 4^-l (beta = 2).
    Scheme.HESTON_EULER   Heston with the Euler step and full truncation of the variance (Lord,
                          Koekkoek, and van Dijk, 2010), log-Euler for the stock. Strong order 1/2,
                          so the level variance falls like 2^-l (beta = 1).

Level l uses 2^(l+1) time steps. The MLMC estimator is

    E[P_L] = E[P_0] + sum_{l=1..L} E[P_l - P_{l-1}]

where P_l and P_{l-1} in each difference share the same Brownian increments (the coarse path sums
pairs of fine increments). The differences have small variance, so most samples go to the cheap levels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import torch

from numerical_methods.monte_carlo.path_sampling import DTYPE
from qmcore.heston import HestonParams

BASE_STEPS = 2
BATCH = 2**17


class Scheme(StrEnum):
    GBM_MILSTEIN = "GBM, Milstein"
    HESTON_EULER = "Heston, Euler"


@dataclass(frozen=True)
class CallProblem:
    spot: float
    strike: float
    maturity: float
    rate: float
    dividend: float
    params: HestonParams
    scheme: Scheme = Scheme.HESTON_EULER


def _discretized_payoff(call: CallProblem, dw1: torch.Tensor, dw2: torch.Tensor) -> torch.Tensor:
    """Discounted call payoff on paths with the given (paths, steps) Brownian increments."""
    p = call.params
    steps = dw1.shape[1]
    dt = call.maturity / steps
    drift = call.rate - call.dividend
    if call.scheme is Scheme.GBM_MILSTEIN:
        vol = math.sqrt(p.v0)
        s = torch.full((dw1.shape[0],), call.spot, dtype=DTYPE)
        for k in range(steps):
            dw = dw1[:, k]
            s = s * (1 + drift * dt + vol * dw + 0.5 * vol**2 * (dw**2 - dt))
    else:
        x = torch.full((dw1.shape[0],), math.log(call.spot), dtype=DTYPE)
        v = torch.full_like(x, p.v0)
        for k in range(steps):
            v_plus = v.clamp(min=0.0)
            root_v = v_plus.sqrt()
            x = x + (drift - 0.5 * v_plus) * dt + root_v * dw1[:, k]
            v = v + p.kappa * (p.theta - v_plus) * dt + p.sigma * root_v * dw2[:, k]
        s = x.exp()
    return math.exp(-call.rate * call.maturity) * (s - call.strike).clamp(min=0.0)


def level_samples(call: CallProblem, level: int, paths: int, generator: torch.Generator,
                  antithetic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (P_l - P_{l-1}, P_l) for one batch. At level 0 the difference is P_0 itself.

    With antithetic=True, each sample is the average over a path and its mirror path (all normals
    negated), so one sample costs 2 paths and the returned tensors have paths / 2 entries."""
    steps = BASE_STEPS * 2**level
    dt = call.maturity / steps
    draws = paths // 2 if antithetic else paths
    z1 = torch.randn(draws, steps, generator=generator, dtype=DTYPE)
    z2 = torch.randn(draws, steps, generator=generator, dtype=DTYPE)
    if antithetic:
        z1, z2 = torch.cat([z1, -z1]), torch.cat([z2, -z2])
    rho = call.params.rho
    dw1 = math.sqrt(dt) * z1
    dw2 = math.sqrt(dt) * (rho * z1 + math.sqrt(1 - rho**2) * z2)
    fine = _discretized_payoff(call, dw1, dw2)
    diff = fine
    if level > 0:
        diff = fine - _discretized_payoff(call, dw1[:, 0::2] + dw1[:, 1::2], dw2[:, 0::2] + dw2[:, 1::2])
    if antithetic:
        return 0.5 * (diff[:draws] + diff[draws:]), 0.5 * (fine[:draws] + fine[draws:])
    return diff, fine


@dataclass
class LevelStats:
    """Running sums for one level."""
    samples: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    fine_total: float = 0.0
    fine_total_sq: float = 0.0

    @property
    def mean(self) -> float:
        return self.total / self.samples

    @property
    def variance(self) -> float:
        return max(self.total_sq / self.samples - self.mean**2, 0.0)

    @property
    def fine_variance(self) -> float:
        m = self.fine_total / self.samples
        return max(self.fine_total_sq / self.samples - m**2, 0.0)


def sample_level(call: CallProblem, level: int, samples: int, stats: LevelStats, generator: torch.Generator,
                 antithetic: bool = False) -> None:
    remaining = samples
    while remaining > 0:
        n = min(remaining, BATCH)
        diff, fine = level_samples(call, level, 2 * n if antithetic else n, generator, antithetic)
        stats.samples += n
        stats.total += float(diff.sum())
        stats.total_sq += float((diff**2).sum())
        stats.fine_total += float(fine.sum())
        stats.fine_total_sq += float((fine**2).sum())
        remaining -= n


def level_cost(level: int, antithetic: bool = False) -> float:
    """Time steps per sample: the fine path, plus the coarse path above level 0, times 2 for a pair."""
    steps = BASE_STEPS * 2**level
    return steps * (1.5 if level > 0 else 1.0) * (2 if antithetic else 1)


@dataclass
class MLMCResult:
    price: float
    levels: list[LevelStats] = field(default_factory=list)
    cost: float = 0.0  # total time steps simulated
    standard_mc_cost: float = 0.0  # time steps that plain MC on the finest level needs for the same error

    @property
    def samples(self) -> list[int]:
        return [s.samples for s in self.levels]


def mlmc(call: CallProblem, tolerance: float, seed: int = 0, initial_samples: int = 10_000,
         max_level: int = 10, alpha: float = 1.0, antithetic: bool = False) -> MLMCResult:
    """Giles' adaptive algorithm: choose the sample counts for a variance of tolerance^2 / 2, and add
    levels until the estimated bias is below tolerance / sqrt(2). The RMSE target is tolerance.
    alpha is the weak order of the scheme (1 for both schemes here). A fitted alpha is noisy on the
    first levels and can stop the level search too early."""
    generator = torch.Generator().manual_seed(seed)
    levels: list[LevelStats] = []
    new = [initial_samples] * 3
    while True:
        while len(levels) < len(new):
            levels.append(LevelStats())
        for level, n in enumerate(new):
            if n > 0:
                sample_level(call, level, n, levels[level], generator, antithetic)
        variances = np.array([s.variance for s in levels])
        costs = np.array([level_cost(level, antithetic) for level in range(len(levels))])
        target = np.ceil(2 / tolerance**2 * np.sqrt(variances / costs) * np.sum(np.sqrt(variances * costs)))
        new = [max(int(t) - s.samples, 0) for t, s in zip(target, levels)]
        if any(n > 0.01 * s.samples for n, s in zip(new, levels)):
            continue
        means = np.abs([s.mean for s in levels])
        bias = max(means[-1], means[-2] / 2**alpha) / (2**alpha - 1)
        if bias < tolerance / math.sqrt(2) or len(levels) > max_level:
            break
        new = [0] * len(levels) + [initial_samples]
    price = sum(s.mean for s in levels)
    cost = float(sum(s.samples * level_cost(level, antithetic) for level, s in enumerate(levels)))
    finest = len(levels) - 1
    # Plain MC on the finest level, with the same pairing choice as the MLMC run.
    standard = 2 / tolerance**2 * levels[finest].fine_variance * BASE_STEPS * 2**finest * (2 if antithetic else 1)
    return MLMCResult(price, levels, cost, standard)
