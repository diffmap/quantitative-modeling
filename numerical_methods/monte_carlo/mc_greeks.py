"""Monte Carlo Greeks of options on one stock that follows geometric Brownian motion.

    S_T = S_0 exp((r - q - vol^2 / 2) T + vol sqrt(T) Z)

3 estimators of delta, vega, and gamma:
  Bump and revalue   Reprice with S_0 +- h (or vol +- h) and the same random numbers.
  Likelihood ratio   Payoff times the derivative of the log density of S_T. Works for any payoff.
  Pathwise (AAD)     torch autograd differentiates the payoff along each path. It is exact for a
                     continuous payoff, but it returns zero where the payoff is a step (a digital
                     delta, or the gamma of a call), because the derivative of a step is zero
                     almost everywhere.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import torch

from numerical_methods.monte_carlo.path_sampling import DTYPE

Payoff = Callable[[torch.Tensor], torch.Tensor]


class GreekMethod(StrEnum):
    BUMP = "Bump and revalue"
    LIKELIHOOD_RATIO = "Likelihood ratio"
    PATHWISE_AAD = "Pathwise (AAD)"


@dataclass(frozen=True)
class Estimate:
    value: float
    standard_error: float

    @classmethod
    def of(cls, samples: torch.Tensor) -> Estimate:
        return cls(float(samples.mean()), float(samples.std() / math.sqrt(samples.numel())))


@dataclass(frozen=True)
class Greeks:
    delta: Estimate
    vega: Estimate
    gamma: Estimate


def call_payoff(strike: float) -> Payoff:
    return lambda s: (s - strike).clamp(min=0.0)


def digital_payoff(strike: float) -> Payoff:
    # torch.sign keeps the autograd graph, with derivative zero, as an AAD tool sees a step.
    return lambda s: torch.sign(s - strike).clamp(min=0.0)


def terminal_spot(spot, vol, rate: float, dividend: float, maturity: float, z: torch.Tensor) -> torch.Tensor:
    return spot * torch.exp((rate - dividend - 0.5 * vol**2) * maturity + vol * math.sqrt(maturity) * z)


def greeks(method: GreekMethod, payoff: Payoff, spot: float, rate: float, dividend: float, vol: float,
           maturity: float, paths: int, seed: int, bump: float = 0.01) -> Greeks:
    """Return delta, vega, and gamma with standard errors. For the bump method, h = bump * S_0 for
    delta and gamma, and h = bump for vega."""
    z = torch.randn(paths, generator=torch.Generator().manual_seed(seed), dtype=DTYPE)
    discount = math.exp(-rate * maturity)

    def value(s0, sigma):
        return discount * payoff(terminal_spot(s0, sigma, rate, dividend, maturity, z))

    if method is GreekMethod.BUMP:
        h, hv = bump * spot, bump
        base, up, down = value(spot, vol), value(spot + h, vol), value(spot - h, vol)
        return Greeks(Estimate.of((up - down) / (2 * h)),
                      Estimate.of((value(spot, vol + hv) - value(spot, vol - hv)) / (2 * hv)),
                      Estimate.of((up - 2 * base + down) / h**2))

    if method is GreekMethod.LIKELIHOOD_RATIO:
        p = value(spot, vol)
        root_t = math.sqrt(maturity)
        scale = spot * vol * root_t
        return Greeks(Estimate.of(p * z / scale),
                      Estimate.of(p * ((z**2 - 1) / vol - z * root_t)),
                      Estimate.of(p * (z**2 - 1 - z * vol * root_t) / scale**2))

    # One copy of S_0 and vol per path, so one backward pass gives each path's derivative.
    s0 = torch.full((paths,), spot, dtype=DTYPE, requires_grad=True)
    sigma = torch.full((paths,), vol, dtype=DTYPE, requires_grad=True)
    p = value(s0, sigma)
    d_spot, d_vol = torch.autograd.grad(p.sum(), (s0, sigma), create_graph=True)
    if d_spot.requires_grad:
        (d_spot_spot,) = torch.autograd.grad(d_spot.sum(), s0, allow_unused=True)
    else:
        d_spot_spot = None
    if d_spot_spot is None:
        d_spot_spot = torch.zeros(paths, dtype=DTYPE)
    return Greeks(Estimate.of(d_spot.detach()), Estimate.of(d_vol.detach()), Estimate.of(d_spot_spot.detach()))
