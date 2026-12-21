"""Monte Carlo prices of an arithmetic Asian call, with and without variance reduction.

The payoff is max(A - K, 0), where A is the average of the stock price on n equally spaced dates.
No formula exists for it. The geometric average G has a lognormal distribution, so the geometric
Asian call has a closed form and serves as the control variate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from scipy.stats import norm

from numerical_methods.lattice_methods.binomial_trees import Market
from numerical_methods.monte_carlo.path_sampling import DTYPE, Sampler, brownian_paths


@dataclass(frozen=True)
class AsianCall:
    strike: float
    maturity: float
    fixings: int  # the number of averaging dates, at T/n, 2T/n, ..., T

    @property
    def times(self) -> torch.Tensor:
        return torch.arange(1, self.fixings + 1, dtype=DTYPE) * self.maturity / self.fixings


def geometric_asian_price(option: AsianCall, market: Market) -> float:
    """Closed form for the call on the geometric average of the fixings."""
    t = option.times
    mean = math.log(market.spot) + (market.rate - market.dividend - 0.5 * market.vol**2) * float(t.mean())
    variance = market.vol**2 * float(torch.minimum(t[:, None], t[None, :]).mean())
    d1 = (mean - math.log(option.strike) + variance) / math.sqrt(variance)
    d2 = d1 - math.sqrt(variance)
    forward = math.exp(mean + 0.5 * variance)
    return math.exp(-market.rate * option.maturity) * (forward * norm.cdf(d1) - option.strike * norm.cdf(d2))


def discounted_payoffs(option: AsianCall, market: Market, sampler: Sampler, paths: int,
                       seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the discounted arithmetic and geometric Asian payoffs on each path."""
    w = brownian_paths(sampler, paths, option.fixings, option.maturity, seed)
    drift = (market.rate - market.dividend - 0.5 * market.vol**2) * option.times
    log_s = math.log(market.spot) + drift + market.vol * w
    discount = math.exp(-market.rate * option.maturity)
    arithmetic = discount * (log_s.exp().mean(dim=1) - option.strike).clamp(min=0.0)
    geometric = discount * (log_s.mean(dim=1).exp() - option.strike).clamp(min=0.0)
    return arithmetic, geometric


def control_variate_estimate(arithmetic: torch.Tensor, geometric: torch.Tensor, exact_geometric: float) -> torch.Tensor:
    """Per-path values Y - b (X - E[X]), with the regression coefficient b from the same sample."""
    x = geometric - geometric.mean()
    b = (x * (arithmetic - arithmetic.mean())).sum() / (x * x).sum()
    return arithmetic - b * (geometric - exact_geometric)


def asian_price(option: AsianCall, market: Market, sampler: Sampler, paths: int, seed: int,
                control_variate: bool) -> float:
    """One Monte Carlo price estimate."""
    arithmetic, geometric = discounted_payoffs(option, market, sampler, paths, seed)
    if control_variate:
        arithmetic = control_variate_estimate(arithmetic, geometric, geometric_asian_price(option, market))
    return float(arithmetic.mean())


def replicate_rmse(option: AsianCall, market: Market, sampler: Sampler, paths: int, control_variate: bool,
                   reference: float, replicates: int = 32, seed: int = 0) -> float:
    """Root mean square error over independent replicates (new seeds, or new Sobol scrambles)."""
    estimates = torch.tensor([asian_price(option, market, sampler, paths, seed + 1000 * r, control_variate)
                              for r in range(replicates)], dtype=DTYPE)
    return float(((estimates - reference) ** 2).mean().sqrt())
