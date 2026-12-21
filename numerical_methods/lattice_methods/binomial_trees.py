"""Binomial and trinomial trees for European and American options under Black-Scholes dynamics.

A tree splits the time to maturity into n steps. In each step the stock moves up by a factor u or down
by a factor d (a trinomial tree can also stay). The option value at maturity is the payoff, and
backward induction discounts the expected value one step at a time. For an American option, each
node takes the larger of the continuation value and the exercise value.

The tree types differ only in how they choose u, d, and the probabilities:
    CRR             u = exp(vol sqrt(dt)), d = 1/u                  (Cox, Ross, and Rubinstein, 1979)
    Jarrow-Rudd     equal probabilities, drift in u and d           (Jarrow and Rudd, 1983)
    Leisen-Reimer   probabilities from a normal approximation       (Leisen and Reimer, 1996)
                    that puts the strike in the middle of the tree
    Trinomial       up, middle, and down moves                       (Kamrad and Ritchken, 1991)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from qmcore import black_scholes


@dataclass(frozen=True)
class Contract:
    """A vanilla option. Maturity is in years."""

    strike: float
    maturity: float
    is_call: bool
    american: bool

    def payoff(self, spot: np.ndarray) -> np.ndarray:
        return np.maximum(spot - self.strike, 0.0) if self.is_call else np.maximum(self.strike - spot, 0.0)


@dataclass(frozen=True)
class Market:
    """Spot price, risk-free rate, dividend yield, and volatility. Rates are continuously compounded."""

    spot: float
    rate: float
    dividend: float
    vol: float


class Tree(StrEnum):
    CRR = "CRR"
    JARROW_RUDD = "Jarrow-Rudd"
    LEISEN_REIMER = "Leisen-Reimer"
    TRINOMIAL = "Trinomial"


def _peizer_pratt(z: float, n: int) -> float:
    """Peizer-Pratt method 2: the binomial probability that approximates N(z) for n steps."""
    x = z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))
    return 0.5 + np.sign(z) * 0.5 * np.sqrt(1.0 - np.exp(-x * x * (n + 1.0 / 6.0)))


def binomial_parameters(tree: Tree, contract: Contract, market: Market,
                        steps: int) -> tuple[float, float, float]:
    """Return (u, d, p) for one step of a binomial tree. p is the probability of the up move."""
    dt = contract.maturity / steps
    growth = np.exp((market.rate - market.dividend) * dt)
    vol = market.vol
    if tree is Tree.CRR:
        u = np.exp(vol * np.sqrt(dt))
        d = 1.0 / u
        return u, d, (growth - d) / (u - d)
    if tree is Tree.JARROW_RUDD:
        drift = (market.rate - market.dividend - 0.5 * vol**2) * dt
        return np.exp(drift + vol * np.sqrt(dt)), np.exp(drift - vol * np.sqrt(dt)), 0.5
    if tree is Tree.LEISEN_REIMER:
        if steps % 2 == 0:
            raise ValueError("The Leisen-Reimer tree needs an odd number of steps.")
        d1, d2 = black_scholes._d1_d2(market.spot, contract.strike, contract.maturity, market.rate,
                                      market.dividend, vol)
        p_star, p = _peizer_pratt(float(d1), steps), _peizer_pratt(float(d2), steps)
        u = growth * p_star / p
        d = (growth - p * u) / (1.0 - p)
        return u, d, p
    raise ValueError(f"{tree} is not a binomial tree.")


def _european_last_step(contract: Contract, market: Market, spots: np.ndarray, dt: float) -> np.ndarray:
    """Black-Scholes value with dt to maturity: the smoothing step of the BBS method."""
    return black_scholes.price(spots, contract.strike, dt, market.rate, market.dividend, market.vol,
                               contract.is_call)


@dataclass(frozen=True)
class TreeResult:
    price: float
    # For an American option: the time and the stock price of the exercise boundary at each step.
    # The boundary is the highest exercise node for a put and the lowest for a call. NaN means no exercise.
    boundary_times: np.ndarray
    boundary_spots: np.ndarray


def price_binomial(tree: Tree, contract: Contract, market: Market, steps: int,
                   smooth_last_step: bool = False) -> TreeResult:
    """Price the contract on a binomial tree by backward induction.

    smooth_last_step replaces the last step with the Black-Scholes price (the BBS method of
    Broadie and Detemple, 1996). This removes most of the error from the kink of the payoff.
    """
    u, d, p = binomial_parameters(tree, contract, market, steps)
    dt = contract.maturity / steps
    discount = np.exp(-market.rate * dt)

    def spots_at(step: int) -> np.ndarray:
        j = np.arange(step + 1)
        return market.spot * u**j * d ** (step - j)

    if smooth_last_step:
        last = steps - 1
        values = _european_last_step(contract, market, spots_at(last), dt)
        if contract.american:
            values = np.maximum(values, contract.payoff(spots_at(last)))
    else:
        last = steps
        values = contract.payoff(spots_at(last))

    boundary = np.full(steps + 1, np.nan)
    for step in range(last - 1, -1, -1):
        values = discount * (p * values[1:] + (1.0 - p) * values[:-1])
        if contract.american:
            spots = spots_at(step)
            exercise = contract.payoff(spots)
            exercised = (exercise > values) & (exercise > 0)
            values = np.where(exercised, exercise, values)
            if exercised.any():
                boundary[step] = spots[exercised].max() if not contract.is_call else spots[exercised].min()
    times = np.arange(steps + 1) * dt
    return TreeResult(float(values[0]), times, boundary)


def price_trinomial(contract: Contract, market: Market, steps: int, stretch: float = np.sqrt(1.5)) -> float:
    """Price the contract on a Kamrad-Ritchken trinomial tree.

    The tree moves by exp(+-stretch * vol * sqrt(dt)) or stays. With stretch = sqrt(1.5) the
    probability of the middle move is 1/3.
    """
    dt = contract.maturity / steps
    dx = stretch * market.vol * np.sqrt(dt)
    nu = market.rate - market.dividend - 0.5 * market.vol**2
    p_up = 1.0 / (2.0 * stretch**2) + nu * np.sqrt(dt) / (2.0 * stretch * market.vol)
    p_down = 1.0 / (2.0 * stretch**2) - nu * np.sqrt(dt) / (2.0 * stretch * market.vol)
    p_mid = 1.0 - p_up - p_down
    discount = np.exp(-market.rate * dt)

    def spots_at(step: int) -> np.ndarray:
        return market.spot * np.exp(dx * np.arange(-step, step + 1))

    values = contract.payoff(spots_at(steps))
    for step in range(steps - 1, -1, -1):
        values = discount * (p_up * values[2:] + p_mid * values[1:-1] + p_down * values[:-2])
        if contract.american:
            values = np.maximum(values, contract.payoff(spots_at(step)))
    return float(values[0])


def price(tree: Tree, contract: Contract, market: Market, steps: int) -> float:
    """Price with one tree type. Leisen-Reimer uses the next odd number of steps."""
    if tree is Tree.TRINOMIAL:
        return price_trinomial(contract, market, steps)
    if tree is Tree.LEISEN_REIMER and steps % 2 == 0:
        steps += 1
    return price_binomial(tree, contract, market, steps).price


def richardson(pricer: Callable[[int], float], steps: int, order: float = 1.0) -> float:
    """Combine the prices with n and 2n steps to cancel the leading error term.

    If the error is c / n**order, then (2**order * P(2n) - P(n)) / (2**order - 1) removes it.
    """
    factor = 2.0**order
    return (factor * pricer(2 * steps) - pricer(steps)) / (factor - 1.0)


def bbsr(contract: Contract, market: Market, steps: int) -> float:
    """The BBSR method: a CRR tree with the Black-Scholes last step, and Richardson extrapolation."""
    return richardson(lambda n: price_binomial(Tree.CRR, contract, market, n, smooth_last_step=True).price,
                      steps)
