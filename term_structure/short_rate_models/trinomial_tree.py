"""Hull-White trinomial trees for the Hull-White and Black-Karasinski models.

Both models drive an Ornstein-Uhlenbeck state dx = -a x dt + sigma dW on the same tree:

    Hull-White          r = alpha_i + x        (normal rates)
    Black-Karasinski    ln r = alpha_i + x     (lognormal rates; r > 0)

The tree has nodes x = j dx, dx = sigma sqrt(3 dt), for |j| <= j_max = ceil(0.1835 / (a dt)). At the edge
nodes the branching turns inward, so the tree stays bounded. The shift alpha_i at each step is chosen by
forward induction with Arrow-Debreu prices, so the tree reprices every zero-coupon bond P(0, t_i) exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.optimize import brentq

from term_structure.short_rate_models.initial_curve import SvenssonCurve


class RateModel(StrEnum):
    HULL_WHITE = "Hull-White"
    BLACK_KARASINSKI = "Black-Karasinski"


@dataclass
class ShortRateTree:
    model: RateModel
    dt: float
    rates: np.ndarray  # (steps, 2 j_max + 1): the rate on [t_i, t_{i+1}] at each node
    up: np.ndarray  # branch probabilities for each j
    middle: np.ndarray
    down: np.ndarray
    centre: np.ndarray  # index of the middle child of each node

    @property
    def steps(self) -> int:
        return self.rates.shape[0]

    @classmethod
    def build(cls, model: RateModel, a: float, sigma: float, curve: SvenssonCurve, maturity: float,
              steps_per_year: int) -> ShortRateTree:
        steps = round(maturity * steps_per_year)
        dt = 1.0 / steps_per_year
        dx = sigma * math.sqrt(3 * dt)
        j_max = math.ceil(0.1835 / (a * dt))
        j = np.arange(-j_max, j_max + 1)
        m = a * j * dt
        up, middle, down = 1 / 6 + (m**2 - m) / 2, 2 / 3 - m**2, 1 / 6 + (m**2 + m) / 2
        centre = np.arange(j.size)
        top, bottom = -1, 0
        up[top], middle[top], down[top] = 7 / 6 + (m[top] ** 2 - 3 * m[top]) / 2, -1 / 3 - m[top] ** 2 + 2 * m[top], 1 / 6 + (m[top] ** 2 - m[top]) / 2
        up[bottom], middle[bottom], down[bottom] = 1 / 6 + (m[bottom] ** 2 + m[bottom]) / 2, -1 / 3 - m[bottom] ** 2 - 2 * m[bottom], 7 / 6 + (m[bottom] ** 2 + 3 * m[bottom]) / 2
        centre[top], centre[bottom] = j.size - 2, 1

        x = j * dx
        rates = np.zeros((steps, j.size))
        arrow_debreu = np.zeros(j.size)
        arrow_debreu[j_max] = 1.0
        for i in range(steps):
            target = float(curve.discount((i + 1) * dt))
            reach = arrow_debreu > 0
            if model is RateModel.HULL_WHITE:
                alpha = (math.log(np.sum(arrow_debreu[reach] * np.exp(-x[reach] * dt))) - math.log(target)) / dt
                rates[i] = alpha + x
            else:
                def mismatch(alpha):
                    return float(np.sum(arrow_debreu[reach] * np.exp(-np.exp(alpha + x[reach]) * dt))) - target
                alpha = brentq(mismatch, -15.0, 2.0)
                rates[i] = np.exp(alpha + x)
            discounted = arrow_debreu * np.exp(-rates[i] * dt)
            arrow_debreu = np.zeros(j.size)
            np.add.at(arrow_debreu, centre + 1, discounted * up)
            np.add.at(arrow_debreu, centre, discounted * middle)
            np.add.at(arrow_debreu, centre - 1, discounted * down)
        return cls(model, dt, rates, up, middle, down, centre)

    def rollback(self, values: np.ndarray, step: int) -> np.ndarray:
        """Values at step `step` from the values at step + 1."""
        expected = self.up * values[self.centre + 1] + self.middle * values[self.centre] + self.down * values[self.centre - 1]
        return np.exp(-self.rates[step] * self.dt) * expected

    def _step(self, time: float) -> int:
        return round(time / self.dt)

    def zero_coupon_bond(self, maturity: float) -> float:
        values = np.ones(self.rates.shape[1])
        for i in reversed(range(self._step(maturity))):
            values = self.rollback(values, i)
        return float(values[values.size // 2])

    def bond_option(self, expiry: float, maturity: float, strike: float, is_call: bool) -> float:
        values = np.ones(self.rates.shape[1])
        for i in reversed(range(self._step(expiry), self._step(maturity))):
            values = self.rollback(values, i)
        values = np.maximum(values - strike, 0.0) if is_call else np.maximum(strike - values, 0.0)
        for i in reversed(range(self._step(expiry))):
            values = self.rollback(values, i)
        return float(values[values.size // 2])

    def bermudan_swaption(self, exercise_times: list[float], end: float, fixed_rate: float, payer: bool) -> float:
        """Option to enter, on any exercise date, the swap from that date to `end` with annual fixed
        payments. The floating leg is worth 1 at each reset date, so the payer swap is 1 - fixed bond."""
        payment_steps = {self._step(t) for t in np.arange(1.0, end + 1e-9, 1.0)}
        exercise_steps = {self._step(t) for t in exercise_times}
        width = self.rates.shape[1]
        bond = np.full(width, 1.0 + fixed_rate)
        option = np.zeros(width)
        for i in reversed(range(self._step(end))):
            bond, option = self.rollback(bond, i), self.rollback(option, i)
            if i in exercise_steps:
                swap = 1.0 - bond if payer else bond - 1.0
                option = np.maximum(option, swap)
            if i in payment_steps:
                bond = bond + fixed_rate
        return float(option[width // 2])

    def callable_bond(self, maturity: float, coupon: float, call_times: list[float], call_price: float = 1.0) -> tuple[float, float]:
        """Annual coupon bond that the issuer can redeem at `call_price` on each call date, after the coupon.
        Returns (callable price, straight bond price)."""
        payment_steps = {self._step(t) for t in np.arange(1.0, maturity + 1e-9, 1.0)}
        call_steps = {self._step(t) for t in call_times}
        width = self.rates.shape[1]
        callable_value = np.full(width, 1.0 + coupon)
        straight = callable_value.copy()
        for i in reversed(range(self._step(maturity))):
            callable_value, straight = self.rollback(callable_value, i), self.rollback(straight, i)
            if i in call_steps:
                callable_value = np.minimum(callable_value, call_price)
            if i in payment_steps:
                callable_value, straight = callable_value + coupon, straight + coupon
        return float(callable_value[width // 2]), float(straight[width // 2])
