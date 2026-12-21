"""Longstaff-Schwartz Monte Carlo for a Bermudan swaption under Hull-White.

The paths of the state x and of the discount factor are exact (hull_white.HullWhite.simulate). On each
exercise date the swap value is known in closed form from x. A regression of the discounted future
cash flow on a polynomial in x estimates the value of waiting, for the paths where exercise has value.

The regression uses one set of paths. The price comes from a second, independent set that follows the
fitted exercise rule, so it is a low-biased estimate (a lower bound up to Monte Carlo noise).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from term_structure.short_rate_models.hull_white import HullWhite

DEGREE = 3


@dataclass(frozen=True)
class LSMResult:
    price: float
    standard_error: float
    exercise_share: np.ndarray  # share of paths that exercise on each date


def _swap_values(model: HullWhite, exercise: float, end: float, fixed_rate: float, x: np.ndarray, payer: bool):
    payments = np.arange(exercise + 1.0, end + 1e-9, 1.0)
    cashflows = np.full(payments.size, fixed_rate)
    cashflows[-1] += 1.0
    fixed_leg = (cashflows[None, :] * model.bond_price(exercise, payments[None, :], x[:, None])).sum(axis=1)
    return 1.0 - fixed_leg if payer else fixed_leg - 1.0


def _fit_rule(model, exercise_times, end, fixed_rate, payer, x, discount):
    """Backward induction on the training paths. Returns one coefficient vector per exercise date."""
    times = list(exercise_times)
    cash = np.zeros(x.shape[0])  # discounted to time 0
    coefficients: list[np.ndarray | None] = [None] * len(times)
    for k in reversed(range(len(times))):
        exercise_value = _swap_values(model, times[k], end, fixed_rate, x[:, k + 1], payer)
        in_money = exercise_value > 0
        if k == len(times) - 1:
            cash = np.where(in_money, exercise_value * discount[:, k + 1], cash)
            continue
        basis = np.vander(x[in_money, k + 1], DEGREE + 1)
        target = cash[in_money] / discount[in_money, k + 1]
        beta, *_ = np.linalg.lstsq(basis, target, rcond=None)
        coefficients[k] = beta
        continuation = basis @ beta
        exercise_now = np.zeros_like(in_money)
        exercise_now[in_money] = exercise_value[in_money] > continuation
        cash = np.where(exercise_now, exercise_value * discount[:, k + 1], cash)
    return coefficients


def bermudan_swaption_lsm(model: HullWhite, exercise_times: list[float], end: float, fixed_rate: float,
                          payer: bool, paths: int, seed: int = 0) -> LSMResult:
    grid = np.concatenate([[0.0], exercise_times])
    rng = np.random.default_rng(seed)
    x_train, d_train = model.simulate(grid, paths, rng)
    coefficients = _fit_rule(model, exercise_times, end, fixed_rate, payer, x_train, d_train)

    x, discount = model.simulate(grid, paths, rng)
    value = np.zeros(paths)
    alive = np.ones(paths, dtype=bool)
    shares = np.zeros(len(exercise_times))
    for k, t in enumerate(exercise_times):
        exercise_value = _swap_values(model, t, end, fixed_rate, x[:, k + 1], payer)
        if coefficients[k] is None:
            exercise_now = alive & (exercise_value > 0)
        else:
            continuation = np.vander(x[:, k + 1], DEGREE + 1) @ coefficients[k]
            exercise_now = alive & (exercise_value > 0) & (exercise_value > continuation)
        value[exercise_now] = exercise_value[exercise_now] * discount[exercise_now, k + 1]
        shares[k] = exercise_now.mean()
        alive &= ~exercise_now
    return LSMResult(float(value.mean()), float(value.std() / np.sqrt(paths)), shares)
