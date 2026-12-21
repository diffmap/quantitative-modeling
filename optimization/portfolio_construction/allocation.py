"""Portfolio weights from estimates of the mean mu and the covariance Sigma (monthly units).

  * Minimum variance: min w' Sigma w, with sum(w) = 1. Unconstrained: w = Sigma^-1 1 / (1' Sigma^-1 1).
  * Mean-variance (Markowitz): max mu'w - (gamma / 2) w' Sigma w, subject to the constraints below.
  * Black-Litterman: the prior mean is the equilibrium return pi = delta Sigma w_bench. Views P mu = q + e, with
    e ~ N(0, Omega), update it to
        mu_BL = [(tau Sigma)^-1 + P' Omega^-1 P]^-1 [(tau Sigma)^-1 pi + P' Omega^-1 q].
  * Robust mean-variance: the true mean lies in the ellipsoid {mu : (mu - m)' S^-1 (mu - m) <= kappa^2}, with
    S = Sigma / T. The worst case over the ellipsoid gives max m'w - kappa ||S^(1/2) w|| - (gamma / 2) w' Sigma w.
  * Equal risk contribution (risk parity): every asset has the same w_i (Sigma w)_i. Solved as
    min (1/2) y' Sigma y - (1/N) sum ln y_i, then w = y / sum(y) (Spinu, 2013).
  * Hierarchical risk parity (Lopez de Prado, 2016): cluster the assets by correlation distance, order them by the
    tree, then split the weight top-down between the 2 halves in inverse proportion to their variances.
  * Minimum CVaR (Rockafellar and Uryasev, 2000): over scenarios r_s, min a + 1/(S (1 - q)) sum_s max(-r_s'w - a, 0).
    This is a linear program.

Constraints for the optimized portfolios: long only, an upper bound for each asset, an upper bound for each group of
assets, and an optional bound on the turnover sum |w - w_prev|.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


@dataclass(frozen=True)
class Constraints:
    asset_cap: float = 1.0
    group_caps: dict[str, float] = field(default_factory=dict)
    groups: tuple[str, ...] = ()  # the group of each asset, in asset order
    turnover: float | None = None


def _feasible(w: cp.Variable, constraints: Constraints, previous: np.ndarray | None) -> list:
    out = [cp.sum(w) == 1, w >= 0, w <= constraints.asset_cap]
    for group, cap in constraints.group_caps.items():
        members = [i for i, g in enumerate(constraints.groups) if g == group]
        out.append(cp.sum(w[members]) <= cap)
    if constraints.turnover is not None and previous is not None:
        out.append(cp.norm1(w - previous) <= constraints.turnover)
    return out


def _solve(objective, w: cp.Variable, constraint_list: list) -> np.ndarray:
    problem = cp.Problem(objective, constraint_list)
    problem.solve(solver=cp.CLARABEL)
    if w.value is None:
        raise RuntimeError(f"optimizer status {problem.status}")
    weights = np.clip(w.value, 0, None)
    return weights / weights.sum()


def min_variance_unconstrained(sigma: np.ndarray) -> np.ndarray:
    raw = np.linalg.solve(sigma, np.ones(len(sigma)))
    return raw / raw.sum()


def min_variance(sigma: np.ndarray, constraints: Constraints = Constraints(), previous=None) -> np.ndarray:
    w = cp.Variable(len(sigma))
    return _solve(cp.Minimize(cp.quad_form(w, cp.psd_wrap(sigma))), w, _feasible(w, constraints, previous))


def mean_variance(mu: np.ndarray, sigma: np.ndarray, gamma: float, constraints: Constraints = Constraints(),
                  previous=None) -> np.ndarray:
    w = cp.Variable(len(mu))
    objective = cp.Maximize(mu @ w - 0.5 * gamma * cp.quad_form(w, cp.psd_wrap(sigma)))
    return _solve(objective, w, _feasible(w, constraints, previous))


def robust_mean_variance(mu: np.ndarray, sigma: np.ndarray, gamma: float, observations: int, kappa: float,
                         constraints: Constraints = Constraints(), previous=None) -> np.ndarray:
    w = cp.Variable(len(mu))
    root = np.linalg.cholesky(sigma / observations)
    objective = cp.Maximize(mu @ w - kappa * cp.norm(root.T @ w, 2) - 0.5 * gamma * cp.quad_form(w, cp.psd_wrap(sigma)))
    return _solve(objective, w, _feasible(w, constraints, previous))


def equilibrium_returns(sigma: np.ndarray, benchmark: np.ndarray, delta: float) -> np.ndarray:
    return delta * sigma @ benchmark


def black_litterman(sigma: np.ndarray, prior: np.ndarray, p: np.ndarray, q: np.ndarray, tau: float,
                    omega: np.ndarray | None = None) -> np.ndarray:
    """Posterior mean. With omega None, Omega = diag(P tau Sigma P') (He and Litterman, 1999)."""
    if omega is None:
        omega = np.diag(np.diag(p @ (tau * sigma) @ p.T))
    prior_precision = np.linalg.inv(tau * sigma)
    view_precision = p.T @ np.linalg.inv(omega) @ p
    return np.linalg.solve(prior_precision + view_precision, prior_precision @ prior + p.T @ np.linalg.solve(omega, q))


def equal_risk_contribution(sigma: np.ndarray) -> np.ndarray:
    """Damped Newton steps on the strictly convex objective. The step is halved until y stays positive."""
    n = len(sigma)
    y = 1 / np.sqrt(np.diag(sigma)) / n
    for _ in range(100):
        gradient = sigma @ y - 1 / (n * y)
        step = np.linalg.solve(sigma + np.diag(1 / (n * y**2)), gradient)
        scale = 1.0
        while np.any(y - scale * step <= 0):
            scale /= 2
        y = y - scale * step
        if np.max(np.abs(gradient * y)) < 1e-14:
            break
    return y / y.sum()


def risk_contributions(weights: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Share of the portfolio variance from each asset."""
    marginal = sigma @ weights
    return weights * marginal / (weights @ marginal)


def hierarchical_risk_parity(sigma: np.ndarray) -> np.ndarray:
    vol = np.sqrt(np.diag(sigma))
    correlation = np.clip(sigma / np.outer(vol, vol), -1, 1)
    distance = np.sqrt(0.5 * (1 - correlation))
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="single"))
    weights = np.ones(len(sigma))

    def cluster_variance(members):
        inverse = 1 / np.diag(sigma)[members]
        w = inverse / inverse.sum()
        return w @ sigma[np.ix_(members, members)] @ w

    clusters = [list(order)]
    while clusters:
        clusters = [c[start:stop] for c in clusters if len(c) > 1
                    for start, stop in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for left, right in zip(clusters[::2], clusters[1::2]):
            v_left, v_right = cluster_variance(left), cluster_variance(right)
            alpha = 1 - v_left / (v_left + v_right)
            weights[left] *= alpha
            weights[right] *= 1 - alpha
    return weights / weights.sum()


def min_cvar(scenarios: np.ndarray, q: float, constraints: Constraints = Constraints(), previous=None) -> np.ndarray:
    """scenarios: (S, N) asset returns. Minimizes the CVaR of the loss -r'w at level q."""
    s, n = scenarios.shape
    w, a, u = cp.Variable(n), cp.Variable(), cp.Variable(s, nonneg=True)
    constraint_list = _feasible(w, constraints, previous) + [u >= -scenarios @ w - a]
    return _solve(cp.Minimize(a + cp.sum(u) / (s * (1 - q))), w, constraint_list)


def historical_cvar(returns: np.ndarray, q: float) -> float:
    losses = np.sort(-np.asarray(returns))
    return float(losses[int(np.floor(q * losses.size)):].mean())
