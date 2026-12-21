"""Models for how the Nelson-Siegel factors move over time, and their yield forecasts.

Two-step models (Diebold and Li, 2006):
    1. Fit the 3 factors on each date by least squares with lambda fixed.
    2. Forecast the factors with a regression, then convert the factors back to yields.
    The regressions are direct: the h-month forecast regresses beta(t+h) on beta(t).

One-step model (dynamic Nelson-Siegel in state space, Diebold, Rudebusch, and Aruoba, 2006):
    y(t)    = Lambda(lam) beta(t) + e(t),              e ~ N(0, H), H diagonal
    beta(t) = mu + A (beta(t-1) - mu) + u(t),           u ~ N(0, Q)
    The Kalman filter gives the likelihood, and maximum likelihood estimates lam, mu, A, Q, and H
    together. PyTorch gives the exact gradient of the likelihood.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from term_structure.yield_forecasting.nelson_siegel_curves import (
    DIEBOLD_LI_LAMBDA,
    fit_nelson_siegel,
    nelson_siegel_loadings,
)

DTYPE = torch.float64
# The first state has a wide prior: a standard deviation of 10 percentage points for each factor.
INITIAL_STATE_VARIANCE = 100.0
# The smallest measurement noise variance, a standard deviation of 0.1bp. Without a floor the
# likelihood can push a variance to zero, and the innovation covariance is then not positive definite.
NOISE_VARIANCE_FLOOR = 1e-6


def _direct_regression_forecast(factors: np.ndarray, h: int, joint: bool) -> np.ndarray:
    """Regress beta(t+h) on [1, beta(t)] and apply the fit to the last observation."""
    x = np.column_stack([np.ones(len(factors) - h), factors[:-h]])
    y = factors[h:]
    last = np.concatenate([[1.0], factors[-1]])
    if joint:
        coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
        return last @ coefficients
    forecast = np.empty(factors.shape[1])
    for k in range(factors.shape[1]):
        own = x[:, [0, k + 1]]
        coefficients, *_ = np.linalg.lstsq(own, y[:, k], rcond=None)
        forecast[k] = last[[0, k + 1]] @ coefficients
    return forecast


class RandomWalk:
    """The benchmark: the forecast for every horizon is the last observed curve."""

    name = "Random walk"

    def __call__(self, history: pd.DataFrame, horizons: Sequence[int]) -> dict[int, np.ndarray]:
        return {h: history.iloc[-1].to_numpy() for h in horizons}


class TwoStepNelsonSiegel:
    """Diebold-Li forecast: AR(1) for each factor, or one VAR(1) for the 3 factors together."""

    def __init__(self, joint: bool, lam: float = DIEBOLD_LI_LAMBDA):
        self.joint = joint
        self.lam = lam
        self.name = "NS + VAR(1)" if joint else "NS + AR(1)"

    def __call__(self, history: pd.DataFrame, horizons: Sequence[int]) -> dict[int, np.ndarray]:
        factors = fit_nelson_siegel(history, self.lam).to_numpy()
        loadings = nelson_siegel_loadings(history.columns.to_numpy(dtype=float), self.lam)
        return {h: loadings @ _direct_regression_forecast(factors, h, self.joint) for h in horizons}


@dataclass(frozen=True)
class StateSpaceParams:
    """The parameters of the dynamic Nelson-Siegel state-space model."""

    lam: float
    mu: np.ndarray  # (3,) long-run mean of the factors
    transition: np.ndarray  # (3, 3) the matrix A
    state_cov: np.ndarray  # (3, 3) the matrix Q
    noise_var: np.ndarray  # (N,) the diagonal of H


def _pack(params: StateSpaceParams) -> Tensor:
    chol = np.linalg.cholesky(params.state_cov)
    lower = [chol[i, j] if i != j else math.log(chol[i, i]) for i in range(3) for j in range(i + 1)]
    values = np.concatenate([[math.log(params.lam)], params.mu, params.transition.ravel(), lower,
                             0.5 * np.log(params.noise_var - NOISE_VARIANCE_FLOOR)])
    return torch.tensor(values, dtype=DTYPE)


def _unpack(vector: Tensor, n: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    lam = vector[0].exp()
    mu = vector[1:4]
    transition = vector[4:13].reshape(3, 3)
    rows, cols = torch.tril_indices(3, 3)
    chol = torch.zeros(3, 3, dtype=DTYPE).index_put((rows, cols), vector[13:19])
    chol = chol - torch.diag(chol.diagonal()) + torch.diag(chol.diagonal().exp())
    noise_var = (2.0 * vector[19:19 + n]).exp() + NOISE_VARIANCE_FLOOR
    return lam, mu, transition, chol @ chol.T, noise_var


def _loadings(maturities: Tensor, lam: Tensor) -> Tensor:
    x = lam * maturities
    slope = (1.0 - torch.exp(-x)) / x
    return torch.stack([torch.ones_like(x), slope, slope - torch.exp(-x)], dim=1)


def kalman_filter(vector: Tensor, yields: Tensor, maturities: Tensor) -> tuple[Tensor, Tensor]:
    """Run the Kalman filter. Return the log-likelihood and the filtered states, one row per date."""
    yields, maturities = yields.to(DTYPE), maturities.to(DTYPE)
    n = maturities.numel()
    lam, mu, transition, state_cov, noise_var = _unpack(vector, n)
    loadings = _loadings(maturities, lam)
    state = mu
    cov = INITIAL_STATE_VARIANCE * torch.eye(3, dtype=DTYPE)
    loglik = torch.zeros((), dtype=DTYPE)
    filtered = []
    for t in range(yields.shape[0]):
        if t > 0:
            state = mu + transition @ (state - mu)
            cov = transition @ cov @ transition.T + state_cov
        error = yields[t] - loadings @ state
        innovation_cov = loadings @ cov @ loadings.T + torch.diag(noise_var)
        chol = torch.linalg.cholesky(innovation_cov)
        whitened = torch.linalg.solve_triangular(chol, error.unsqueeze(1), upper=False).squeeze(1)
        loglik = loglik - 0.5 * (n * math.log(2 * math.pi) + 2 * chol.diagonal().log().sum()
                                 + whitened @ whitened)
        gain = torch.cholesky_solve(loadings @ cov, chol).T
        state = state + gain @ error
        cov = cov - gain @ loadings @ cov
        cov = 0.5 * (cov + cov.T)
        filtered.append(state)
    return loglik, torch.stack(filtered)


def two_step_start(yields: pd.DataFrame, lam: float = DIEBOLD_LI_LAMBDA) -> StateSpaceParams:
    """Return start values for maximum likelihood from the two-step model."""
    factors = fit_nelson_siegel(yields, lam).to_numpy()
    mu = factors.mean(axis=0)
    x, y = factors[:-1] - mu, factors[1:] - mu
    transition = np.linalg.lstsq(x, y, rcond=None)[0].T
    residuals = y - x @ transition.T
    fitted = factors @ nelson_siegel_loadings(yields.columns.to_numpy(dtype=float), lam).T
    noise_var = np.maximum(np.var(yields.to_numpy() - fitted, axis=0), 1e-4) + NOISE_VARIANCE_FLOOR
    return StateSpaceParams(lam, mu, transition, np.cov(residuals.T), noise_var)


def fit_state_space(yields: pd.DataFrame, start: StateSpaceParams | None = None,
                    max_iterations: int = 200) -> tuple[StateSpaceParams, float]:
    """Estimate the dynamic Nelson-Siegel model by maximum likelihood. Return the parameters and
    the log-likelihood."""
    start = start or two_step_start(yields)
    data = torch.tensor(yields.to_numpy(), dtype=DTYPE)
    maturities = torch.tensor(yields.columns.to_numpy(dtype=float), dtype=DTYPE)
    vector = _pack(start).requires_grad_(True)
    optimizer = torch.optim.LBFGS([vector], max_iter=max_iterations, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-7, tolerance_change=1e-10)
    scale = 1.0 / data.shape[0]

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = -kalman_filter(vector, data, maturities)[0] * scale
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        loglik = float(kalman_filter(vector, data, maturities)[0])
        lam, mu, transition, state_cov, noise_var = _unpack(vector.detach(), maturities.numel())
    params = StateSpaceParams(float(lam), mu.numpy().copy(), transition.numpy().copy(),
                              state_cov.numpy().copy(), noise_var.numpy().copy())
    return params, loglik


def filtered_factors(yields: pd.DataFrame, params: StateSpaceParams) -> pd.DataFrame:
    """Return the Kalman-filtered factors for each date."""
    with torch.no_grad():
        _, states = kalman_filter(_pack(params), torch.tensor(yields.to_numpy(), dtype=DTYPE),
                                  torch.tensor(yields.columns.to_numpy(dtype=float), dtype=DTYPE))
    return pd.DataFrame(states.numpy(), index=yields.index, columns=["level", "slope", "curvature"])


class StateSpaceNelsonSiegel:
    """Forecast with the state-space model. The model is estimated again every `refit_every` calls,
    and the previous estimate is the start point."""

    name = "State-space NS"

    def __init__(self, refit_every: int = 12):
        self.refit_every = refit_every
        self.params: StateSpaceParams | None = None
        self.calls = 0

    def __call__(self, history: pd.DataFrame, horizons: Sequence[int]) -> dict[int, np.ndarray]:
        if self.params is None or self.calls % self.refit_every == 0:
            self.params, _ = fit_state_space(history, start=self.params)
        self.calls += 1
        p = self.params
        last = filtered_factors(history, p).iloc[-1].to_numpy()
        loadings = nelson_siegel_loadings(history.columns.to_numpy(dtype=float), p.lam)
        return {h: loadings @ (p.mu + np.linalg.matrix_power(p.transition, h) @ (last - p.mu))
                for h in horizons}
