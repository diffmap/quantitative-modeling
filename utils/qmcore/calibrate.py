"""A generic least-squares calibrator for option pricing models.

The loss is the sum of squared price errors divided by the Black-Scholes vega of each quote. To first
order, a price error divided by vega is the implied volatility error, so the fit minimizes the implied
volatility errors without an implied volatility inversion at each step.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

INVALID_RESIDUAL = 1.0  # one volatility unit (100%) per quote when the parameters are invalid


@dataclass(frozen=True)
class CalibrationResult:
    parameters: np.ndarray
    model_prices: np.ndarray
    vol_error_rmse: float  # root mean square of (model - market) / vega
    evaluations: int
    seconds: float


def calibrate(pricer: Callable[[np.ndarray], np.ndarray | None], market_prices: np.ndarray, vegas: np.ndarray,
              start: np.ndarray, lower: np.ndarray, upper: np.ndarray, min_vega: float = 1e-3) -> CalibrationResult:
    """Fit the parameters. pricer maps a parameter vector to model prices, or returns None when the
    parameters are not valid for the model."""
    scale = np.maximum(vegas, min_vega)
    evaluations = 0

    def residuals(x: np.ndarray) -> np.ndarray:
        nonlocal evaluations
        evaluations += 1
        prices = pricer(x)
        if prices is None or not np.all(np.isfinite(prices)):
            return np.full(market_prices.size, INVALID_RESIDUAL)
        return (prices - market_prices) / scale

    started = time.perf_counter()
    fit = least_squares(residuals, np.clip(start, lower, upper), bounds=(lower, upper), x_scale="jac")
    seconds = time.perf_counter() - started
    final = pricer(fit.x)
    return CalibrationResult(fit.x, final, float(np.sqrt(np.mean(fit.fun**2))), evaluations, seconds)
