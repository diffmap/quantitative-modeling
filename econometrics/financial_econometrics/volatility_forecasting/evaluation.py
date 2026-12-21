"""Forecast evaluation: QLIKE and MSE losses, paired t-tests, and Mincer-Zarnowitz regressions.

The true variance is not observed, so the losses compare each forecast f with a noisy proxy y (realized variance).
Patton (2011) showed that only a few losses rank forecasts correctly with a noisy proxy. MSE and QLIKE are 2 of them:
    MSE(y, f)   = (y - f)^2
    QLIKE(y, f) = y / f - ln(y / f) - 1      (0 for a perfect forecast; it penalizes forecasts that are too low)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def mse(proxy: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    return (np.asarray(proxy) - np.asarray(forecast)) ** 2


def qlike(proxy: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    ratio = np.asarray(proxy) / np.asarray(forecast)
    return ratio - np.log(ratio) - 1


def mincer_zarnowitz(proxy: np.ndarray, forecast: np.ndarray, lags: int = 5) -> dict[str, float]:
    """OLS y = a + b f + e with Newey-West errors. An unbiased forecast has a = 0 and b = 1.
    The Wald p-value tests a = 0 and b = 1 together."""
    result = sm.OLS(np.asarray(proxy), sm.add_constant(np.asarray(forecast))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    wald = result.f_test((np.eye(2), np.array([0.0, 1.0])))
    return {"a": float(result.params[0]), "b": float(result.params[1]), "R2": float(result.rsquared),
            "p (a=0, b=1)": float(wald.pvalue)}


def paired_loss_tests(losses: pd.DataFrame, benchmark: str) -> pd.Series:
    """Return paired, two-sided t-test p-values against one named benchmark.

    The test uses daily loss differences and assumes that those differences are independent across days.
    It does not adjust for the number of models compared.
    """
    if benchmark not in losses:
        raise KeyError(f"Unknown benchmark: {benchmark}")
    reference = losses[benchmark].to_numpy()
    p_values = {}
    for model in losses.columns:
        difference = losses[model].to_numpy() - reference
        p_values[model] = (1.0 if model == benchmark else
                           float(stats.ttest_1samp(difference, 0.0).pvalue))
    return pd.Series(p_values, name=f"p vs {benchmark}")
