"""Out-of-sample forecast tests: an expanding-window backtest, RMSE, and the Diebold-Mariano test."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

Forecaster = Callable[[pd.DataFrame, Sequence[int]], dict[int, np.ndarray]]


def backtest(yields: pd.DataFrame, models: Sequence[Forecaster], first_origin: pd.Timestamp,
             horizons: Sequence[int]) -> pd.DataFrame:
    """Forecast from each month-end origin with only the data up to that origin.

    Each model sees the rows of `yields` up to and including the origin. The model is
    estimated again at each origin (or on its own schedule). Returns one row for each origin,
    horizon, model, and maturity, with the forecast, the actual yield, and the error in bp.
    """
    origins = yields.index[yields.index >= first_origin]
    records = []
    for i, origin in enumerate(origins):
        history = yields.loc[:origin]
        position = yields.index.get_loc(origin)
        usable = [h for h in horizons if position + h < len(yields)]
        if not usable:
            break
        for model in models:
            forecasts = model(history, usable)
            for h in usable:
                actual = yields.iloc[position + h]
                for maturity, forecast in zip(yields.columns, forecasts[h]):
                    records.append({"origin": origin, "target": yields.index[position + h],
                                    "horizon": h, "model": model.name, "maturity": maturity,
                                    "forecast": forecast, "actual": actual[maturity],
                                    "error_bp": (forecast - actual[maturity]) * 100})
    return pd.DataFrame(records)


def rmse_table(results: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return the RMSE in bp with one row for each model and one column for each maturity."""
    subset = results[results.horizon == horizon]
    return subset.pivot_table(index="model", columns="maturity", values="error_bp",
                              aggfunc=lambda e: float(np.sqrt(np.mean(np.square(e)))), sort=False)


def diebold_mariano(errors_model: np.ndarray, errors_benchmark: np.ndarray,
                    horizon: int) -> tuple[float, float]:
    """Test equal squared-error loss of 2 forecasts. Return the statistic and the 2-sided p-value.

    The loss difference is d = e_model^2 - e_benchmark^2, so a negative statistic means that the
    model is more accurate than the benchmark. h-step forecasts overlap, so the variance of the
    mean of d uses Newey-West weights with h - 1 lags. The statistic has the small-sample
    correction of Harvey, Leybourne, and Newbold (1997) and uses a t distribution with T - 1
    degrees of freedom.
    """
    d = np.asarray(errors_model, dtype=float) ** 2 - np.asarray(errors_benchmark, dtype=float) ** 2
    t = d.size
    centered = d - d.mean()
    long_run_var = centered @ centered / t
    for lag in range(1, horizon):
        weight = 1.0 - lag / horizon
        long_run_var += 2.0 * weight * (centered[lag:] @ centered[:-lag]) / t
    statistic = d.mean() / np.sqrt(long_run_var / t)
    statistic *= np.sqrt((t + 1 - 2 * horizon + horizon * (horizon - 1) / t) / t)
    p_value = 2.0 * stats.t.sf(abs(statistic), df=t - 1)
    return float(statistic), float(p_value)


def diebold_mariano_table(results: pd.DataFrame, horizon: int,
                          benchmark: str = "Random walk") -> pd.DataFrame:
    """Return the Diebold-Mariano statistic against the benchmark for each model and maturity."""
    subset = results[results.horizon == horizon]
    base = subset[subset.model == benchmark].set_index(["origin", "maturity"]).error_bp
    rows = {}
    for model in subset.model.unique():
        if model == benchmark:
            continue
        errors = subset[subset.model == model].set_index(["origin", "maturity"]).error_bp
        rows[model] = {
            maturity: diebold_mariano(errors.xs(maturity, level="maturity").to_numpy(),
                                      base.xs(maturity, level="maturity").to_numpy(), horizon)[0]
            for maturity in subset.maturity.unique()
        }
    return pd.DataFrame(rows).T
