"""Rolling-window, 1-day-ahead variance forecasts.

At each refit day, every model is fitted on the last `window` days (warm-started from its previous fit). The model
then forecasts each of the next `refit_every` days with fixed parameters, from the data up to the day before.
So every forecast uses only past data.

The GARCH-type variance path starts at the first day of the window, with h_0 equal to the sample variance of the
window. The arch package uses a backcast for h_0 instead. The choice has no effect on the forecasts: the first
forecast comes 1,000 days after h_0, and a test on the SPY sample with 2 h_0 changed no forecast in any refit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from econometrics.financial_econometrics.volatility_forecasting import garch
from econometrics.financial_econometrics.volatility_forecasting.realized import (fit_har, fit_realized_garch, har_forecasts)

GARCH_SPECS = {
    "GARCH-N": (garch.Model.GARCH, garch.Innovation.NORMAL),
    "GARCH-t": (garch.Model.GARCH, garch.Innovation.STUDENT_T),
    "GJR-t": (garch.Model.GJR, garch.Innovation.STUDENT_T),
    "EGARCH-t": (garch.Model.EGARCH, garch.Innovation.STUDENT_T),
}
MODELS = list(GARCH_SPECS) + ["HAR-RV", "Realized GARCH"]


def rolling_forecasts(data: pd.DataFrame, window: int = 1000, refit_every: int = 21) -> pd.DataFrame:
    """Forecasts for the days data.index[window:], one column for each model in MODELS."""
    returns, rv = data["ret"].to_numpy(), data["rv"].to_numpy()
    out = np.full((len(data) - window, len(MODELS)), np.nan)
    previous = {}
    for start in range(window, len(data), refit_every):
        end = min(start + refit_every, len(data))
        train = slice(start - window, start)
        # history[t] for t < end: the window plus the new days; forecast for day d uses history up to d - 1
        history = slice(start - window, end - 1)
        rows = slice(start - window, end - window)
        for j, (name, (model, innovation)) in enumerate(GARCH_SPECS.items()):
            start_values = garch.start_from(previous[name]) if name in previous else None
            fitted = garch.fit(returns[train], model, innovation, start_values)
            previous[name] = fitted
            h = garch.variance_path(model, fitted.params, returns[history] - fitted.mu, float(returns[train].var()))
            out[rows, j] = h[window:]
        coefficients = fit_har(rv[train])
        out[rows, len(GARCH_SPECS)] = har_forecasts(coefficients, rv[history])[window - 22:]
        fitted_rg = fit_realized_garch(returns[train], rv[train], previous.get("Realized GARCH"))
        previous["Realized GARCH"] = fitted_rg
        out[rows, len(GARCH_SPECS) + 1] = fitted_rg.variance(returns[history], rv[history])[window:]
    return pd.DataFrame(out, index=data.index[window:], columns=MODELS)
