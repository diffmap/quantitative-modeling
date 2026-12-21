"""Daily SPY data, realized variance, HAR-RV, and the log-linear Realized GARCH.

All returns are in percent, and all variances are in percent squared per day.
  * Realized variance (RV): the sum of the squared 5-minute log returns from 09:30 to 16:00, plus the squared
    overnight return. The overnight return is the close-to-close return minus the open-to-close return, so it
    includes the dividend.
  * HAR-RV (Corsi, 2009): RV_{t+1} = b0 + b_d RV_t + b_w mean(RV_{t-4..t}) + b_m mean(RV_{t-21..t}) + e, by OLS.
  * Realized GARCH (Hansen, Huang, and Shek, 2012), log-linear form:
        r_t = mu + sqrt(h_t) z_t,                                   z_t ~ N(0, 1)
        ln h_{t+1} = omega + beta ln h_t + gamma ln x_t
        ln x_t = xi + phi ln h_t + tau1 z_t + tau2 (z_t^2 - 1) + u_t,  u_t ~ N(0, sigma_u^2)
    The second equation ties the realized measure x_t to the latent variance. The tau terms are the leverage effect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from scipy.signal import lfilter

from qmcore.data.storage_layers import silver_dir


def load_spy_daily(sampling_minutes: int = 5) -> pd.DataFrame:
    """One row per trading day: close-to-close return, intraday RV, overnight return, and total RV."""
    minutes = (pl.read_parquet(silver_dir("spy_options") / "underlying_1min.parquet")
               .filter(pl.col("timestamp").dt.minute() % sampling_minutes == 0)
               .with_columns(pl.col("timestamp").dt.date().alias("date"))
               .sort("timestamp"))
    intraday = (minutes.with_columns((100 * pl.col("underlying_price").log().diff().over("date")).alias("r"))
                .group_by("date").agg((pl.col("r") ** 2).sum().alias("rv_intraday"),
                                      (100 * (pl.col("underlying_price").last() / pl.col("underlying_price").first())
                                       .log()).alias("open_to_close"))
                .to_pandas().set_index("date"))
    daily = (pl.read_parquet(silver_dir("yfinance") / "etf_daily.parquet").filter(pl.col("ticker") == "SPY")
             .sort("date").select(pl.col("date").dt.date(), (100 * pl.col("adj_close").log().diff()).alias("ret"))
             .to_pandas().set_index("date"))
    frame = daily.join(intraday, how="inner").dropna()
    frame.index = pd.to_datetime(frame.index)
    frame["overnight"] = frame["ret"] - frame["open_to_close"]
    frame["rv"] = frame["rv_intraday"] + frame["overnight"] ** 2
    return frame[["ret", "rv", "rv_intraday", "overnight"]]


def har_design(rv: np.ndarray) -> np.ndarray:
    """Rows for t = 21, ..., n - 1: [1, RV_t, weekly mean, monthly mean]. Row i predicts RV_{t+1}."""
    rv = np.asarray(rv, dtype=float)
    cumulative = np.concatenate([[0.0], np.cumsum(rv)])
    t = np.arange(21, rv.size)
    weekly = (cumulative[t + 1] - cumulative[t - 4]) / 5
    monthly = (cumulative[t + 1] - cumulative[t - 21]) / 22
    return np.column_stack([np.ones(t.size), rv[t], weekly, monthly])


def fit_har(rv: np.ndarray) -> np.ndarray:
    """OLS coefficients b0, b_d, b_w, b_m."""
    x = har_design(rv)[:-1]
    return np.linalg.lstsq(x, np.asarray(rv)[22:], rcond=None)[0]


def har_forecasts(coefficients: np.ndarray, rv: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Forecasts of RV_{t+1} for t = 21, ..., n - 1. A negative forecast is set to `floor`."""
    return np.maximum(har_design(rv) @ coefficients, floor)


@dataclass(frozen=True)
class RealizedGarch:
    mu: float
    omega: float
    beta: float
    gamma: float
    xi: float
    phi: float
    tau1: float
    tau2: float
    sigma_u: float
    log_likelihood: float = np.nan

    @property
    def persistence(self) -> float:
        return self.beta + self.phi * self.gamma

    def variance(self, returns: np.ndarray, rv: np.ndarray) -> np.ndarray:
        """h_0, ..., h_n. h_0 is the sample variance of the returns; h_n is the forecast for the next day."""
        log_h0 = np.log(np.var(returns))
        log_h = np.empty(len(returns) + 1)
        log_h[0] = log_h0
        drive = self.omega + self.gamma * np.log(rv)
        log_h[1:] = lfilter([1.0], [1.0, -self.beta], drive, zi=[self.beta * log_h0])[0]
        return np.exp(log_h)


def realized_garch_log_likelihood(model: RealizedGarch, returns: np.ndarray, rv: np.ndarray) -> tuple[float, float]:
    """The joint log-likelihood of the returns and the realized measure, and the return part alone."""
    h = model.variance(returns, rv)[:-1]
    z = (returns - model.mu) / np.sqrt(h)
    u = np.log(rv) - model.xi - model.phi * np.log(h) - model.tau1 * z - model.tau2 * (z**2 - 1)
    returns_part = -0.5 * np.sum(np.log(2 * np.pi) + np.log(h) + z**2)
    measure_part = -0.5 * np.sum(np.log(2 * np.pi) + 2 * np.log(model.sigma_u) + (u / model.sigma_u) ** 2)
    return float(returns_part + measure_part), float(returns_part)


def fit_realized_garch(returns: np.ndarray, rv: np.ndarray, start: RealizedGarch | None = None) -> RealizedGarch:
    returns, rv = np.asarray(returns, dtype=float), np.asarray(rv, dtype=float)
    bounds = [(-1, 1), (-2, 2), (0, 0.999), (0, 1), (-3, 3), (0, 2), (-1, 1), (-1, 1), (0.05, 3)]

    def objective(x):
        model = RealizedGarch(*x)
        if model.persistence >= 0.999:
            return 1e10
        with np.errstate(all="ignore"):
            value = -realized_garch_log_likelihood(model, returns, rv)[0]
        return value if np.isfinite(value) else 1e10

    x0 = (np.array([0.05, 0.05, 0.55, 0.4, -0.2, 1.0, -0.1, 0.1, 0.5]) if start is None
          else np.array([start.mu, start.omega, start.beta, start.gamma, start.xi, start.phi, start.tau1, start.tau2,
                         start.sigma_u]))
    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
    return RealizedGarch(*result.x, log_likelihood=-float(result.fun))


def simulate_realized_garch(model: RealizedGarch, days: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Returns and realized measures from the model, for tests."""
    rng = np.random.default_rng(seed)
    z, u = rng.standard_normal(days), model.sigma_u * rng.standard_normal(days)
    log_h = (model.omega + model.gamma * model.xi) / (1 - model.persistence)
    returns, rv = np.empty(days), np.empty(days)
    for t in range(days):
        returns[t] = model.mu + np.exp(0.5 * log_h) * z[t]
        log_x = model.xi + model.phi * log_h + model.tau1 * z[t] + model.tau2 * (z[t] ** 2 - 1) + u[t]
        rv[t] = np.exp(log_x)
        log_h = model.omega + model.beta * log_h + model.gamma * log_x
    return returns, rv
