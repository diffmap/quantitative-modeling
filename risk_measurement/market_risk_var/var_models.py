"""A 5-ETF portfolio and rolling 1-day VaR and ES forecasts by 3 methods.

All quantities are losses in percent of the portfolio value (a loss is positive).
  * Historical simulation (HS): the empirical quantile and tail mean of the last `window` losses.
  * Parametric (delta-normal): VaR = sigma_{t+1} z_q with the RiskMetrics EWMA variance
        sigma^2_{t+1} = lambda sigma^2_t + (1 - lambda) r_t^2,   lambda = 0.94.
    With fixed weights, EWMA on the portfolio return equals w' Sigma_EWMA w, the EWMA covariance form.
  * Filtered historical simulation (FHS, Barone-Adesi et al. and Hull-White): divide each past loss by its EWMA
    volatility, take the empirical quantile of these standardized losses, and scale by sigma_{t+1}.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm

from qmcore.data.storage_layers import silver_dir

WEIGHTS = {"SPY": 0.40, "EFA": 0.15, "TLT": 0.25, "HYG": 0.10, "GLD": 0.10}
METHODS = ["Historical simulation", "Filtered HS", "Parametric normal"]


def load_returns(tickers=tuple(WEIGHTS)) -> pd.DataFrame:
    """Daily log returns in percent (dividends included), on the days that all tickers trade."""
    frame = (pl.read_parquet(silver_dir("yfinance") / "etf_daily.parquet").filter(pl.col("ticker").is_in(tickers))
             .select(pl.col("date"), "ticker", "adj_close").to_pandas()
             .pivot(index="date", columns="ticker", values="adj_close").dropna())
    return (100 * np.log(frame).diff()).dropna()[list(tickers)]


def portfolio_losses(returns: pd.DataFrame, weights=WEIGHTS) -> pd.Series:
    """Loss of a portfolio rebalanced daily to fixed weights (simple returns, in percent)."""
    simple = np.expm1(returns / 100)
    return (-100 * simple @ pd.Series(weights)[returns.columns]).rename("loss")


def ewma_volatility(losses: np.ndarray, lam: float = 0.94, seed_days: int = 30) -> np.ndarray:
    """sigma_1, ..., sigma_n: sigma_t uses losses up to day t - 1. The first variance is the mean of the first
    `seed_days` squared losses."""
    losses = np.asarray(losses, dtype=float)
    variance = np.empty(losses.size + 1)
    variance[0] = np.mean(losses[:seed_days] ** 2)
    for t, loss in enumerate(losses):
        variance[t + 1] = lam * variance[t] + (1 - lam) * loss**2
    return np.sqrt(variance)


def _tail(windows: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Empirical VaR (quantile) and ES (mean of the losses at or above the quantile index) for each row."""
    ordered = np.sort(windows, axis=1)
    start = int(np.floor(q * windows.shape[1]))
    return np.quantile(windows, q, axis=1), ordered[:, start:].mean(axis=1)


def rolling_var_es(losses: pd.Series, levels=(0.975, 0.99), window: int = 500, lam: float = 0.94) -> pd.DataFrame:
    """Columns (measure, level, method) for the days losses.index[window:]."""
    values = losses.to_numpy()
    sigma = ewma_volatility(values, lam)
    past = sliding_window_view(values, window)[:-1]  # row i: days i .. i + window - 1, forecast for day i + window
    standardized = sliding_window_view(values / sigma[:-1], window)[:-1]
    next_sigma = sigma[window:-1]
    columns = pd.MultiIndex.from_product([["VaR", "ES"], levels, METHODS], names=["measure", "level", "method"])
    out = pd.DataFrame(index=losses.index[window:], columns=columns, dtype=float)
    for q in levels:
        hs_var, hs_es = _tail(past, q)
        z_var, z_es = _tail(standardized, q)
        out[("VaR", q, "Historical simulation")], out[("ES", q, "Historical simulation")] = hs_var, hs_es
        out[("VaR", q, "Filtered HS")], out[("ES", q, "Filtered HS")] = next_sigma * z_var, next_sigma * z_es
        out[("VaR", q, "Parametric normal")] = next_sigma * norm.ppf(q)
        out[("ES", q, "Parametric normal")] = next_sigma * norm.pdf(norm.ppf(q)) / (1 - q)
    return out
