"""Data, GJR-t margins, and the out-of-sample VaR study for an equal-weight portfolio of 4 ETFs.

The study fits all models once on the training period and keeps the parameters fixed in the test period. The GARCH
and DCC/BEKK filters run forward with the fixed parameters, so the volatility and the correlation still change.

  * Copula methods: r_i = mu_i + sqrt(h_i,t) z_i, where z_i has a standardized Student-t margin (from GJR-t) and the
    copula joins the z_i. The VaR is the quantile of S simulated portfolio losses. The simulated z do not depend on
    the day, so one set of S draws serves all days.
  * DCC-normal and BEKK-normal: the portfolio return is normal with the variance w' H_t w.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm, t as student

from econometrics.financial_econometrics.volatility_forecasting import garch
from econometrics.financial_econometrics.volatility_forecasting.garch import Innovation, Model
from qmcore.data.storage_layers import silver_dir

TICKERS = ["SPY", "EFA", "EEM", "HYG"]
TRAIN_END = "2016-12-31"


def load_returns() -> pd.DataFrame:
    """Daily simple returns in percent, on the days that all 4 ETFs trade."""
    frame = (pl.read_parquet(silver_dir("yfinance") / "etf_daily.parquet").filter(pl.col("ticker").is_in(TICKERS))
             .select("date", "ticker", "adj_close").to_pandas()
             .pivot(index="date", columns="ticker", values="adj_close").dropna()[TICKERS])
    return 100 * frame.pct_change().dropna()


def fit_margins(train: pd.DataFrame) -> dict[str, garch.GarchFit]:
    return {c: garch.fit(train[c].to_numpy(), Model.GJR, Innovation.STUDENT_T) for c in train}


def standardized(fits: dict[str, garch.GarchFit], returns: pd.DataFrame, h0: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """(z, h): standardized residuals and variances with fixed parameters. h0 is the first variance of each asset."""
    z, h = [], []
    for c, f in fits.items():
        eps = returns[c].to_numpy() - f.mu
        variance = garch.variance_path(f.model, f.params, eps, h0[c])[:-1]
        z.append(eps / np.sqrt(variance))
        h.append(variance)
    return np.column_stack(z), np.column_stack(h)


def to_uniform(z: np.ndarray, fits: dict[str, garch.GarchFit]) -> np.ndarray:
    """Probability integral transform with the fitted standardized Student-t of each asset."""
    nu = np.array([f.shape[0] for f in fits.values()])
    return student.cdf(z * np.sqrt(nu / (nu - 2)), nu)


def from_uniform(u: np.ndarray, fits: dict[str, garch.GarchFit]) -> np.ndarray:
    nu = np.array([f.shape[0] for f in fits.values()])
    return student.ppf(u, nu) / np.sqrt(nu / (nu - 2))


def copula_var(copula, fits, h: np.ndarray, weights: np.ndarray, levels: tuple[float, ...], draws: int,
               rng: np.random.Generator, chunk: int = 250) -> np.ndarray:
    """VaR of the portfolio loss -w'r for each day (rows) and level (columns)."""
    z = from_uniform(copula.simulate(draws, rng), fits)
    mu = np.array([f.mu for f in fits.values()])
    out = np.empty((len(h), len(levels)))
    for start in range(0, len(h), chunk):
        sd = np.sqrt(h[start:start + chunk])
        losses = -(mu @ weights + (sd * weights) @ z.T)  # days x draws
        out[start:start + chunk] = np.quantile(losses, levels, axis=1).T
    return out


def normal_var(cov: np.ndarray, mu: np.ndarray, weights: np.ndarray, levels: tuple[float, ...]) -> np.ndarray:
    sd = np.sqrt(np.einsum("i,tij,j->t", weights, cov, weights))
    return -(mu @ weights) + sd[:, None] * norm.ppf(levels)[None, :]


def empirical_tail_dependence(u: np.ndarray, v: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """lambda_L(q) = P(U < q, V < q) / q and lambda_U(q) = P(U > 1 - q, V > 1 - q) / q."""
    lower = np.array([np.mean((u < x) & (v < x)) / x for x in q])
    upper = np.array([np.mean((u > 1 - x) & (v > 1 - x)) / x for x in q])
    return lower, upper
