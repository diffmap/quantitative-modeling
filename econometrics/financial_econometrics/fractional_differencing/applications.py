"""Applications of fractional differencing to market data, and the Monte Carlo studies of the estimators of d.

  * Monte Carlo: the bias and RMSE of GPH, local Whittle, and exact local Whittle over d, with a short-memory AR(1)
    term, and on a short-memory series with rare level shifts (Diebold and Inoue 2001), which has no long memory.
  * Memory of market series: d with 95% intervals, next to the ADF and KPSS tests.
  * Lopez de Prado (2018, chapter 5): the smallest d at which the FFD log price passes the ADF test, the memory that
    it keeps, and an out-of-sample test of the FFD feature as a predictor of the next 5-day return.
  * Forecasts of log realized variance: ARFIMA(1, d, 0) against HAR (Corsi 2009), with a Diebold-Mariano test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from econometrics.financial_econometrics.cointegration.cointegration import adf, critical_value_5pct
from econometrics.financial_econometrics.fractional_differencing.fracdiff import ffd, ffd_weights, frac_diff, weights
from econometrics.financial_econometrics.fractional_differencing.long_memory import (
    ESTIMATORS, _shimotsu_mean, exact_local_whittle, simulate_arfima)
from econometrics.financial_econometrics.volatility_forecasting.realized import fit_har, har_design, load_spy_daily
from qmcore.data.storage_layers import silver_dir

KPSS_5PCT = 0.463


def level_shift_series(n: int, rng: np.random.Generator, phi: float = 0.5, switch: float = 0.002,
                       size: float = 1.0) -> np.ndarray:
    """A short-memory AR(1) plus a mean that switches between -size and +size with probability `switch` each day."""
    regime = np.cumsum(rng.random(n) < switch) % 2
    return size * (2 * regime - 1) + simulate_arfima(n, 0.0, rng, phi=phi)


def estimator_study(ds: list[float], n: int, runs: int, phi: float = 0.0, power: float = 0.65,
                    seed: int = 0, jobs: int = -1) -> pd.DataFrame:
    """One row per (true d, run, estimator): the estimate of d."""
    from joblib import Parallel, delayed

    def one(d: float, run: int) -> list[dict]:
        x = simulate_arfima(n, d, np.random.default_rng([seed, run, int(round(100 * d))]), phi=phi)
        m = int(n**power)
        return [{"d": d, "run": run, "estimator": name, "estimate": f(x, m).d} for name, f in ESTIMATORS.items()]

    rows = Parallel(n_jobs=jobs)(delayed(one)(d, run) for d in ds for run in range(runs))
    return pd.DataFrame([row for block in rows for row in block])


def kpss(x: np.ndarray, lags: int | None = None) -> float:
    """The KPSS level-stationarity statistic with a Bartlett long-run variance. Reject at 5% above 0.463."""
    e = np.asarray(x, float) - np.mean(x)
    n = len(e)
    lags = int(np.ceil(12 * (n / 100) ** 0.25)) if lags is None else lags
    long_run = e @ e / n
    for k in range(1, lags + 1):
        long_run += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(np.sum(np.cumsum(e) ** 2) / (n**2 * long_run))


def load_market_series(start: str = "2000-01-01", end: str = "2025-12-31") -> dict[str, pd.Series]:
    """Daily log VIX, the 10-year Treasury yield, the credit spread DBAA - DGS10, the SPY log price, and the SPY log
    realized variance (from 2017, the start of the 1-minute data)."""
    fred = (pl.read_parquet(silver_dir("fred") / "wide.parquet").select("date", "VIXCLS", "DGS10", "DBAA")
            .filter(pl.col("date").is_between(pl.lit(start).str.to_datetime(), pl.lit(end).str.to_datetime()))
            .to_pandas().set_index("date"))
    spy = (pl.read_parquet(silver_dir("yfinance") / "etf_daily.parquet").filter(pl.col("ticker") == "SPY")
           .select("date", "adj_close").to_pandas().set_index("date")["adj_close"])
    spy = spy[(spy.index >= start) & (spy.index <= end)]
    return {
        "log VIX": np.log(fred["VIXCLS"].dropna()),
        "10-year yield": fred["DGS10"].dropna(),
        "credit spread": (fred["DBAA"] - fred["DGS10"]).dropna(),
        "SPY log price": np.log(spy),
        "SPY log RV": np.log(load_spy_daily()["rv"]),
    }


def memory_table(series: dict[str, pd.Series], power: float = 0.65) -> pd.DataFrame:
    """For each series: the 3 estimates of d with the ELW 95% interval, and the ADF and KPSS statistics."""
    rows = {}
    for name, s in series.items():
        x = s.to_numpy()
        m = int(len(x) ** power)
        elw = exact_local_whittle(x, m)
        rows[name] = {
            "days": len(x), "GPH": ESTIMATORS["GPH"](x, m).d, "LW": ESTIMATORS["local Whittle"](x, m).d,
            "ELW": elw.d, "ELW low": elw.interval()[0], "ELW high": elw.interval()[1],
            "ADF": adf(x), "ADF 5%": critical_value_5pct(1, len(x)), "KPSS": kpss(x),
        }
    return pd.DataFrame(rows).T


def ffd_order_table(log_price: np.ndarray, ds: np.ndarray, threshold: float = 1e-4) -> pd.DataFrame:
    """For each d: the FFD window, the sum of its weights, ADF and KPSS, and the correlation with the level.

    The weight sum is the share of a linear trend in the level that passes through the FFD filter. It is 0 only for
    d = 1. For d < 1 the truncated weights sum to w_{L-1}(d - 1) > 0, because (1 - L)^d / (1 - L) = (1 - L)^(d - 1).
    """
    rows = []
    for d in ds:
        y = ffd(log_price, d, threshold)
        keep = ~np.isnan(y)
        rows.append({"d": d, "window": int(len(y) - keep.sum() + 1),
                     "weight sum": float(ffd_weights(d, threshold).sum()), "ADF": adf(y[keep]),
                     "ADF 5%": critical_value_5pct(1, int(keep.sum())), "KPSS": kpss(y[keep]),
                     "corr with log price": float(np.corrcoef(y[keep], log_price[keep])[0, 1])})
    return pd.DataFrame(rows).set_index("d")


def minimum_order(log_price: np.ndarray, ds: np.ndarray, threshold: float = 1e-4) -> float:
    """The smallest d on the grid at which the FFD series rejects a unit root at 5%."""
    table = ffd_order_table(log_price, ds, threshold)
    passing = table.index[table["ADF"] < table["ADF 5%"]]
    return float(passing.min()) if len(passing) else float(ds.max())


def ffd_return_forecast(log_price: np.ndarray, ds: np.ndarray, first: int, horizon: int = 5, refit: int = 252,
                        threshold: float = 1e-4, fixed_d: float | None = None) -> pd.DataFrame:
    """Out-of-sample forecasts of the next `horizon`-day log return from the FFD feature at day t.

    Every `refit` days, d is the minimum order on the history so far (or `fixed_d`), and an OLS of the forward return
    on the feature uses the history so far. Forecasts are made every `horizon` days, so the targets do not overlap.
    The benchmark is the historical mean return.
    """
    rows = []
    for start in range(first, len(log_price) - horizon, refit):
        history = log_price[:start]
        d = fixed_d if fixed_d is not None else minimum_order(history, ds, threshold)
        feature = ffd(log_price, d, threshold)
        forward = np.r_[log_price[horizon:] - log_price[:-horizon], np.full(horizon, np.nan)]
        train = np.arange(len(history) - horizon)
        train = train[~np.isnan(feature[train])][::horizon]
        slope, intercept = np.polyfit(feature[train], forward[train], 1)
        mean = forward[train].mean()
        for t in range(start, min(start + refit, len(log_price) - horizon), horizon):
            rows.append({"t": t, "d": d, "actual": forward[t], "model": intercept + slope * feature[t],
                         "mean": mean})
    return pd.DataFrame(rows)


def oos_r2(forecasts: pd.DataFrame) -> float:
    """Campbell-Thompson out-of-sample R^2 of the model against the historical mean."""
    model = np.sum((forecasts["actual"] - forecasts["model"]) ** 2)
    return float(1 - model / np.sum((forecasts["actual"] - forecasts["mean"]) ** 2))


def arfima_forecasts(x: np.ndarray, first: int, refit: int = 21, d: float | None = None) -> np.ndarray:
    """One-day forecasts of x_{t+1} for t = first - 1, ..., n - 2 from ARFIMA(1, d, 0), refit every `refit` days.

    With z = x - mu and y = (1 - L)^d z (expanding window), y_t = phi y_{t-1} + u_t. The forecast is
    z_{t+1} = phi y_t - sum_{k=1}^{t+1} w_k z_{t+1-k}. Without a fixed d, d is the exact local Whittle estimate on the
    history so far.
    """
    n = len(x)
    out = np.empty(n - first)
    for start in range(first, n, refit):
        history = x[:start]
        order = exact_local_whittle(history).d if d is None else d
        mu = _shimotsu_mean(history, order)
        y = frac_diff(history - mu, order)
        phi = float(y[1:] @ y[:-1] / (y[:-1] @ y[:-1]))
        w = weights(order, n + 1)
        for t in range(start - 1, min(start - 1 + refit, n - 1)):
            z = x[: t + 1] - mu
            y_t = w[: t + 1] @ z[::-1]
            out[t + 1 - first] = mu + phi * y_t - w[1 : t + 2] @ z[::-1]
    return out


def har_log_forecasts(x: np.ndarray, first: int, refit: int = 21) -> np.ndarray:
    """One-day forecasts of x_{t+1} for t = first - 1, ..., n - 2 from HAR on x, refit every `refit` days."""
    n = len(x)
    design = har_design(x)
    out = np.empty(n - first)
    for start in range(first, n, refit):
        coefficients = fit_har(x[:start])
        rows = np.arange(start - 1, min(start - 1 + refit, n - 1)) - 21
        out[rows + 22 - first] = design[rows] @ coefficients
    return out


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 5) -> tuple[float, float]:
    """(mean of loss_a - loss_b, t-statistic with a Newey-West variance). Negative means model a is better."""
    diff = np.asarray(loss_a) - np.asarray(loss_b)
    e = diff - diff.mean()
    n = len(e)
    long_run = e @ e / n
    for k in range(1, lags + 1):
        long_run += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(diff.mean()), float(diff.mean() / np.sqrt(long_run / n))


def clark_west(forecasts: pd.DataFrame) -> float:
    """The Clark-West (2007) t-statistic for nested models: does the model beat the historical mean?

    f_t = (a - m0)^2 - [(a - m1)^2 - (m0 - m1)^2], with a the actual value, m0 the mean, and m1 the model. The
    adjustment removes the noise that estimating the extra slope adds. The forecasts do not overlap, so the
    statistic uses the plain standard error. Reject "no predictability" at 5% (one-sided) above 1.645.
    """
    a, m0, m1 = forecasts["actual"], forecasts["mean"], forecasts["model"]
    f = (a - m0) ** 2 - ((a - m1) ** 2 - (m0 - m1) ** 2)
    return float(f.mean() / (f.std(ddof=1) / np.sqrt(len(f))))
