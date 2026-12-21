"""Monthly data for 20 ETFs, a rolling-window backtest, and out-of-sample performance measures.

At each month end, a strategy sees only the last `window` months (and, for minimum CVaR, the daily returns of the
last 3 years). It sets the weights for the next month. Between rebalances the weights drift with the returns, and the
turnover is sum |w_new - w_drifted|. A cost of `cost` per unit of turnover is subtracted from the return.

The Sharpe ratio test against 1/N is the Jobson-Korkie test with the Memmel (2003) correction (DeMiguel, Garlappi,
and Uppal, 2009, use it):
    z = (SR_i - SR_n) / sqrt(theta / T),   theta = 2 - 2 rho + (SR_i^2 + SR_n^2 - 2 SR_i SR_n rho^2) / 2,
with monthly Sharpe ratios and the correlation rho of the 2 excess return series.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm

from qmcore.data.storage_layers import silver_dir

GROUPS = {
    **{t: "US equity" for t in ["SPY", "QQQ", "IWM", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]},
    "EFA": "International equity", "EEM": "International equity",
    # SHY (1-3 year Treasuries) is left out: it is close to cash, and the T-bill rate is already the risk-free asset.
    **{t: "Bonds" for t in ["IEF", "TLT", "TIP", "LQD", "HYG"]},
    "GLD": "Gold",
}


def load_prices() -> pd.DataFrame:
    """Daily adjusted close for the ETFs in GROUPS, on the days that all of them trade."""
    frame = (pl.read_parquet(silver_dir("yfinance") / "etf_daily.parquet").filter(pl.col("ticker").is_in(list(GROUPS)))
             .select("date", "ticker", "adj_close").to_pandas()
             .pivot(index="date", columns="ticker", values="adj_close").dropna())
    return frame[list(GROUPS)]


def monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple returns between month-end closes. The last month is dropped if it is not complete."""
    month_end = prices.groupby(prices.index.to_period("M")).tail(1)
    returns = month_end.pct_change().dropna()
    returns.index = returns.index.to_period("M")
    last_day = prices.index[-1]
    if last_day != last_day + pd.offsets.BMonthEnd(0):
        returns = returns.iloc[:-1]
    return returns


def risk_free_monthly(months: pd.PeriodIndex) -> pd.Series:
    """Monthly return of 3-month T-bills: the mean DTB3 yield of the month / 12."""
    fred = pl.read_parquet(silver_dir("fred") / "wide.parquet").select("date", "DTB3").drop_nulls().to_pandas()
    fred = fred.set_index("date")["DTB3"]
    monthly = fred.groupby(fred.index.to_period("M")).mean() / 1200
    return monthly.reindex(months).ffill()


Strategy = Callable[[pd.DataFrame, pd.DataFrame, np.ndarray | None], np.ndarray]


def run(strategies: dict[str, Strategy], returns: pd.DataFrame, daily: pd.DataFrame, window: int = 60,
        cost: float = 0.001) -> dict[str, pd.DataFrame]:
    """Each strategy gets (monthly window, daily returns up to the rebalance day, previous drifted weights).
    Returns, for each strategy, a frame with the gross return, the net return, the turnover, and the weights."""
    out = {}
    for name, strategy in strategies.items():
        rows, previous = [], None
        for t in range(window, len(returns)):
            history = returns.iloc[t - window:t]
            end = history.index[-1].end_time
            weights = strategy(history, daily.loc[:end], previous)
            turnover = np.abs(weights - previous).sum() if previous is not None else np.abs(weights).sum()
            r = returns.iloc[t].to_numpy()
            gross = float(weights @ r)
            rows.append({"month": returns.index[t], "gross": gross, "net": gross - cost * turnover,
                         "turnover": turnover, **dict(zip(returns.columns, weights))})
            previous = weights * (1 + r) / (1 + gross)
        out[name] = pd.DataFrame(rows).set_index("month")
    return out


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return float((1 - wealth / wealth.cummax()).max())


def memmel_test(excess_a: np.ndarray, excess_b: np.ndarray) -> float:
    """Two-sided p-value for equal Sharpe ratios."""
    sr_a, sr_b = excess_a.mean() / excess_a.std(), excess_b.mean() / excess_b.std()
    rho = np.corrcoef(excess_a, excess_b)[0, 1]
    theta = 2 - 2 * rho + 0.5 * (sr_a**2 + sr_b**2 - 2 * sr_a * sr_b * rho**2)
    if theta <= 0:  # identical series
        return 1.0
    z = (sr_a - sr_b) / np.sqrt(theta / excess_a.size)
    return float(2 * norm.sf(abs(z)))


def performance(results: dict[str, pd.DataFrame], risk_free: pd.Series, benchmark: str = "1/N") -> pd.DataFrame:
    rows = {}
    base = results[benchmark]["net"] - risk_free.reindex(results[benchmark].index)
    for name, frame in results.items():
        excess = frame["net"] - risk_free.reindex(frame.index)
        rows[name] = {
            "Return (%)": 1200 * frame["net"].mean(),
            "Vol. (%)": 100 * np.sqrt(12) * frame["net"].std(),
            "Sharpe": np.sqrt(12) * excess.mean() / excess.std(),
            "Max DD (%)": 100 * max_drawdown(frame["net"]),
            "Turnover (%/mo)": 100 * frame["turnover"].iloc[1:].mean(),
            "p vs 1/N": np.nan if name == benchmark else memmel_test(excess.to_numpy(), base.to_numpy()),
        }
    return pd.DataFrame(rows).T
