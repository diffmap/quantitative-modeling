"""Weekly ETF data and a rolling pairs-trading backtest.

Each period has a formation window (the last `formation` weeks) and a trading window (the next 26 weeks):
  1. Formation: run the Engle-Granger test on the log prices of all 210 pairs of the 21 ETFs. Keep the
     `n_pairs` pairs with the most negative statistic among those that reject at 5%.
  2. Signal: the z-score of the spread.
       * OLS hedge: s_t = ln y_t - c - beta ln x_t with the formation (c, beta), and z = (s - mu) / sigma_eq from an
         Ornstein-Uhlenbeck fit to the formation spread.
       * Kalman hedge: z = e_t / sqrt(F_t), the standardized one-step prediction error of the Kalman filter, with
         (q, r) from the formation window. The hedge ratio changes every week.
  3. Position: short the spread when z > entry, long when z < -entry, close when |z| < exit or when z crosses 0, and
     close all at the end of the trading window. A position of 1 holds 1 / (1 + |beta|) in y and -beta / (1 + |beta|) in x.
  4. Return: the position at the end of week t earns the returns of week t + 1. Each pair has 1 / n_pairs of the
     capital, and idle capital earns 0. The cost is `cost` times the change in the absolute weights.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
import polars as pl

from econometrics.financial_econometrics.cointegration.cointegration import engle_granger
from econometrics.financial_econometrics.cointegration.spread import fit_kalman, fit_ou, kalman_filter
from qmcore.data.storage_layers import silver_dir

TRADING_WEEKS = 26


class Hedge(StrEnum):
    OLS = "OLS"
    KALMAN = "Kalman"


@dataclass(frozen=True)
class Rule:
    entry: float = 2.0
    exit: float = 0.0
    formation: int = 104
    hedge: Hedge = Hedge.OLS
    n_pairs: int = 5

    @property
    def label(self) -> str:
        return f"{self.hedge}, {self.formation}w, entry {self.entry:g}, exit {self.exit:g}"


def load_weekly_prices() -> pd.DataFrame:
    """Friday adjusted closes of the 21 ETFs, from the first week in which all of them trade."""
    frame = (pl.read_parquet(silver_dir("yfinance") / "etf_daily.parquet").select("date", "ticker", "adj_close")
             .to_pandas().pivot(index="date", columns="ticker", values="adj_close").dropna())
    weekly = frame.resample("W-FRI").last().dropna()
    return weekly if weekly.index[-1] <= frame.index[-1] else weekly.iloc[:-1]  # drop a week that is not complete


def select_pairs(log_prices: pd.DataFrame, n_pairs: int) -> list[tuple[str, str, float]]:
    """(y, x, statistic) of the best cointegrated pairs. y is the first ticker in alphabetical order."""
    tests = []
    for y, x in itertools.combinations(sorted(log_prices.columns), 2):
        result = engle_granger(log_prices[y].to_numpy(), log_prices[x].to_numpy())
        if result.cointegrated:
            tests.append((y, x, result.statistic))
    return sorted(tests, key=lambda item: item[2])[:n_pairs]


def _positions(z: np.ndarray, entry: float, exit: float) -> np.ndarray:
    position, out = 0.0, np.zeros(len(z))
    for t, value in enumerate(z):
        if position == 0 and abs(value) > entry:
            position = -np.sign(value)
        elif position != 0 and (abs(value) < exit or np.sign(value) == position):
            position = 0.0
        out[t] = position
    out[-1] = 0.0  # close at the end of the trading window
    return out


def signal(log_prices: pd.DataFrame, y: str, x: str, start: int, formation: int, hedge: Hedge
           ) -> tuple[np.ndarray, np.ndarray]:
    """(z, beta) for each week of the trading window [start, start + 26)."""
    form = slice(start - formation, start)
    trade = slice(start, start + TRADING_WEEKS)
    ly, lx = log_prices[y].to_numpy(), log_prices[x].to_numpy()
    if hedge is Hedge.OLS:
        fit = engle_granger(ly[form], lx[form])
        ou = fit_ou(fit.residuals)
        z = (ly[trade] - fit.intercept - fit.beta * lx[trade] - ou.mu) / ou.sigma_eq
        return z, np.full(len(z), fit.beta)
    q, r = fit_kalman(ly[form], lx[form])
    path = kalman_filter(ly[start - formation:start + TRADING_WEEKS], lx[start - formation:start + TRADING_WEEKS], q, r)
    z = (path.error / np.sqrt(path.error_variance))[formation:]
    # e_t uses the state from week t - 1, so the position uses the same hedge ratio.
    return z, np.concatenate([[path.state[formation - 1, 1]], path.state[formation:-1, 1]])


def trade(log_prices: pd.DataFrame, y: str, x: str, start: int, z: np.ndarray, beta: np.ndarray, entry: float,
          exit: float, cost: float) -> pd.DataFrame:
    """Weekly net return, turnover, and position of one pair in the trading window."""
    position = _positions(z, entry, exit)
    scale = 1 + np.abs(beta)
    weights = np.column_stack([position / scale, -position * beta / scale])
    prices = log_prices[[y, x]].to_numpy()[start:start + len(z) + 1]
    gross = np.sum(weights * (np.exp(np.diff(prices, axis=0)) - 1), axis=1)
    turnover = np.abs(np.diff(np.vstack([np.zeros(2), weights]), axis=0)).sum(axis=1)
    return pd.DataFrame({"net": gross - cost * turnover, "turnover": turnover, "position": position},
                        index=log_prices.index[start + 1:start + 1 + len(z)])


def run_grid(log_prices: pd.DataFrame, rules: list[Rule], first: int, cost: float = 0.0005) -> dict[Rule, pd.DataFrame]:
    """Weekly portfolio returns of each rule from week `first` on, so that all rules share the test weeks.
    The pair selection and the signals depend only on (formation, hedge, n_pairs), so they are computed once."""
    starts = range(first, len(log_prices) - TRADING_WEEKS, TRADING_WEEKS)
    weeks = log_prices.index[first + 1:starts[-1] + 1 + TRADING_WEEKS]
    out = {}
    for key in {(r.formation, r.hedge, r.n_pairs) for r in rules}:
        formation, hedge, n_pairs = key
        signals = {}
        for start in starts:
            chosen = select_pairs(log_prices.iloc[start - formation:start], n_pairs)
            signals[start] = [(y, x, *signal(log_prices, y, x, start, formation, hedge)) for y, x, _ in chosen]
        for rule in (r for r in rules if (r.formation, r.hedge, r.n_pairs) == key):
            pieces = []
            for start, legs in signals.items():
                legs = [trade(log_prices, y, x, start, z, beta, rule.entry, rule.exit, cost) for y, x, z, beta in legs]
                if not legs:
                    continue
                opened = sum(int(((leg["position"] != 0) & (leg["position"].shift(fill_value=0) == 0)).sum())
                             for leg in legs)
                piece = pd.DataFrame({"net": sum(leg["net"] for leg in legs) / n_pairs,
                                      "turnover": sum(leg["turnover"] for leg in legs) / n_pairs,
                                      "trades": 0}, index=legs[0].index)
                piece.iloc[0, 2] = opened
                pieces.append(piece)
            out[rule] = pd.concat(pieces).reindex(weeks).fillna(0.0)
    return out


def lookahead(log_prices: pd.DataFrame, rule: Rule, first: int, cost: float = 0.0005) -> pd.Series:
    """The wrong backtest, for comparison: select pairs and fit the OLS spread on a window, then trade the last 26
    weeks of the same window. The pair selection then sees the prices that it trades."""
    pieces = []
    for start in range(first, len(log_prices) - TRADING_WEEKS, TRADING_WEEKS):
        window = log_prices.iloc[start - rule.formation:start]
        legs = []
        for y, x, _ in select_pairs(window, rule.n_pairs):
            fit = engle_granger(window[y].to_numpy(), window[x].to_numpy())
            ou = fit_ou(fit.residuals)
            z = (fit.residuals[-TRADING_WEEKS:] - ou.mu) / ou.sigma_eq
            legs.append(trade(log_prices, y, x, start - TRADING_WEEKS, z[:-1], np.full(TRADING_WEEKS - 1, fit.beta),
                              rule.entry, rule.exit, cost)["net"])
        if legs:
            pieces.append(sum(legs) / rule.n_pairs)
    return pd.concat(pieces)


def persistence(log_prices: pd.DataFrame, formation: int, first: int, n_pairs: int = 5) -> tuple[float, int, list]:
    """(share still cointegrated, number of pairs, formation half-lives): each selected pair is tested again with
    Engle-Granger on the next `formation` weeks."""
    still, half_lives = [], []
    for start in range(first, len(log_prices) - formation + 1, TRADING_WEEKS):
        window = log_prices.iloc[start - formation:start]
        for y, x, _ in select_pairs(window, n_pairs):
            half_lives.append(fit_ou(engle_granger(window[y].to_numpy(), window[x].to_numpy()).residuals).half_life)
            after = log_prices.iloc[start:start + formation]
            still.append(engle_granger(after[y].to_numpy(), after[x].to_numpy()).cointegrated)
    return float(np.mean(still)), len(still), half_lives
