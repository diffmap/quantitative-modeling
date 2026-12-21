import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.adfvalues import mackinnoncrit
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

from econometrics.financial_econometrics.cointegration import cointegration as C
from econometrics.financial_econometrics.cointegration.pairs import _positions, trade
from econometrics.financial_econometrics.cointegration.spread import fit_kalman, fit_ou, kalman_filter

RNG = np.random.default_rng(0)
N = 600
TREND = np.cumsum(RNG.standard_normal(N))
X = np.column_stack([TREND + RNG.standard_normal(N), 0.5 * TREND + RNG.standard_normal(N),
                     np.cumsum(RNG.standard_normal(N))])


def test_unit_root_and_engle_granger_match_statsmodels():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = coint(X[:, 0], X[:, 1], maxlag=1, autolag=None)
    assert C.adf(X[:, 0], 2) == pytest.approx(adfuller(X[:, 0], maxlag=2, autolag=None, result_object=False)[0], rel=1e-10)
    result = C.engle_granger(X[:, 0], X[:, 1], lags=1)
    assert result.statistic == pytest.approx(reference[0], rel=1e-10)
    assert result.critical_5pct == pytest.approx(mackinnoncrit(2, "c", N - 1)[1], rel=1e-10)
    assert result.cointegrated
    assert not C.engle_granger(X[:, 0], X[:, 2]).cointegrated


def test_johansen_and_vecm_match_statsmodels():
    ours, theirs = C.johansen(X, lags=1), coint_johansen(X, 0, 1)
    assert ours.trace == pytest.approx(theirs.lr1, rel=1e-10)
    assert ours.max_eigenvalue == pytest.approx(theirs.lr2, rel=1e-10)
    assert ours.rank == 1

    vecm = C.fit_vecm(X, rank=1, lags=1)
    reference = VECM(X, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
    assert vecm.beta == pytest.approx(reference.beta, rel=1e-8)
    assert vecm.alpha == pytest.approx(reference.alpha, rel=1e-8)
    assert vecm.gamma == pytest.approx(reference.gamma, rel=1e-8)


def test_ou_fit_recovers_the_half_life():
    kappa, mu, sd = 0.2, 1.0, 0.5
    phi = np.exp(-kappa)
    s = np.empty(20_000)
    s[0] = mu
    shocks = RNG.standard_normal(len(s)) * sd * np.sqrt(1 - phi**2)
    for t in range(1, len(s)):
        s[t] = mu + phi * (s[t - 1] - mu) + shocks[t]

    ou = fit_ou(s)
    assert ou.half_life == pytest.approx(np.log(2) / kappa, rel=0.05)
    assert (ou.mu, ou.sigma_eq) == pytest.approx((mu, sd), rel=0.05)


def test_kalman_filter_without_state_noise_is_least_squares():
    x = RNG.standard_normal(300).cumsum()
    y = 0.5 + 1.5 * x + RNG.standard_normal(300)

    last = kalman_filter(y, x, q=0.0, r=1.0, prior=1e8).state[-1]
    assert last == pytest.approx(np.polyfit(x, y, 1)[::-1], abs=1e-6)

    drifting = 0.5 + np.cumsum(RNG.standard_normal(300) * 0.05) * x + RNG.standard_normal(300) * 0.1
    assert fit_kalman(drifting, x)[0] > 10 * fit_kalman(y, x)[0]


def test_positions_follow_the_entry_and_exit_rules():
    z = np.array([0.0, 2.5, 1.0, 0.3, -2.1, -0.4, 0.2, 2.2, 2.4])
    assert _positions(z, entry=2.0, exit=0.5).tolist() == [0, -1, -1, 0, 1, 0, 0, -1, 0]
    # With exit 0 the position closes when z crosses 0. A new position needs a new signal on a later week.
    assert _positions(z, entry=2.0, exit=0.0).tolist() == [0, -1, -1, -1, 0, 0, 0, -1, 0]


def test_trade_returns_and_costs():
    prices = pd.DataFrame(np.log([[100.0, 50.0], [110.0, 50.0], [110.0, 55.0]]), columns=["Y", "X"],
                          index=pd.date_range("2024-01-05", periods=3, freq="W-FRI"))
    out = trade(prices, "Y", "X", 0, np.array([-3.0, 0.0]), np.array([1.0, 1.0]), 2.0, 0.0, cost=0.001)
    # Week 1: long Y 0.5 and short X 0.5, Y +10%: 0.05 minus 0.001 * 1.0. Week 2: position closed (end of window).
    assert out["net"].tolist() == pytest.approx([0.05 - 0.001, -0.001])


