import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import OAS, LedoitWolf

from optimization.portfolio_construction import allocation, covariance
from optimization.portfolio_construction.backtest import memmel_test, run

RNG = np.random.default_rng(0)
SIGMA = np.array([[0.04, 0.006, 0.002], [0.006, 0.02, 0.001], [0.002, 0.001, 0.01]])


def test_linear_shrinkage_matches_scikit_learn():
    x = RNG.standard_normal((60, 10)) @ np.diag(np.linspace(0.5, 2, 10))

    assert covariance.ledoit_wolf(x)[0] == pytest.approx(LedoitWolf().fit(x).covariance_, abs=1e-12)
    assert covariance.oas(x)[0] == pytest.approx(OAS().fit(x).covariance_, abs=1e-12)


def test_shrinkage_beats_the_sample_covariance_when_assets_are_many():
    n, t = 20, 50
    rotation = np.linalg.qr(RNG.standard_normal((n, n)))[0]
    true = rotation @ np.diag(np.linspace(0.2, 5, n)) @ rotation.T
    errors = {name: 0.0 for name in covariance.ESTIMATORS}
    for _ in range(50):
        x = RNG.multivariate_normal(np.zeros(n), true, t)
        for name, estimate in covariance.ESTIMATORS.items():
            errors[name] += np.linalg.norm(estimate(x) - true)

    assert errors["Nonlinear"] < errors["Ledoit-Wolf"] < errors["Sample"]


def test_long_only_min_variance_equals_the_closed_form_when_no_bound_binds():
    assert allocation.min_variance(SIGMA) == pytest.approx(allocation.min_variance_unconstrained(SIGMA), abs=1e-6)


def test_mean_variance_equals_the_closed_form_when_no_bound_binds():
    mu, gamma = np.array([0.010, 0.008, 0.005]), 5.0
    inverse = np.linalg.inv(SIGMA)
    ones = np.ones(3)
    multiplier = (ones @ inverse @ mu - gamma) / (ones @ inverse @ ones)
    expected = inverse @ (mu - multiplier * ones) / gamma

    assert allocation.mean_variance(mu, SIGMA, gamma) == pytest.approx(expected, abs=1e-6)


def test_caps_and_turnover_bounds_hold():
    mu = np.array([0.03, 0.0, 0.0])
    capped = allocation.Constraints(asset_cap=0.5, group_caps={"a": 0.6}, groups=("a", "a", "b"))
    weights = allocation.mean_variance(mu, SIGMA, 1.0, capped)
    assert weights[0] == pytest.approx(0.5, abs=1e-6) and weights[:2].sum() <= 0.6 + 1e-6

    previous = np.array([0.0, 0.0, 1.0])
    limited = allocation.Constraints(turnover=0.2)
    assert np.abs(allocation.mean_variance(mu, SIGMA, 1.0, limited, previous) - previous).sum() <= 0.2 + 1e-6


def test_equal_risk_contribution_equalizes_the_contributions():
    weights = allocation.equal_risk_contribution(SIGMA)

    assert allocation.risk_contributions(weights, SIGMA) == pytest.approx(np.full(3, 1 / 3), abs=1e-6)


def test_hrp_is_inverse_variance_for_uncorrelated_assets():
    sigma = np.diag([0.04, 0.01, 0.02, 0.09])

    expected = (1 / np.diag(sigma)) / np.sum(1 / np.diag(sigma))
    assert allocation.hierarchical_risk_parity(sigma) == pytest.approx(expected, abs=1e-12)


def test_black_litterman_moves_from_the_prior_toward_the_view():
    prior = np.array([0.005, 0.004, 0.003])
    p, q = np.array([[1.0, 0.0, 0.0]]), np.array([0.02])

    weak = allocation.black_litterman(SIGMA, prior, p, q, 0.05, omega=np.array([[1e6]]))
    strong = allocation.black_litterman(SIGMA, prior, p, q, 0.05, omega=np.array([[1e-12]]))
    assert weak == pytest.approx(prior, abs=1e-8)
    assert strong[0] == pytest.approx(0.02, abs=1e-8)
    assert strong[1] > prior[1]  # positive correlation carries the view to asset 2


def test_min_cvar_does_not_lose_to_equal_weights_in_sample():
    scenarios = RNG.multivariate_normal(np.zeros(3), SIGMA, 500) + RNG.standard_t(3, (500, 1)) * 0.01

    weights = allocation.min_cvar(scenarios, 0.95)
    assert allocation.historical_cvar(scenarios @ weights, 0.95) <= allocation.historical_cvar(
        scenarios @ np.full(3, 1 / 3), 0.95) + 1e-9


def test_memmel_test_and_turnover_bookkeeping():
    a = RNG.standard_normal(200)
    assert memmel_test(a, a.copy()) == pytest.approx(1.0)
    assert memmel_test(a + 0.5, RNG.standard_normal(200)) < 0.01

    returns = pd.DataFrame([[0.1, 0.0], [0.0, 0.0], [0.0, 0.0]], columns=["A", "B"],
                           index=pd.period_range("2020-01", periods=3, freq="M"))
    result = run({"half": lambda h, d, p: np.array([0.5, 0.5])}, returns, pd.DataFrame(), window=1)["half"]
    # after month 2 (no returns) nothing drifts; the first rebalance counts the full purchase
    assert result["turnover"].tolist() == pytest.approx([1.0, 0.0])


def test_correlation_shrinkage_keeps_the_sample_variances():
    x = RNG.standard_normal((60, 5)) * np.array([0.01, 0.02, 0.05, 0.2, 0.3])

    shrunk = covariance.on_correlation(lambda z: covariance.ledoit_wolf(z)[0])(x)

    assert np.diag(shrunk) == pytest.approx(x.var(axis=0), rel=1e-12)
    assert np.linalg.eigvalsh(shrunk).min() > np.linalg.eigvalsh(covariance.sample(x)).min()
