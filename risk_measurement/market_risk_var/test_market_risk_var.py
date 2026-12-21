import numpy as np
import pandas as pd
import pytest
from risk_measurement.market_risk_var import backtests
from risk_measurement.market_risk_var.delta_gamma import OptionBook, cornish_fisher_quantile, quadratic_cumulants
from risk_measurement.market_risk_var.frtb import liquidity_adjusted_es
from risk_measurement.market_risk_var.var_models import ewma_volatility, rolling_var_es

RNG = np.random.default_rng(0)


def test_kupiec_and_christoffersen_on_known_counts():
    breaches = np.zeros(1000, dtype=bool)
    breaches[::100] = True  # 10 breaches in 1000 days, never 2 in a row

    lr, p = backtests.kupiec(breaches, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-12) and p == pytest.approx(1.0)
    assert backtests.kupiec(breaches, 0.001)[1] < 1e-4

    clustered = np.zeros(1000, dtype=bool)
    clustered[500:510] = True
    assert backtests.christoffersen(clustered)[1] < 1e-6
    assert backtests.christoffersen(breaches)[1] > 0.4


def test_christoffersen_when_every_day_is_a_breach():
    assert backtests.christoffersen(np.ones(250, dtype=bool)) == pytest.approx((0.0, 1.0))


def test_traffic_light_zones():
    assert [backtests.traffic_light(n) for n in (0, 4, 5, 9, 10)] == ["green", "green", "yellow", "yellow", "red"]


def test_es_exceedance_ratio_compares_realized_tail_loss_with_forecast_es():
    losses = np.array([0.0, 2.0, 4.0, 8.0])
    var = np.array([1.0, 1.0, 3.0, 7.0])
    es = np.array([2.0, 3.0, 6.0, 8.0])

    assert backtests.es_exceedance_ratio(losses, var, es) == pytest.approx(1.2)
    assert np.isnan(backtests.es_exceedance_ratio(np.zeros(3), np.ones(3), np.ones(3)))


def test_rolling_methods_have_correct_coverage_on_iid_normal_losses():
    losses = pd.Series(RNG.standard_normal(6000))
    forecasts = rolling_var_es(losses, levels=(0.99,), window=500, lam=0.99)
    realized = losses.iloc[500:].to_numpy()

    for method in ("Historical simulation", "Filtered HS", "Parametric normal"):
        rate = np.mean(realized > forecasts[("VaR", 0.99, method)].to_numpy())
        assert rate == pytest.approx(0.01, abs=0.004)


def test_ewma_volatility_follows_the_recursion():
    losses = np.array([1.0, -2.0, 0.5])
    sigma = ewma_volatility(losses, 0.9, seed_days=3)

    v0 = np.mean(losses**2)
    assert sigma[2] ** 2 == pytest.approx(0.9 * (0.9 * v0 + 0.1 * 1.0) + 0.1 * 4.0)


def test_quadratic_cumulants_match_simulation():
    c, d = 0.7, -0.4
    x = RNG.standard_normal(2_000_000)
    sample = c * x + d * x**2

    k1, k2, k3, k4 = quadratic_cumulants(c, d)
    centered = sample - sample.mean()
    assert [k1, k2] == pytest.approx([sample.mean(), sample.var()], rel=5e-3)
    assert k3 == pytest.approx(np.mean(centered**3), rel=2e-2)
    assert k4 == pytest.approx(np.mean(centered**4) - 3 * sample.var() ** 2, rel=5e-2)


def test_cornish_fisher_is_the_normal_quantile_without_skew_or_kurtosis():
    assert cornish_fisher_quantile(-2.326, 0.0, 0.0) == -2.326


def test_option_book_greeks_match_finite_differences():
    book = OptionBook(((-1, 100.0, 0.25, True), (2, 95.0, 0.5, False)), 0.03, 0.01, 0.2)
    h = 1e-3

    assert book.delta(100.0) == pytest.approx((book.value(100 + h) - book.value(100 - h)) / (2 * h), rel=1e-5)
    assert book.gamma(100.0) == pytest.approx(
        (book.value(100 + h) - 2 * book.value(100.0) + book.value(100 - h)) / h**2, rel=1e-3)


def test_liquidity_adjustment_is_neutral_when_every_factor_has_a_10_day_horizon():
    returns = pd.DataFrame(RNG.standard_normal((1000, 2)), columns=["A", "B"])
    weights = {"A": 0.5, "B": 0.5}

    flat = liquidity_adjusted_es(returns, weights, horizons={"A": 10, "B": 10})
    longer = liquidity_adjusted_es(returns, weights, horizons={"A": 10, "B": 60})

    assert flat["Liquidity-adjusted ES"] == pytest.approx(flat["ES_T(P, LH >= 10)"])
    assert longer["Liquidity-adjusted ES"] > flat["Liquidity-adjusted ES"]
