import numpy as np
import pytest
from scipy.special import binom, gamma as gamma_function

from econometrics.financial_econometrics.fractional_differencing.fracdiff import ffd, ffd_weights, frac_diff, weights
from econometrics.financial_econometrics.fractional_differencing.long_memory import (
    arfima_autocovariance, exact_local_whittle, fractional_noise, gph, local_whittle, simulate_arfima)

RNG = np.random.default_rng(0)


def test_weights_are_the_binomial_series():
    k = np.arange(8)
    assert weights(0.4, 8) == pytest.approx((-1.0) ** k * binom(0.4, k), rel=1e-12)
    assert weights(1.0, 5) == pytest.approx([1, -1, 0, 0, 0])
    assert weights(0.0, 4) == pytest.approx([1, 0, 0, 0])


def test_integer_orders_give_the_identity_and_the_first_difference():
    x = RNG.standard_normal(50).cumsum()
    assert frac_diff(x, 0.0) == pytest.approx(x)
    assert frac_diff(x, 1.0)[1:] == pytest.approx(np.diff(x))
    assert ffd(x, 1.0)[1:] == pytest.approx(np.diff(x))


def test_expanding_window_operators_compose_exactly():
    x = RNG.standard_normal(300)
    assert frac_diff(frac_diff(x, 0.3), 0.45) == pytest.approx(frac_diff(x, 0.75), abs=1e-10)
    assert frac_diff(frac_diff(x, 0.4), -0.4) == pytest.approx(x, abs=1e-10)


def test_ffd_uses_one_fixed_window():
    x = RNG.standard_normal(400)
    w = ffd_weights(0.4, threshold=1e-3)
    y = ffd(x, 0.4, threshold=1e-3)

    assert np.abs(w[-1]) >= 1e-3 > np.abs(weights(0.4, len(w) + 1)[-1])
    assert np.isnan(y[: len(w) - 1]).all()
    assert y[-1] == pytest.approx(w @ x[::-1][: len(w)])


def test_arfima_autocovariance_matches_the_closed_form():
    d = 0.3
    gamma = arfima_autocovariance(d, 3)
    gamma0 = gamma_function(1 - 2 * d) / gamma_function(1 - d) ** 2
    assert gamma[0] == pytest.approx(gamma0, rel=1e-12)
    assert gamma[1] / gamma[0] == pytest.approx(d / (1 - d), rel=1e-12)
    assert gamma[2] / gamma[0] == pytest.approx(d * (1 + d) / ((1 - d) * (2 - d)), rel=1e-12)


def test_davies_harte_paths_have_the_target_autocovariance():
    d, n, reps = 0.3, 256, 4000
    paths = np.array([fractional_noise(n, d, RNG) for _ in range(reps)])
    sample = [np.mean(paths[:, 100] * paths[:, 100 + k]) for k in range(3)]
    # 4000 paths: the standard error of each sample moment is below 0.03.
    assert sample == pytest.approx(arfima_autocovariance(d, 2), abs=0.08)


@pytest.mark.parametrize("d", [0.0, 0.3, 0.45])
def test_stationary_estimators_recover_d(d):
    x = simulate_arfima(2**14, d, np.random.default_rng(1))
    for estimator in (gph, local_whittle, exact_local_whittle):
        estimate = estimator(x)
        assert abs(estimate.d - d) < 3 * estimate.se, estimator.__name__


@pytest.mark.parametrize("d", [0.9, 1.3])
def test_exact_local_whittle_recovers_nonstationary_d(d):
    x = simulate_arfima(2**13, d, np.random.default_rng(2))
    estimate = exact_local_whittle(x)
    assert abs(estimate.d - d) < 3 * estimate.se


def test_kpss_matches_statsmodels():
    from statsmodels.tsa.stattools import kpss as sm_kpss

    from econometrics.financial_econometrics.fractional_differencing.applications import kpss

    x = RNG.standard_normal(500).cumsum()
    assert kpss(x, lags=10) == pytest.approx(sm_kpss(x, regression="c", nlags=10)[0], rel=1e-10)


def test_arfima_forecast_with_d_one_is_the_arima_110_forecast():
    from econometrics.financial_econometrics.fractional_differencing.applications import arfima_forecasts

    x = RNG.standard_normal(300).cumsum()
    first = 200
    forecast = arfima_forecasts(x, first, refit=1000, d=1.0)
    z = x - x[0]
    y = np.r_[z[0], np.diff(z)][:first]
    phi = y[1:] @ y[:-1] / (y[:-1] @ y[:-1])
    t = np.arange(first - 1, len(x) - 1)
    assert forecast == pytest.approx(x[t] + phi * (x[t] - x[t - 1]), abs=1e-10)


def test_har_forecasts_use_only_past_data():
    from econometrics.financial_econometrics.fractional_differencing.applications import har_log_forecasts
    from econometrics.financial_econometrics.volatility_forecasting.realized import fit_har

    x = RNG.standard_normal(200)
    forecast = har_log_forecasts(x, first=100, refit=50)
    b = fit_har(x[:150])
    t = 160
    design = [1, x[t], x[t - 4 : t + 1].mean(), x[t - 21 : t + 1].mean()]
    assert forecast[t + 1 - 100] == pytest.approx(np.dot(design, b), rel=1e-12)


def test_clark_west_adjusts_for_the_estimated_slope():
    import pandas as pd

    from econometrics.financial_econometrics.fractional_differencing.applications import clark_west

    frame = pd.DataFrame({"actual": [1.0, -1.0, 2.0, 0.0], "mean": [0.0, 0.0, 0.0, 0.0],
                          "model": [0.5, -0.5, 1.0, 0.5]})
    f = np.array([1 - (0.25 - 0.25), 1 - (0.25 - 0.25), 4 - (1 - 1), 0 - (0.25 - 0.25)])
    assert clark_west(frame) == pytest.approx(f.mean() / (f.std(ddof=1) / 2))


def test_ffd_weight_sum_is_the_last_weight_of_order_d_minus_one():
    for d in (0.3, 0.6):
        w = ffd_weights(d, threshold=1e-4)
        assert w.sum() == pytest.approx(weights(d - 1, len(w))[-1], rel=1e-10)
    trend = np.arange(2000.0)
    w = ffd_weights(0.3, threshold=1e-4)
    slope = np.diff(ffd(trend, 0.3)[len(w):]).mean()
    assert slope == pytest.approx(w.sum(), rel=1e-10)
