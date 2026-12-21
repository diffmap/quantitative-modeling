import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import multivariate_normal

from term_structure.yield_forecasting.factor_dynamics import (
    INITIAL_STATE_VARIANCE,
    RandomWalk,
    StateSpaceParams,
    _pack,
    kalman_filter,
)
from term_structure.yield_forecasting.forecast_evaluation import backtest, diebold_mariano
from term_structure.yield_forecasting.nelson_siegel_curves import (
    DIEBOLD_LI_LAMBDA,
    fit_nelson_siegel,
    fit_svensson,
    nelson_siegel_loadings,
    svensson_loadings,
)

MATURITIES = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0]


def test_curvature_loading_peaks_at_30_months_for_the_diebold_li_lambda():
    grid = np.linspace(0.05, 10.0, 200_000)
    curvature = nelson_siegel_loadings(grid, DIEBOLD_LI_LAMBDA)[:, 2]

    assert grid[curvature.argmax()] == pytest.approx(2.4539, abs=1e-3)


def test_slope_loading_is_1_at_short_maturities_and_0_at_long_maturities():
    loadings = nelson_siegel_loadings([1e-8, 1000.0], DIEBOLD_LI_LAMBDA)

    assert loadings[:, 1].tolist() == pytest.approx([1.0, 0.0], abs=2e-3)


def test_nelson_siegel_fit_recovers_the_factors_of_an_exact_curve():
    betas = np.array([[5.0, -2.0, 1.5], [3.0, 1.0, -0.5]])
    yields = pd.DataFrame(betas @ nelson_siegel_loadings(MATURITIES, DIEBOLD_LI_LAMBDA).T,
                          columns=MATURITIES)

    assert fit_nelson_siegel(yields).to_numpy() == pytest.approx(betas, abs=1e-12)


def test_svensson_fit_recovers_the_parameters_of_an_exact_curve():
    yields = svensson_loadings(MATURITIES, 1.5, 8.0) @ np.array([5.0, -2.0, 1.5, -1.0])

    fit = fit_svensson(MATURITIES, yields)

    assert fit["rmse"] < 1e-8
    assert [fit["b1"], fit["b2"], fit["b3"], fit["b4"], fit["tau1"], fit["tau2"]] == pytest.approx(
        [5.0, -2.0, 1.5, -1.0, 1.5, 8.0], abs=1e-6)


def test_kalman_log_likelihood_equals_the_joint_gaussian_density():
    maturities = [0.5, 2.0, 10.0]
    params = StateSpaceParams(
        lam=0.6, mu=np.array([4.0, -1.0, 0.5]),
        transition=np.array([[0.95, 0.02, 0.0], [0.01, 0.9, 0.05], [0.0, 0.03, 0.85]]),
        state_cov=np.array([[0.09, 0.01, 0.0], [0.01, 0.16, 0.02], [0.0, 0.02, 0.25]]),
        noise_var=np.array([0.01, 0.0025, 0.04]),
    )
    yields = np.array([[3.1, 3.6, 4.2], [3.0, 3.5, 4.3], [3.4, 3.7, 4.1], [3.2, 3.9, 4.4]])

    loglik, _ = kalman_filter(_pack(params), torch.tensor(yields), torch.tensor(maturities))

    # Build the covariance of all states, stack the observations, and use one multivariate normal.
    T, A = len(yields), params.transition
    var = [INITIAL_STATE_VARIANCE * np.eye(3)]
    for _ in range(1, T):
        var.append(A @ var[-1] @ A.T + params.state_cov)
    state_cov = np.zeros((3 * T, 3 * T))
    for s in range(T):
        for t in range(s, T):
            block = np.linalg.matrix_power(A, t - s) @ var[s]
            state_cov[3 * t:3 * t + 3, 3 * s:3 * s + 3] = block
            state_cov[3 * s:3 * s + 3, 3 * t:3 * t + 3] = block.T
    loadings = np.kron(np.eye(T), nelson_siegel_loadings(maturities, params.lam))
    cov = loadings @ state_cov @ loadings.T + np.diag(np.tile(params.noise_var, T))
    mean = loadings @ np.tile(params.mu, T)
    expected = multivariate_normal(mean, cov).logpdf(yields.ravel())

    assert float(loglik) == pytest.approx(expected, abs=1e-9)


def test_diebold_mariano_one_step_statistic():
    statistic, p_value = diebold_mariano(np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0] * 4), 1)

    # d = [-3, 0, 5, 12]; mean 3.5; population variance 32.25; small-sample factor sqrt(3/4).
    assert statistic == pytest.approx(3.5 / np.sqrt(32.25 / 4) * np.sqrt(0.75), abs=1e-12)
    assert 0.0 < p_value < 1.0


def test_backtest_uses_only_data_up_to_each_origin():
    dates = pd.date_range("2020-01-31", periods=6, freq="ME")
    yields = pd.DataFrame({1.0: [1.0, 2.0, 4.0, 7.0, 11.0, 16.0]}, index=dates)
    seen = []

    class Spy(RandomWalk):
        name = "Spy"

        def __call__(self, history, horizons):
            seen.append(history.index[-1])
            return super().__call__(history, horizons)

    results = backtest(yields, [Spy()], dates[3], [1, 2])

    assert seen == [dates[3], dates[4]]
    assert results[["origin", "horizon", "error_bp"]].values.tolist() == [
        [dates[3], 1, -400.0], [dates[3], 2, -900.0], [dates[4], 1, -500.0]]
