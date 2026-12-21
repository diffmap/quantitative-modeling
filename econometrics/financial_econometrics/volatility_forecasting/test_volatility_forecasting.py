import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from scipy.integrate import quad

from econometrics.financial_econometrics.volatility_forecasting import garch
from econometrics.financial_econometrics.volatility_forecasting.evaluation import mincer_zarnowitz, paired_loss_tests, qlike
from econometrics.financial_econometrics.volatility_forecasting.realized import (RealizedGarch, fit_har, fit_realized_garch, har_design,
                                                           simulate_realized_garch)


def simulated_gjr_returns(days=3000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_t(6, days) / np.sqrt(6 / 4)
    h, eps = 1.0, np.empty(days)
    for t in range(days):
        eps[t] = np.sqrt(h) * z[t]
        h = 0.02 + (0.03 + 0.12 * (eps[t] < 0)) * eps[t] ** 2 + 0.88 * h
    return 0.05 + eps


@pytest.mark.parametrize("innovation", list(garch.Innovation))
def test_innovation_densities_have_mean_zero_and_variance_one(innovation):
    shape = {garch.Innovation.NORMAL: np.array([]), garch.Innovation.STUDENT_T: np.array([5.0]),
             garch.Innovation.SKEW_T: np.array([5.0, -0.3])}[innovation]
    density = lambda z, power: z**power * np.exp(garch.log_density(np.array(z), innovation, shape))  # noqa: E731

    moments = [quad(density, -60, 60, args=(power,), points=[0.0], limit=200)[0] for power in (0, 1, 2)]

    assert moments == pytest.approx([1.0, 0.0, 1.0], abs=2e-3)


@pytest.mark.parametrize(("model", "arch_kwargs"), [
    (garch.Model.GARCH, dict(vol="GARCH", p=1, q=1)),
    (garch.Model.GJR, dict(vol="GARCH", p=1, o=1, q=1)),
    (garch.Model.EGARCH, dict(vol="EGARCH", p=1, o=1, q=1)),
])
def test_fits_match_the_arch_package(model, arch_kwargs):
    returns = simulated_gjr_returns()

    ours = garch.fit(returns, model, garch.Innovation.STUDENT_T)
    reference = arch_model(returns, mean="Constant", dist="t", **arch_kwargs).fit(disp="off").params.to_numpy()
    reference_core = reference[1:4] if model is garch.Model.GARCH else reference[1:5]
    ours_core = np.delete(ours.params, 2) if model is garch.Model.GARCH else ours.params

    assert ours.mu == pytest.approx(reference[0], abs=0.01)
    assert ours_core == pytest.approx(reference_core, abs=0.02)
    assert ours.shape[0] == pytest.approx(reference[-1], rel=0.05)


@pytest.mark.parametrize(("model", "arch_kwargs"), [
    (garch.Model.GARCH, dict(vol="GARCH", p=1, q=1)),
    (garch.Model.GJR, dict(vol="GARCH", p=1, o=1, q=1)),
    (garch.Model.EGARCH, dict(vol="EGARCH", p=1, o=1, q=1)),
])
def test_robust_standard_errors_match_the_arch_package(model, arch_kwargs):
    returns = simulated_gjr_returns()

    ours = garch.robust_standard_errors(garch.fit(returns, model, garch.Innovation.STUDENT_T), returns)
    reference = arch_model(returns, mean="Constant", dist="t", **arch_kwargs).fit(disp="off").std_err.to_numpy()

    assert np.isnan(ours[3]) == (model is garch.Model.GARCH)
    assert ours[~np.isnan(ours)] == pytest.approx(reference, rel=0.06)


def test_gjr_recovers_the_leverage_effect():
    fitted = garch.fit(simulated_gjr_returns(), garch.Model.GJR, garch.Innovation.STUDENT_T)

    assert fitted.params[2] == pytest.approx(0.12, abs=0.04)
    assert fitted.params[3] == pytest.approx(0.88, abs=0.03)
    assert fitted.shape[0] == pytest.approx(6.0, abs=1.5)


def test_har_ols_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    rv = np.full(5000, 1.0)
    truth = np.array([0.1, 0.4, 0.3, 0.2])
    for t in range(22, rv.size):
        row = har_design(rv[: t])[-1]
        rv[t] = max(row @ truth + 0.1 * rng.standard_normal(), 0.05)

    assert fit_har(rv) == pytest.approx(truth, abs=0.05)


def test_realized_garch_recovers_its_parameters():
    truth = RealizedGarch(0.05, 0.06, 0.55, 0.40, -0.2, 1.0, -0.1, 0.1, 0.4)
    returns, rv = simulate_realized_garch(truth, 4000, seed=2)

    fitted = fit_realized_garch(returns, rv)

    assert fitted.persistence == pytest.approx(truth.persistence, abs=0.02)
    assert [fitted.gamma, fitted.tau1, fitted.tau2, fitted.sigma_u] == pytest.approx(
        [truth.gamma, truth.tau1, truth.tau2, truth.sigma_u], abs=0.05)


def test_qlike_is_zero_only_for_a_perfect_forecast():
    assert qlike(np.array([2.0]), np.array([2.0]))[0] == 0.0
    assert qlike(np.array([2.0]), np.array([1.0]))[0] > qlike(np.array([2.0]), np.array([4.0]))[0] > 0


def test_mincer_zarnowitz_accepts_an_unbiased_forecast_and_rejects_a_scaled_one():
    rng = np.random.default_rng(3)
    forecast = rng.uniform(0.5, 2.0, 2000)
    proxy = forecast * rng.chisquare(1, 2000)

    assert mincer_zarnowitz(proxy, forecast)["p (a=0, b=1)"] > 0.05
    assert mincer_zarnowitz(proxy, 0.5 * forecast)["p (a=0, b=1)"] < 0.01


def test_paired_loss_tests_find_a_clear_loss_increase_against_the_benchmark():
    rng = np.random.default_rng(4)
    benchmark = 1.0 + rng.standard_normal(1500)
    noise = 0.3 * rng.standard_normal((1500, 3))
    losses = pd.DataFrame(benchmark[:, None] + noise, columns=["a", "b", "c"])
    losses["benchmark"] = benchmark
    losses["bad"] = benchmark + 0.5

    p_values = paired_loss_tests(losses, "benchmark")

    assert p_values["bad"] < 0.01
    assert (p_values[["a", "b", "c"]] > 0.10).all()
