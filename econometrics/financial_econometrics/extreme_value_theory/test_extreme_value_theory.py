import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import genextreme, genpareto, t as student_t

from econometrics.financial_econometrics.extreme_value_theory.conditional import standardized_t_quantiles
from econometrics.financial_econometrics.extreme_value_theory.evt import GPD, fit_gev, fit_gpd, hill, mean_excess

RNG = np.random.default_rng(0)


def test_gpd_fit_matches_scipy():
    losses = genpareto.rvs(0.25, scale=0.8, size=3000, random_state=RNG) + 1.0

    ours = fit_gpd(losses, 1.5)
    xi, _, beta = genpareto.fit(losses[losses > 1.5] - 1.5, floc=0)

    assert [ours.xi, ours.beta] == pytest.approx([xi, beta], abs=1e-3)


def test_gev_fit_matches_scipy():
    maxima = genextreme.rvs(-0.2, loc=1.5, scale=0.8, size=2000, random_state=RNG)

    ours = fit_gev(maxima)
    c, loc, scale = genextreme.fit(maxima)

    assert [ours.xi, ours.mu, ours.sigma] == pytest.approx([-c, loc, scale], abs=1e-3)
    assert ours.quantile(0.99) == pytest.approx(genextreme.ppf(0.99, c, loc, scale), abs=1e-2)


def test_gpd_var_and_es_are_exact_for_a_gpd_sample():
    tail = GPD(xi=0.3, beta=1.0, threshold=2.0, exceedances=100, sample_size=1000)
    # Above the threshold the loss is u + GPD, and P(L > u) = 0.1. So VaR_q is u + the GPD quantile at 1 - (1 - q) / 0.1.
    exact_var = 2.0 + genpareto.ppf(1 - 0.01 / 0.1, 0.3, scale=1.0)
    exact_es = 2.0 + quad(lambda p: genpareto.ppf(p, 0.3, scale=1.0), 0.9, 1)[0] / 0.1

    assert tail.var(0.99) == pytest.approx(exact_var, rel=1e-10)
    assert tail.es(0.99) == pytest.approx(exact_es, rel=1e-6)


def test_hill_and_mean_excess_recover_a_pareto_tail():
    losses = RNG.pareto(3.0, 200_000) + 1.0  # tail index 3, so xi = 1/3

    assert hill(losses, np.array([2000]))[0] == pytest.approx(1 / 3, abs=0.02)
    excess = mean_excess(losses, np.array([2.0, 4.0]))
    assert (excess[1] - excess[0]) / 2.0 == pytest.approx((1 / 3) / (1 - 1 / 3), abs=0.05)


def test_standardized_t_var_and_es():
    nu, q = 5.0, 0.99
    scale = np.sqrt((nu - 2) / nu)

    var, es = standardized_t_quantiles(q, nu)

    assert var == pytest.approx(scale * student_t.ppf(q, nu))
    assert es == pytest.approx(scale * quad(lambda p: student_t.ppf(p, nu), q, 1)[0] / (1 - q), rel=1e-6)
