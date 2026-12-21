import math

import pytest
import torch
from scipy.stats import norm

from numerical_methods.lattice_methods.binomial_trees import Market
from numerical_methods.monte_carlo.asian_variance_reduction import (
    AsianCall,
    discounted_payoffs,
    geometric_asian_price,
    replicate_rmse,
)
from numerical_methods.monte_carlo.mc_greeks import GreekMethod, call_payoff, digital_payoff, greeks
from numerical_methods.monte_carlo.multilevel_monte_carlo import CallProblem, Scheme, level_samples, mlmc
from numerical_methods.monte_carlo.path_sampling import Sampler, brownian_paths, standard_normals
from qmcore import black_scholes as bs
from qmcore import heston

MARKET = Market(100.0, 0.05, 0.0, 0.2)
ASIAN = AsianCall(strike=100.0, maturity=1.0, fixings=16)
HESTON = heston.HestonParams(v0=0.04, kappa=1.5, theta=0.04, sigma=0.3, rho=-0.9)


@pytest.mark.parametrize("sampler", list(Sampler))
def test_every_sampler_gives_brownian_covariance(sampler):
    w = brownian_paths(sampler, 2**16, 8, 2.0, seed=3)
    times = torch.arange(1, 9, dtype=torch.float64) * 0.25

    expected = torch.minimum(times[:, None], times[None, :])

    torch.testing.assert_close(torch.cov(w.T), expected, atol=0.03, rtol=0.0)


def test_antithetic_normals_come_in_mirrored_pairs():
    z = standard_normals(Sampler.ANTITHETIC, 10, 4, seed=1)

    torch.testing.assert_close(z[:5], -z[5:])


def test_monte_carlo_matches_the_geometric_asian_formula():
    _, geometric = discounted_payoffs(ASIAN, MARKET, Sampler.PSEUDO, 2**20, seed=2)
    standard_error = float(geometric.std()) / 2**10

    assert float(geometric.mean()) == pytest.approx(geometric_asian_price(ASIAN, MARKET), abs=4 * standard_error)


def test_geometric_asian_with_one_fixing_is_black_scholes():
    one_fixing = AsianCall(strike=95.0, maturity=0.5, fixings=1)

    assert geometric_asian_price(one_fixing, MARKET) == pytest.approx(
        float(bs.price(100, 95, 0.5, 0.05, 0.0, 0.2, True)), abs=1e-12)


def test_control_variate_and_sobol_bridge_cut_the_error():
    reference = 6.0579  # Sobol + bridge + control variate, 8 x 2^20 paths
    plain = replicate_rmse(ASIAN, MARKET, Sampler.PSEUDO, 2**12, False, reference, replicates=16)
    with_cv = replicate_rmse(ASIAN, MARKET, Sampler.PSEUDO, 2**12, True, reference, replicates=16)
    bridge = replicate_rmse(ASIAN, MARKET, Sampler.SOBOL_BRIDGE, 2**12, False, reference, replicates=16)

    assert with_cv < plain / 10
    assert bridge < plain / 5


@pytest.mark.parametrize("method", list(GreekMethod))
def test_call_delta_and_vega_match_black_scholes(method):
    result = greeks(method, call_payoff(105.0), 100.0, 0.05, 0.02, 0.2, 1.0, 2**18, seed=1)

    assert result.delta.value == pytest.approx(float(bs.delta(100, 105, 1.0, 0.05, 0.02, 0.2, True)),
                                               abs=4 * result.delta.standard_error)
    assert result.vega.value == pytest.approx(float(bs.vega(100, 105, 1.0, 0.05, 0.02, 0.2)),
                                              abs=4 * result.vega.standard_error)


def test_pathwise_aad_returns_zero_where_the_payoff_has_a_step():
    call = greeks(GreekMethod.PATHWISE_AAD, call_payoff(105.0), 100.0, 0.05, 0.02, 0.2, 1.0, 2**12, seed=1)
    digital = greeks(GreekMethod.PATHWISE_AAD, digital_payoff(105.0), 100.0, 0.05, 0.02, 0.2, 1.0, 2**12, seed=1)

    assert call.gamma.value == 0.0
    assert digital.delta.value == 0.0


def test_likelihood_ratio_gives_the_digital_delta_and_the_call_gamma():
    lr_digital = greeks(GreekMethod.LIKELIHOOD_RATIO, digital_payoff(105.0), 100.0, 0.05, 0.02, 0.2, 1.0, 2**18, seed=1)
    lr_call = greeks(GreekMethod.LIKELIHOOD_RATIO, call_payoff(105.0), 100.0, 0.05, 0.02, 0.2, 1.0, 2**18, seed=1)
    d2 = (math.log(100 / 105) + 0.05 - 0.02 - 0.02) / 0.2

    assert lr_digital.delta.value == pytest.approx(math.exp(-0.05) * norm.pdf(d2) / 20,
                                                   abs=4 * lr_digital.delta.standard_error)
    assert lr_call.gamma.value == pytest.approx(float(bs.gamma(100, 105, 1.0, 0.05, 0.02, 0.2)),
                                                abs=4 * lr_call.gamma.standard_error)


def test_antithetic_level_samples_average_each_pair():
    problem = CallProblem(100.0, 100.0, 1.0, 0.025, 0.0, HESTON, Scheme.GBM_MILSTEIN)

    diff, fine = level_samples(problem, 2, 1000, torch.Generator().manual_seed(0), antithetic=True)

    assert diff.shape == fine.shape == (500,)


def test_mlmc_gbm_price_is_within_the_tolerance_of_black_scholes():
    problem = CallProblem(100.0, 100.0, 1.0, 0.025, 0.0, HESTON, Scheme.GBM_MILSTEIN)

    result = mlmc(problem, 0.02, seed=5)

    assert result.price == pytest.approx(float(bs.price(100, 100, 1.0, 0.025, 0.0, 0.2, True)), abs=0.06)
    assert result.cost < result.standard_mc_cost / 3


def test_level_variance_falls_faster_with_milstein_than_with_heston_euler():
    def decay(scheme):
        problem = CallProblem(100.0, 100.0, 1.0, 0.025, 0.0, HESTON, scheme)
        variances = [level_samples(problem, level, 2**15, torch.Generator().manual_seed(level))[0].var()
                     for level in (2, 3)]
        return float(variances[0] / variances[1])

    assert decay(Scheme.GBM_MILSTEIN) > 3.0
    assert 1.6 < decay(Scheme.HESTON_EULER) < 3.0
