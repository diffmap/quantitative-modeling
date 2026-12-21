import itertools

import numpy as np
import pyvinecopulib as pv
import pytest
from scipy.stats import kendalltau

from econometrics.financial_econometrics.multivariate_dependence import copulas, dynamic
from econometrics.financial_econometrics.multivariate_dependence.pair_copulas import Family, PairCopula, fit, select
from econometrics.financial_econometrics.multivariate_dependence.portfolio_var import empirical_tail_dependence

RNG = np.random.default_rng(0)
CASES = [
    (Family.GAUSSIAN, [0.6], pv.BicopFamily.gaussian, 0),
    (Family.STUDENT_T, [0.6, 5.0], pv.BicopFamily.student, 0),
    (Family.CLAYTON, [2.0], pv.BicopFamily.clayton, 0),
    (Family.GUMBEL, [1.8], pv.BicopFamily.gumbel, 0),
    (Family.SURVIVAL_CLAYTON, [2.0], pv.BicopFamily.clayton, 180),
    (Family.SURVIVAL_GUMBEL, [1.8], pv.BicopFamily.gumbel, 180),
]


@pytest.mark.parametrize("family, theta, reference, rotation", CASES)
def test_pair_copulas_match_pyvinecopulib(family, theta, reference, rotation):
    u = RNG.uniform(size=(300, 2))
    ours = PairCopula(family, np.array(theta))
    theirs = pv.Bicop(family=reference, rotation=rotation, parameters=np.array(theta).reshape(-1, 1))

    assert np.exp(ours.log_density(u[:, 0], u[:, 1])) == pytest.approx(theirs.pdf(u), rel=1e-9)
    assert ours.h(u[:, 0], u[:, 1]) == pytest.approx(theirs.hfunc2(u), abs=1e-9)
    assert ours.h_inverse(ours.h(u[:, 0], u[:, 1]), u[:, 1]) == pytest.approx(u[:, 0], abs=1e-8)


def test_tail_dependence_formulas():
    assert PairCopula(Family.CLAYTON, np.array([1.0])).tail_dependence == pytest.approx((0.5, 0.0))
    assert PairCopula(Family.SURVIVAL_GUMBEL, np.array([2.0])).tail_dependence == pytest.approx((2 - np.sqrt(2), 0))
    assert PairCopula(Family.GAUSSIAN, np.array([0.9])).tail_dependence == (0.0, 0.0)


def test_fit_and_selection_recover_a_clayton_copula():
    sample = PairCopula(Family.CLAYTON, np.array([2.0])).simulate(3000, RNG)

    assert fit(sample[:, 0], sample[:, 1], Family.CLAYTON).theta[0] == pytest.approx(2.0, abs=0.15)
    assert select(sample[:, 0], sample[:, 1]).family is Family.CLAYTON


def test_archimedean_densities_in_2_and_3_dimensions():
    u = RNG.uniform(size=(200, 2))
    for ours, pair in [(copulas.Clayton(1.7, 2), Family.CLAYTON), (copulas.Gumbel(1.7, 2), Family.GUMBEL)]:
        assert ours.log_density(u) == pytest.approx(PairCopula(pair, np.array([1.7])).log_density(u[:, 0], u[:, 1]))

    # In 3 dimensions the density is the mixed third derivative of the copula function.
    point, step = np.array([0.3, 0.6, 0.45]), 1e-3
    cdfs = {"Clayton": lambda x: (np.sum(x**-1.8) - 2) ** (-1 / 1.8),
            "Gumbel": lambda x: np.exp(-np.sum((-np.log(x)) ** 1.8) ** (1 / 1.8))}
    for ours in [copulas.Clayton(1.8, 3), copulas.Gumbel(1.8, 3)]:
        numeric = sum(np.prod(s) * cdfs[ours.name](point + step * np.array(s))
                      for s in itertools.product([1, -1], repeat=3)) / (8 * step**3)
        assert np.exp(ours.log_density(point[None]))[0] == pytest.approx(numeric, rel=1e-4)


def test_archimedean_samplers_give_the_right_kendall_tau():
    clayton = copulas.Clayton(2.0, 3).simulate(4000, RNG)
    gumbel = copulas.Gumbel(2.0, 3).simulate(4000, RNG)

    assert kendalltau(clayton[:, 0], clayton[:, 2])[0] == pytest.approx(2.0 / (2.0 + 2), abs=0.03)
    assert kendalltau(gumbel[:, 1], gumbel[:, 2])[0] == pytest.approx(1 - 1 / 2.0, abs=0.03)


def test_gaussian_c_vine_equals_the_gaussian_copula():
    corr = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]])
    partial = (corr[1, 2] - corr[0, 1] * corr[0, 2]) / np.sqrt((1 - corr[0, 1] ** 2) * (1 - corr[0, 2] ** 2))
    gauss = lambda rho: PairCopula(Family.GAUSSIAN, np.array([rho]))  # noqa: E731
    vine = copulas.CVine([0, 1, 2], [{1: gauss(0.6), 2: gauss(0.3)}, {2: gauss(partial)}])
    u = RNG.uniform(size=(200, 3))

    assert vine.log_density(u) == pytest.approx(copulas.Gaussian(corr).log_density(u), abs=1e-9)
    sample = vine.simulate(5000, RNG)
    assert kendalltau(sample[:, 1], sample[:, 2])[0] == pytest.approx(2 / np.pi * np.arcsin(0.5), abs=0.03)


def test_dcc_and_bekk_recover_their_parameters():
    target = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.4], [0.3, 0.4, 1.0]])
    x = RNG.standard_normal((40, 3))
    loop = target.copy()
    for row in x:
        loop = 0.05 * target + 0.05 * np.outer(row, row) + 0.9 * loop
    assert dynamic.recursion(x, target, 0.05, 0.9)[-1] == pytest.approx(loop, abs=1e-12)

    for kind, estimator in [("DCC", dynamic.fit_dcc), ("BEKK", dynamic.fit_bekk)]:
        model = estimator(dynamic.simulate(kind, 0.05, 0.92, target, 4000, RNG))
        assert (model.a, model.b) == pytest.approx((0.05, 0.92), abs=0.03)


def test_empirical_tail_dependence_of_independent_uniforms_is_q():
    u = RNG.uniform(size=(200_000, 2))
    lower, upper = empirical_tail_dependence(u[:, 0], u[:, 1], np.array([0.1, 0.2]))

    assert lower == pytest.approx([0.1, 0.2], abs=0.01)
    assert upper == pytest.approx([0.1, 0.2], abs=0.01)
