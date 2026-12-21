import numpy as np
import pandas as pd
import pytest

from term_structure.curve_pca_hedging.hedge_ratios import (
    hedge_backtest,
    key_rate_linear,
    pca_neutral,
    regression,
)
from term_structure.curve_pca_hedging.yield_pca import fit_pca, subspace_angle

TENORS = ["3 Mo", "1 Yr", "2 Yr", "5 Yr", "7 Yr", "10 Yr"]
LEVEL = np.ones(6) / np.sqrt(6)
SLOPE = np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]) / np.sqrt(70)
CURVE = np.array([-5.0, 3.0, 4.0, 3.0, 0.0, -5.0])
CURVE = CURVE - CURVE @ LEVEL * LEVEL - CURVE @ SLOPE * SLOPE
CURVE = CURVE / np.linalg.norm(CURVE)


def synthetic_changes(rows: int = 4000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    factors = rng.standard_normal((rows, 3)) * np.array([6.0, 2.0, 1.0])
    return pd.DataFrame(factors @ np.vstack([LEVEL, SLOPE, CURVE]), columns=TENORS)


def test_pca_recovers_the_level_slope_and_curvature_directions_with_fixed_signs():
    pca = fit_pca(synthetic_changes())

    assert pca.loadings["PC1"].to_numpy() == pytest.approx(LEVEL, abs=0.02)
    assert pca.loadings["PC2"].to_numpy() == pytest.approx(SLOPE, abs=0.02)
    assert pca.loadings["PC3"].to_numpy() == pytest.approx(CURVE, abs=0.02)
    assert pca.variance_share.to_numpy() == pytest.approx(np.array([36, 4, 1]) / 41, abs=0.02)


def test_subspace_angle_is_0_for_the_same_space_small_for_a_new_sample_and_90_when_orthogonal():
    pca = fit_pca(synthetic_changes())

    assert subspace_angle(pca, pca) == pytest.approx(0.0, abs=1e-4)
    other_sample = fit_pca(synthetic_changes(seed=8))
    rotated = type(pca)(pca.loadings.copy(), pca.variance_share)
    rotated.loadings.iloc[:, :] = np.linalg.qr(np.vstack([pca.loadings.T, np.eye(6)]).T)[0][:, 3:6]
    assert subspace_angle(pca, rotated) == pytest.approx(90.0, abs=1e-6)
    assert subspace_angle(pca, other_sample) < 5.0


def test_pca_hedge_has_no_exposure_to_pc1_and_pc2():
    changes = synthetic_changes()
    w2, w10 = pca_neutral(changes)

    position = pd.Series({"5 Yr": 1.0, "2 Yr": -w2, "10 Yr": -w10})
    exposures = fit_pca(changes).exposures(position)
    assert exposures[["PC1", "PC2"]].to_numpy() == pytest.approx([0.0, 0.0], abs=1e-12)


def test_regression_recovers_an_exact_linear_relation():
    rng = np.random.default_rng(0)
    window = pd.DataFrame(rng.standard_normal((100, 2)), columns=["2 Yr", "10 Yr"])
    window["5 Yr"] = 0.3 * window["2 Yr"] + 0.8 * window["10 Yr"]

    assert regression(window) == pytest.approx([0.3, 0.8], abs=1e-12)


def test_key_rate_linear_weights_are_five_eighths_and_three_eighths():
    assert key_rate_linear(pd.DataFrame()).tolist() == [0.625, 0.375]


def test_hedge_backtest_estimates_only_on_earlier_days():
    changes = synthetic_changes(rows=30)
    windows = []

    def spy(window):
        windows.append(window.index.max())
        return np.array([0.0, 0.0])

    results = hedge_backtest(changes, window=10, step=5, rules={"spy": spy})

    assert windows == [9, 14, 19, 24]
    assert results.date.min() == 10
    assert results.groupby("date").size().max() == 1
    assert results.set_index("date").residual_bp.to_numpy() == pytest.approx(
        changes["5 Yr"].iloc[10:].to_numpy())
