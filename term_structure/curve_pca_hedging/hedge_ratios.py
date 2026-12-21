"""Hedge ratios for a 5Y position hedged with the 2Y and 10Y tenors, and an out-of-sample test.

All quantities are in DV01 units. The position is long USD 1 of 5Y DV01. A hedge sells w2 of 2Y DV01
and w10 of 10Y DV01. To first order, the daily residual of the hedged position, in bp, is

    residual = dy5 - w2 * dy2 - w10 * dy10

and the daily P&L is -residual for each USD 1 of DV01. A good hedge has a small residual variance.
The long 5Y and short 2Y and 10Y position is also the 2s5s10s butterfly trade.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from term_structure.curve_pca_hedging.yield_pca import fit_pca

TARGET, WINGS = "5 Yr", ("2 Yr", "10 Yr")

HedgeRule = Callable[[pd.DataFrame], np.ndarray]


def unhedged(window: pd.DataFrame) -> np.ndarray:
    return np.array([0.0, 0.0])


def dv01_ten_year_only(window: pd.DataFrame) -> np.ndarray:
    """Sell the same DV01 in the 10Y only. This hedges a parallel move."""
    return np.array([0.0, 1.0])


def dv01_split(window: pd.DataFrame) -> np.ndarray:
    """Sell half of the DV01 in the 2Y and half in the 10Y (the usual butterfly weights)."""
    return np.array([0.5, 0.5])


def key_rate_linear(window: pd.DataFrame) -> np.ndarray:
    """Split the DV01 by linear interpolation between the 2Y and 10Y tenors.

    If the curve is linear between 2Y and 10Y, the 5Y yield is 5/8 of the 2Y yield and 3/8 of the
    10Y yield. These are the key-rate DV01s of the 5Y position on a curve with only 2Y and 10Y nodes.
    """
    return np.array([(10.0 - 5.0) / 8.0, (5.0 - 2.0) / 8.0])


def regression(window: pd.DataFrame) -> np.ndarray:
    """Regress the 5Y change on the 2Y and 10Y changes. This gives the smallest in-sample variance."""
    x = window[list(WINGS)].to_numpy()
    return np.linalg.lstsq(x, window[TARGET].to_numpy(), rcond=None)[0]


def pca_neutral(window: pd.DataFrame) -> np.ndarray:
    """Choose the weights so that the hedged position has no exposure to PC1 and PC2.

    The remaining risk is PC3 (curvature) and the movements that PCA does not explain.
    """
    loadings = fit_pca(window).loadings
    wings = loadings.loc[list(WINGS), ["PC1", "PC2"]].to_numpy().T
    return np.linalg.solve(wings, loadings.loc[TARGET, ["PC1", "PC2"]].to_numpy())


HEDGE_RULES: dict[str, HedgeRule] = {
    "Unhedged": unhedged,
    "DV01, 10Y only": dv01_ten_year_only,
    "DV01, 50/50": dv01_split,
    "Key rate (linear)": key_rate_linear,
    "Regression": regression,
    "PCA (PC1, PC2 neutral)": pca_neutral,
}


def hedge_backtest(changes: pd.DataFrame, window: int = 504, step: int = 21,
                   rules: dict[str, HedgeRule] = HEDGE_RULES) -> pd.DataFrame:
    """Estimate each hedge on the trailing window, then apply it to the next `step` days.

    Each estimate uses only data before the days it hedges. Returns one row for each day and rule,
    with the 2 weights and the residual in bp.
    """
    records = []
    for end in range(window, len(changes), step):
        history = changes.iloc[end - window:end]
        future = changes.iloc[end:end + step]
        for name, rule in rules.items():
            w2, w10 = rule(history)
            residual = future[TARGET] - w2 * future[WINGS[0]] - w10 * future[WINGS[1]]
            records.extend({"date": day, "rule": name, "w2": w2, "w10": w10, "residual_bp": value}
                           for day, value in residual.items())
    return pd.DataFrame(records)
