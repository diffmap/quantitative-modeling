"""FRTB internal-model expected shortfall with liquidity horizons (Basel MAR33).

Each risk factor has a liquidity horizon LH in {10, 20, 40, 60, 120} days: the time to exit or hedge it in stress.
ES_T(P, j) is the 10-day ES at 97.5% when only the risk factors with LH >= LH_j move. The capital ES is
    ES = sqrt( ES_T(P)^2 + sum_{j >= 2} ( ES_T(P, j) sqrt((LH_j - LH_{j-1}) / T) )^2 ),   T = 10.
So a factor with a 60-day horizon counts for its 10-day loss, then again for each later block of days.
Here the 10-day ES is the 1-day historical ES times sqrt(10).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (10, 20, 40, 60, 120)
BASE = 10

# Simplified mapping of each ETF to one MAR33 risk-factor category.
LIQUIDITY_HORIZON = {
    "SPY": 10,  # equity price, large cap
    "EFA": 10,  # equity price, large cap
    "TLT": 10,  # interest rate, specified currency (USD)
    "GLD": 20,  # commodity price, precious metals
    "HYG": 60,  # credit spread, corporate high yield
}


def historical_es(losses: np.ndarray, q: float = 0.975) -> float:
    ordered = np.sort(np.asarray(losses))
    return float(ordered[int(np.floor(q * ordered.size)):].mean())


def liquidity_adjusted_es(returns: pd.DataFrame, weights: dict[str, float], q: float = 0.975,
                          horizons: dict[str, int] = LIQUIDITY_HORIZON) -> dict[str, float]:
    """Returns ES_T(P, j) for each LH_j, and the liquidity-adjusted ES. `returns` are log returns in percent."""
    simple = np.expm1(returns / 100)
    w = pd.Series(weights)[returns.columns]
    out = {}
    total = 0.0
    previous = None
    for lh in HORIZONS:
        mask = np.array([horizons[c] >= lh for c in returns.columns], dtype=float)
        es = historical_es(-100 * simple.to_numpy() @ (w.to_numpy() * mask), q) * np.sqrt(BASE)
        out[f"ES_T(P, LH >= {lh})"] = es
        total += es**2 if previous is None else (es * np.sqrt((lh - previous) / BASE)) ** 2
        previous = lh
    out["Liquidity-adjusted ES"] = float(np.sqrt(total))
    return out
