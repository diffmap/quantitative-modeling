"""Calibration of Hull-White and G2++ to an at-the-money swaption matrix.

No free source publishes swaption volatilities, so the matrix is SYNTHETIC: G2++ prices with known
parameters on the real 2024-05-02 Treasury curve, quoted as normal (Bachelier) volatilities, plus
0.5bp of random quote noise. The test is then whether each model can reproduce the matrix shape.

Normal volatility of an ATM swaption: price = annuity * vol * sqrt(T / (2 pi)).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qmcore.calibrate import CalibrationResult, calibrate
from term_structure.short_rate_models.g2pp import G2PP
from term_structure.short_rate_models.hull_white import HullWhite, payment_schedule
from term_structure.short_rate_models.initial_curve import SvenssonCurve

EXPIRIES = (1, 2, 3, 5, 7, 10)
TENORS = (1, 2, 5, 10)
TRUE_G2PP = dict(a=0.6, sigma=0.02, b=0.05, eta=0.015, rho=-0.7)
QUOTE_NOISE = 0.5e-4


@dataclass(frozen=True)
class Swaption:
    expiry: float
    tenor: float
    strike: float
    annuity: float

    @property
    def normal_vega(self) -> float:
        """d price / d normal vol for an ATM swaption."""
        return self.annuity * np.sqrt(self.expiry / (2 * np.pi))


def atm_swaptions(curve: SvenssonCurve) -> list[Swaption]:
    out = []
    for expiry in EXPIRIES:
        for tenor in TENORS:
            times, accruals = payment_schedule(expiry, expiry + tenor)
            out.append(Swaption(expiry, tenor, curve.par_swap_rate(expiry, expiry + tenor),
                                float(np.sum(accruals * curve.discount(times)))))
    return out


def synthetic_matrix(curve: SvenssonCurve, seed: int = 0) -> pd.DataFrame:
    """ATM normal volatilities (in decimals) from the true G2++ model plus quote noise."""
    model = G2PP(curve=curve, **TRUE_G2PP)
    rng = np.random.default_rng(seed)
    rows = []
    for s in atm_swaptions(curve):
        vol = model.swaption(s.expiry, s.expiry + s.tenor, s.strike, True) / s.normal_vega
        rows.append({"expiry": s.expiry, "tenor": s.tenor, "strike": s.strike, "annuity": s.annuity,
                     "true_vol": vol, "vol": vol + QUOTE_NOISE * rng.standard_normal()})
    return pd.DataFrame(rows)


def model_vols(model: HullWhite | G2PP, matrix: pd.DataFrame) -> np.ndarray:
    return np.array([model.swaption(r.expiry, r.expiry + r.tenor, r.strike, True)
                     / (r.annuity * np.sqrt(r.expiry / (2 * np.pi))) for r in matrix.itertuples()])


def fit_hull_white(curve: SvenssonCurve, matrix: pd.DataFrame) -> tuple[HullWhite, CalibrationResult]:
    vega = (matrix.annuity * np.sqrt(matrix.expiry / (2 * np.pi))).to_numpy()
    market = matrix.vol.to_numpy() * vega

    def pricer(x):
        return model_vols(HullWhite(x[0], x[1], curve), matrix) * vega

    result = calibrate(pricer, market, vega, np.array([0.1, 0.01]), np.array([1e-3, 1e-4]), np.array([2.0, 0.1]))
    return HullWhite(*result.parameters, curve), result


def fit_g2pp(curve: SvenssonCurve, matrix: pd.DataFrame,
             start: tuple[float, ...] = (0.3, 0.01, 0.1, 0.01, -0.3)) -> tuple[G2PP, CalibrationResult]:
    vega = (matrix.annuity * np.sqrt(matrix.expiry / (2 * np.pi))).to_numpy()
    market = matrix.vol.to_numpy() * vega

    def pricer(x):
        return model_vols(G2PP(*x, curve=curve), matrix) * vega

    # a >= 0.1 > b: the 2 factors are interchangeable, so the bounds fix which one is the fast factor.
    lower, upper = np.array([0.1, 1e-4, 1e-3, 1e-4, -0.99]), np.array([3.0, 0.1, 0.1, 0.1, 0.99])
    result = calibrate(pricer, market, vega, np.array(start), lower, upper)
    return G2PP(*result.parameters, curve=curve), result
