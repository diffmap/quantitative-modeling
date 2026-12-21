"""Calibration of the implied volatility formula (5.18) to one day of option quotes (sections 5.2 and 5.3).

    fast factor only   I = b* + a_eps LMMR                                  one regression on all quotes
    slow factor only   I = b* + b_delta tau + a_delta LM,     LM = log(K/x)    one regression on all quotes
    fast and slow      I = b* + tau b_delta + (a_eps + tau a_delta) LMMR     two steps (5.24)-(5.25)

The two-step fit regresses I on LMMR for each expiry to get a_i and b_i (5.24). Then it regresses a_i and
b_i on tau_i (5.25). All fits are linear least squares, so they have no start value and no local minimum.
The input is a surface frame with the columns spot, strike, maturity, and iv, as in
derivatives_pricing.volatility_surface.market_data.load_slices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from derivatives_pricing.multiscale_volatility.perturbation import SkewTermStructure


@dataclass(frozen=True)
class SkewFit:
    model: SkewTermStructure
    per_expiry: pd.DataFrame  # maturity, a, b of the first step (two-step fit only, else empty)
    rmse: float  # root mean square of (formula - market) implied volatility over all quotes


def _lmmr(surface: pd.DataFrame) -> np.ndarray:
    return np.log(surface.strike.to_numpy() / surface.spot.to_numpy()) / surface.maturity.to_numpy()


def _result(model: SkewTermStructure, surface: pd.DataFrame, per_expiry: pd.DataFrame) -> SkewFit:
    error = model.implied_vol(surface.spot, surface.strike, surface.maturity) - surface.iv.to_numpy()
    return SkewFit(model, per_expiry, float(np.sqrt(np.mean(error**2))))


def fit_fast_only(surface: pd.DataFrame) -> SkewFit:
    a_eps, b_star = np.polyfit(_lmmr(surface), surface.iv.to_numpy(), 1)
    return _result(SkewTermStructure(b_star, 0.0, a_eps, 0.0), surface, pd.DataFrame())


def fit_slow_only(surface: pd.DataFrame) -> SkewFit:
    tau = surface.maturity.to_numpy()
    design = np.column_stack([np.ones_like(tau), tau, np.log(surface.strike / surface.spot)])
    b_star, b_delta, a_delta = np.linalg.lstsq(design, surface.iv.to_numpy(), rcond=None)[0]
    return _result(SkewTermStructure(b_star, b_delta, 0.0, a_delta), surface, pd.DataFrame())


def fit_two_factor(surface: pd.DataFrame) -> SkewFit:
    lmmr = _lmmr(surface)
    rows = []
    for maturity, index in surface.groupby("maturity").indices.items():
        a, b = np.polyfit(lmmr[index], surface.iv.to_numpy()[index], 1)
        rows.append({"maturity": maturity, "a": a, "b": b})
    per_expiry = pd.DataFrame(rows)
    a_delta, a_eps = np.polyfit(per_expiry.maturity, per_expiry.a, 1)
    b_delta, b_star = np.polyfit(per_expiry.maturity, per_expiry.b, 1)
    return _result(SkewTermStructure(b_star, b_delta, a_eps, a_delta), surface, per_expiry)
