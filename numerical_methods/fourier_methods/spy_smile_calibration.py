"""Calibrate the 5 models of characteristic_functions to the SPY volatility smile on one date.

All expiries share one parameter set, so the fit tests the term structure of the smile as well as
its shape. Each model price comes from the COS method.

Data steps for each expiry:
  1. The implied forward F is the median of K + exp(r T) (C - P) over strikes within 3% of the spot.
     It contains the dividends, so the effective dividend yield is q = r - ln(F / S) / T.
  2. Keep out-of-the-money quotes only (puts below F, calls at or above F), with a mid of at least
     USD 0.10, a bid-ask spread of at most 25% of the mid, and 0.85 <= K / F <= 1.06.
     Out-of-the-money SPY options have little early exercise value, so a European model fits them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from numerical_methods.fourier_methods.characteristic_functions import MODELS, Model
from numerical_methods.fourier_methods.fourier_pricers import cos_method
from numerical_methods.lattice_methods.spy_early_exercise import load_chain
from qmcore import black_scholes
from qmcore.calibrate import CalibrationResult, calibrate

STARTS: dict[str, tuple[float, ...]] = {
    "Black-Scholes": (0.13,),
    "Heston": (0.02, 2.0, 0.04, 0.5, -0.7),
    "Bates": (0.02, 2.0, 0.04, 0.5, -0.7, 0.5, -0.05, 0.05),
    "Variance Gamma": (0.12, 0.2, -0.14),
    "CGMY": (1.0, 5.0, 10.0, 0.5),
}


def load_surface(quote_date: str, expiries: list[str], rate: float) -> pd.DataFrame:
    frames = []
    for expiry in expiries:
        chain = load_chain(quote_date, expiry)
        spot, maturity = float(chain.spot.iloc[0]), float(chain.maturity.iloc[0])
        pairs = chain.pivot_table(index="strike", columns="is_call", values="mid").dropna()
        near = pairs[(pairs.index / spot - 1).__abs__() <= 0.03]
        forward = float(np.median(near.index + np.exp(rate * maturity) * (near[True] - near[False])))
        out_of_money = np.where(chain.strike < forward, ~chain.is_call, chain.is_call)
        keep = (out_of_money & (chain.mid >= 0.10) & ((chain.ask - chain.bid) <= 0.25 * chain.mid)
                & (chain.strike / forward >= 0.85) & (chain.strike / forward <= 1.06))
        quotes = chain[keep].copy()
        quotes["expiry"] = expiry
        quotes["forward"] = forward
        quotes["dividend"] = rate - np.log(forward / spot) / maturity
        frames.append(quotes)
    surface = pd.concat(frames, ignore_index=True)
    surface["iv"] = [black_scholes.implied_vol(r.mid, r.spot, r.strike, r.maturity, rate, r.dividend, r.is_call)
                     for r in surface.itertuples()]
    surface = surface.dropna(subset=["iv"]).reset_index(drop=True)
    surface["vega"] = black_scholes.vega(surface.spot, surface.strike, surface.maturity, rate, surface.dividend,
                                         surface.iv)
    return surface


def model_prices(model: Model, surface: pd.DataFrame, rate: float, terms: int = 256) -> np.ndarray:
    prices = np.empty(len(surface))
    for _, group in surface.groupby("expiry"):
        row = group.iloc[0]
        calls = cos_method(model, row.spot, group.strike.to_numpy(), row.maturity, rate, row.dividend, terms)
        parity = row.spot * np.exp(-row.dividend * row.maturity) - group.strike.to_numpy() * np.exp(-rate * row.maturity)
        prices[group.index] = np.where(group.is_call, calls, calls - parity)
    return prices


def fit(model_name: str, surface: pd.DataFrame, rate: float,
        start: tuple[float, ...] | None = None) -> tuple[Model, CalibrationResult]:
    cls = MODELS[model_name]

    def pricer(x: np.ndarray) -> np.ndarray | None:
        model = cls(*x)
        return model_prices(model, surface, rate) if model.is_valid() else None

    result = calibrate(pricer, surface.mid.to_numpy(), surface.vega.to_numpy(), np.array(start or STARTS[model_name]),
                       np.array(cls.LOWER), np.array(cls.UPPER))
    return cls(*result.parameters), result


def model_implied_vols(prices: np.ndarray, surface: pd.DataFrame, rate: float) -> np.ndarray:
    return np.array([black_scholes.implied_vol(p, r.spot, r.strike, r.maturity, rate, r.dividend, r.is_call)
                     for p, r in zip(prices, surface.itertuples())])
