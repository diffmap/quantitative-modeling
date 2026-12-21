"""SPY implied volatility slices on one quote date.

The discount rate for each expiry is the zero rate of the Federal Reserve GSW Treasury curve on the quote
date. The forward comes from put-call parity: F = median of K + e^{rT} (C - P) over strikes within 3% of
the spot. It contains the dividends, so the dividend yield is q = r - ln(F / S) / T. (A regression of
C - P on K could also give the discount factor, but at short expiries it is very noisy: rates of -50%.)

The slices keep out-of-the-money quotes only (puts below F, calls at or above F). Each quote has a bid,
an ask, and a mid implied volatility. The fits use the mid; the bid and ask show the market uncertainty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from numerical_methods.lattice_methods.spy_early_exercise import load_chain
from qmcore import black_scholes
from term_structure.short_rate_models.initial_curve import SvenssonCurve


def parity_forward(chain: pd.DataFrame, rate: float, band: float = 0.03) -> float:
    """F = median of K + e^{rT} (C - P) over strikes within `band` of the spot."""
    pairs = chain.pivot_table(index="strike", columns="is_call", values="mid").dropna()
    spot, maturity = float(chain.spot.iloc[0]), float(chain.maturity.iloc[0])
    near = pairs[np.abs(pairs.index / spot - 1) <= band]
    return float(np.median(near.index + np.exp(rate * maturity) * (near[True] - near[False])))


def thin(k: np.ndarray, count: int) -> np.ndarray:
    """Indices of at most `count` quotes: for each point of an even grid from min(k) to max(k), the nearest quote."""
    if k.size <= count:
        return np.arange(k.size)
    grid = np.linspace(k.min(), k.max(), count)
    return np.unique(np.abs(k[None, :] - grid[:, None]).argmin(axis=1))


def load_slices(quote_date: str, expiries: list[str], min_mid: float = 0.05, max_spread: float = 0.5,
                k_range: tuple[float, float] = (-1.0, 0.5), per_expiry: int | None = 20) -> pd.DataFrame:
    """Out-of-the-money quotes for each expiry with mid, bid, and ask implied volatilities.
    k = ln(K / F) is the log forward moneyness; w = iv^2 T is the total implied variance.
    The quotes must satisfy k_range[0] sqrt(T') <= k <= k_range[1] sqrt(T'), with T' = max(T, 1 month).
    With `per_expiry`, each expiry keeps at most that many quotes, spread evenly in k (see `thin`)."""
    curve = SvenssonCurve.from_gsw(quote_date)
    frames = []
    for expiry in expiries:
        chain = load_chain(quote_date, expiry)
        spot, maturity = float(chain.spot.iloc[0]), float(chain.maturity.iloc[0])
        rate = float(curve.zero_rate(maturity))
        discount = np.exp(-rate * maturity)
        forward = parity_forward(chain, rate)
        dividend = rate - np.log(forward / spot) / maturity
        k = np.log(chain.strike / forward)
        out_of_money = np.where(chain.strike < forward, ~chain.is_call, chain.is_call)
        scale = np.sqrt(max(maturity, 1 / 12))
        keep = (out_of_money & (chain.mid >= min_mid) & ((chain.ask - chain.bid) <= max_spread * chain.mid)
                & (k >= k_range[0] * scale) & (k <= k_range[1] * scale))
        q = chain[keep].sort_values("strike").reset_index(drop=True)
        if per_expiry is not None:
            q = q.iloc[thin(np.log(q.strike.to_numpy() / forward), per_expiry)].copy()
        q["expiry"], q["forward"], q["discount"], q["rate"], q["dividend"] = expiry, forward, discount, rate, dividend
        q["k"] = np.log(q.strike / forward)
        for column, price in (("iv", q.mid), ("iv_bid", q.bid), ("iv_ask", q.ask)):
            q[column] = [black_scholes.implied_vol(p, spot, r.strike, maturity, rate, dividend, r.is_call)
                         for p, r in zip(price, q.itertuples())]
        frames.append(q.dropna(subset=["iv"]))
    surface = pd.concat(frames, ignore_index=True)
    surface["w"] = surface.iv**2 * surface.maturity
    surface["vega"] = black_scholes.vega(surface.spot, surface.strike, surface.maturity, surface.rate,
                                         surface.dividend, surface.iv)
    return surface.sort_values(["maturity", "strike"]).reset_index(drop=True)
