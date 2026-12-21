"""Implied volatility of real SPY options with and without the early exercise right.

SPY options are American: the holder can exercise on any day. A European model ignores this right.
For a put, early exercise has value when interest rates are high, because the holder receives the
strike early and earns interest on it. A European model then explains the extra price with a higher
volatility, so its implied volatility is too high for deep in-the-money puts.

The study uses one quote date and one expiry with no SPY dividend between them. Then early exercise
of a call has no value, so the call implied volatility is a check for the put implied volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from numerical_methods.lattice_methods.binomial_trees import (
    Contract,
    Market,
    Tree,
    price_binomial,
)
from qmcore import black_scholes
from qmcore.data.storage_layers import silver_dir

QUOTE_TIME_FRACTION = (16.0 - 15.75) / 24.0  # quotes are at 15:45; options expire at 16:00


def load_chain(quote_date: str, expiry: str) -> pd.DataFrame:
    """Return the quotes for one date and expiry: strike, right, bid, ask, mid, spot, maturity."""
    path = silver_dir("spy_options") / "eod_snapshot" / f"expiry={expiry.replace('-', '')}.parquet"
    quotes = pd.read_parquet(path)
    quotes = quotes[quotes.date.astype(str) == quote_date]
    days = (pd.Timestamp(expiry) - pd.Timestamp(quote_date)).days
    chain = pd.DataFrame({
        "strike": quotes.strike.to_numpy(),
        "is_call": (quotes.right == "C").to_numpy(),
        "bid": quotes.bid_quote.to_numpy(),
        "ask": quotes.ask_quote.to_numpy(),
        "spot": quotes.underlying_price.to_numpy(),
        "volume": quotes.daily_volume.to_numpy(),
    })
    chain["mid"] = 0.5 * (chain.bid + chain.ask)
    chain["maturity"] = (days + QUOTE_TIME_FRACTION) / 365.0
    return chain[(chain.bid > 0) & (chain.ask > chain.bid)].reset_index(drop=True)


def treasury_bill_rate(quote_date: str) -> float:
    """Return the 1-month Treasury yield on the date as a continuously compounded rate."""
    fred = pd.read_parquet(silver_dir("fred") / "wide.parquet").set_index("date")
    fred.index = pd.to_datetime(fred.index)
    return float(np.log1p(fred.loc[quote_date, "DGS1MO"] / 100.0))


def american_price(spot: float, strike: float, maturity: float, rate: float, dividend: float,
                   vol: float, is_call: bool, steps: int = 201) -> float:
    contract = Contract(strike, maturity, is_call, american=True)
    return price_binomial(Tree.LEISEN_REIMER, contract, Market(spot, rate, dividend, vol), steps).price


def american_implied_vol(target: float, spot: float, strike: float, maturity: float, rate: float,
                         dividend: float, is_call: bool, steps: int = 201) -> float:
    """Return the volatility that makes the Leisen-Reimer American price equal the target, or NaN."""
    def gap(vol: float) -> float:
        return american_price(spot, strike, maturity, rate, dividend, vol, is_call, steps) - target

    # Below about 2% the Leisen-Reimer probabilities reach 0 or 1 for deep strikes, so the tree fails.
    low, high = 0.02, 3.0
    if gap(low) > 0 or gap(high) < 0:
        return float("nan")
    return brentq(gap, low, high, xtol=1e-8)


def implied_vols(chain: pd.DataFrame, rate: float, dividend: float = 0.0,
                 steps: int = 201) -> pd.DataFrame:
    """Add the European (Black-Scholes) and American (tree) implied volatility of each mid price.

    Also add the early exercise premium: the American price minus the European price, both at the
    American implied volatility.
    """
    out = chain.copy()
    european, american, premium = [], [], []
    for row in out.itertuples():
        args = (row.spot, row.strike, row.maturity, rate, dividend)
        iv_eu = black_scholes.implied_vol(row.mid, *args, row.is_call)
        iv_am = american_implied_vol(row.mid, *args, row.is_call, steps)
        european.append(iv_eu)
        american.append(iv_am)
        premium.append(row.mid - float(black_scholes.price(*args, iv_am, row.is_call))
                       if np.isfinite(iv_am) else np.nan)
    out["iv_european"], out["iv_american"], out["early_exercise_premium"] = european, american, premium
    return out
