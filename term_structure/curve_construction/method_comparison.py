"""Studies that compare the 4 curve methods on real Treasury data.

The notebook calls these functions and plots the results. The curve logic is in `curve_fitting.py`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from qmcore.data.storage_layers import silver_dir
from term_structure.curve_construction.curve_fitting import (
    DTYPE,
    TREASURY_TENORS,
    Interpolation,
    ParInstruments,
    ZeroCurve,
    bond_pv,
    fit_par_curve,
    par_yield,
    quote_sensitivity,
    treasury_instruments,
)

METHODS = list(Interpolation)
METHOD_LABELS = {
    Interpolation.LINEAR_ZERO: "Linear",
    Interpolation.LOG_LINEAR_DISCOUNT: "Flat forward",
    Interpolation.CUBIC_ZERO: "Cubic spline",
    Interpolation.MONOTONE_CONVEX: "Monotone convex",
}
TENOR_LABEL = {years: label for label, years in TREASURY_TENORS.items()}


def load_par_yields(start: str, end: str) -> pd.DataFrame:
    """Return the daily Treasury par yields, in percent, for the study window."""
    par = pd.read_parquet(silver_dir("treasury") / "par_yields.parquet").set_index("date")
    return par.loc[start:end]


def load_gsw() -> pd.DataFrame:
    """Return the Federal Reserve GSW curve table, indexed by date."""
    return pd.read_parquet(silver_dir("gsw") / "gsw.parquet").set_index("date")


def fit_all(instruments: ParInstruments) -> dict[Interpolation, ZeroCurve]:
    """Fit one curve for each method to the same quotes."""
    return {m: fit_par_curve(instruments, m) for m in METHODS}


def tenor_labels(instruments: ParInstruments) -> list[str]:
    return [TENOR_LABEL[m] for m in instruments.maturities.tolist()]


def forward_response(curve: ZeroCurve, instruments: ParInstruments, grid: Tensor) -> Tensor:
    """Return the forward-rate change in bp at each grid point for +1bp on each quote.

    Row i is grid point i. Column j is quote j. The values come from autograd, not from a refit.
    """
    response = quote_sensitivity(curve, instruments, lambda c: c.forward_rate(grid))
    return response.detach() * 1e4


def far_share(response: Tensor, grid: Tensor, column: int, near: tuple[float, float]) -> float:
    """Return the share of the total absolute response outside the maturity range `near`."""
    far = (grid < near[0]) | (grid > near[1])
    magnitude = response[:, column].abs()
    return float(magnitude[far].sum() / magnitude.sum())


def key_rate_dv01(curve: ZeroCurve, instruments: ParInstruments, maturity: float,
                  coupon: float, face: float = 1_000_000) -> np.ndarray:
    """Return the bond price change in dollars for +1bp on each quote, with the curve fitted again."""
    value = lambda c: bond_pv(c, maturity, coupon)  # noqa: E731
    return quote_sensitivity(curve, instruments, value).detach().numpy() * face


def bump_to_autograd_ratio(curve: ZeroCurve, instruments: ParInstruments,
                           value: Callable[[ZeroCurve], Tensor], column: int,
                           bumps: Iterable[float]) -> list[float]:
    """Divide the bump-and-refit sensitivity by the autograd sensitivity, for each bump size."""
    exact = float(quote_sensitivity(curve, instruments, value, bump=1.0)[column])
    ratios = []
    for size in bumps:
        quotes = instruments.quotes.clone()
        quotes[column] += size
        bumped = fit_par_curve(ParInstruments.from_par_yields(instruments.maturities, quotes),
                               curve.method)
        ratios.append(float(value(bumped) - value(curve)) / size / exact)
    return ratios


def leave_one_tenor_out(par: pd.DataFrame, days: Sequence[pd.Timestamp],
                        held_out: Sequence[str]) -> pd.DataFrame:
    """Remove one quote, fit the curve to the other quotes, and predict the removed quote.

    Returns one row for each day, removed tenor, and method, with the error in bp.
    """
    records = []
    for day in days:
        full = treasury_instruments(par.loc[day])
        labels = tenor_labels(full)
        for label in held_out:
            if label not in labels:
                continue
            keep = [i for i, name in enumerate(labels) if name != label]
            train = ParInstruments.from_par_yields(full.maturities[keep], full.quotes[keep])
            actual = float(full.quotes[labels.index(label)])
            for method in METHODS:
                predicted = float(par_yield(fit_par_curve(train, method), TREASURY_TENORS[label]))
                records.append({"date": day, "tenor": label, "method": method,
                                "error_bp": (predicted - actual) * 1e4})
    return pd.DataFrame(records)


def compare_with_gsw(par: pd.DataFrame, gsw: pd.DataFrame, days: Sequence[pd.Timestamp],
                     maturities: Sequence[float]) -> pd.DataFrame:
    """Return the zero-rate difference, model minus GSW, in bp for each day, maturity, and method.

    GSW publishes whole-year maturities only, so each maturity must be a whole number of years.
    """
    columns = [f"SVENY{int(t):02d}" for t in maturities]
    points = torch.tensor(list(maturities), dtype=DTYPE)
    records = []
    for day in days:
        instruments = treasury_instruments(par.loc[day])
        reference = gsw.loc[day, columns].to_numpy(dtype=float)
        for method in METHODS:
            model = fit_par_curve(instruments, method).zero_rate(points).detach().numpy() * 100
            for t, diff in zip(maturities, (model - reference) * 100):
                records.append({"date": day, "maturity": t, "method": method, "diff_bp": diff})
    return pd.DataFrame(records)


def rms(values: pd.Series) -> float:
    """Return the root mean square of the values."""
    return float(np.sqrt(np.mean(np.square(values))))
