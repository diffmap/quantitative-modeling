import pandas as pd
import pytest

from term_structure.curve_construction.method_comparison import leave_one_tenor_out, rms
from term_structure.curve_construction.curve_fitting import Interpolation

FLAT_LABELS = ["1 Mo", "3 Mo", "6 Mo", "1 Yr", "2 Yr", "5 Yr", "7 Yr", "10 Yr", "30 Yr"]


def test_leave_one_tenor_out_on_flat_quotes_is_exact_except_for_the_cubic_spline():
    day = pd.Timestamp("2024-01-02")
    par = pd.DataFrame([{label: 4.0 for label in FLAT_LABELS}], index=[day])

    errors = leave_one_tenor_out(par, [day], ["5 Yr", "7 Yr", "10 Yr"])

    assert len(errors) == 12
    by_method = errors.groupby("method").error_bp.apply(lambda e: e.abs().max())
    assert by_method[Interpolation.LINEAR_ZERO] < 1e-8
    assert by_method[Interpolation.LOG_LINEAR_DISCOUNT] < 1e-8
    assert by_method[Interpolation.MONOTONE_CONVEX] < 1e-8
    # The short end of the zero curve is not flat (bills pay once, notes pay twice a year),
    # and the natural spline carries that shape into the 5Y gap.
    assert by_method[Interpolation.CUBIC_ZERO] == pytest.approx(0.4947, abs=1e-3)


def test_leave_one_tenor_out_skips_a_tenor_that_has_no_quote():
    day = pd.Timestamp("2024-01-02")
    par = pd.DataFrame([{label: 4.0 for label in FLAT_LABELS}], index=[day])

    assert leave_one_tenor_out(par, [day], ["20 Yr"]).empty


def test_rms():
    assert rms(pd.Series([3.0, -4.0])) == pytest.approx(12.5 ** 0.5)
