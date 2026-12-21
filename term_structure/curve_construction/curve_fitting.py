"""Yield curve construction: interpolation, par-curve fitting, and quote risk.

Each interpolation method maps node times t_i > 0 and continuously compounded node zero rates
r_i to the integrated forward rate I(t) = r(t) * t = -ln P(t). All functions are pure torch, so
autograd gives forward rates (dI/dt) and sensitivities to the node rates (dI/dr_i).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor

DTYPE = torch.float64
ArrayLike = Tensor | Sequence[float] | float


class Interpolation(StrEnum):
    LINEAR_ZERO = "linear_zero"
    LOG_LINEAR_DISCOUNT = "log_linear_discount"
    CUBIC_ZERO = "cubic_zero"
    MONOTONE_CONVEX = "monotone_convex"


def _safe(den: Tensor) -> Tensor:
    """Replace zero denominators so that unused torch.where branches do not produce NaN gradients."""
    return torch.where(den.abs() < 1e-14, torch.ones_like(den), den)


def _segments(knots: Tensor, t: Tensor) -> Tensor:
    """Index i of the segment [knots[i], knots[i+1]] that holds t, clamped to valid segments."""
    return (torch.searchsorted(knots, t, right=False) - 1).clamp(0, knots.numel() - 2)


def linear_zero(times: Tensor, zeros: Tensor, t: Tensor) -> Tensor:
    """Linear in the zero rate. Flat zero rate outside the node range."""
    tc = t.clamp(times[0], times[-1])
    i = _segments(times, tc)
    w = (tc - times[i]) / (times[i + 1] - times[i])
    return (zeros[i] + w * (zeros[i + 1] - zeros[i])) * t


def log_linear_discount(times: Tensor, zeros: Tensor, t: Tensor) -> Tensor:
    """Linear in ln P(t), which gives piecewise constant forwards. Flat last forward after the last node."""
    knots = torch.cat([times.new_zeros(1), times])
    integrals = torch.cat([zeros.new_zeros(1), zeros * times])
    i = _segments(knots, t)
    slope = (integrals[i + 1] - integrals[i]) / (knots[i + 1] - knots[i])
    return integrals[i] + slope * (t - knots[i])


def _natural_spline_second_derivatives(x: Tensor, y: Tensor) -> Tensor:
    n = x.numel()
    h = x[1:] - x[:-1]
    system = torch.zeros(n, n, dtype=x.dtype)
    system[0, 0] = system[-1, -1] = 1.0
    rows = torch.arange(1, n - 1)
    system[rows, rows - 1] = h[:-1]
    system[rows, rows] = 2.0 * (h[:-1] + h[1:])
    system[rows, rows + 1] = h[1:]
    slopes = (y[1:] - y[:-1]) / h
    rhs = torch.cat([y.new_zeros(1), 6.0 * (slopes[1:] - slopes[:-1]), y.new_zeros(1)])
    return torch.linalg.solve(system, rhs)


def cubic_zero(times: Tensor, zeros: Tensor, t: Tensor) -> Tensor:
    """Natural cubic spline on the zero rate. Flat zero rate outside the node range."""
    m = _natural_spline_second_derivatives(times, zeros)
    tc = t.clamp(times[0], times[-1])
    i = _segments(times, tc)
    h = times[i + 1] - times[i]
    a = (times[i + 1] - tc) / h
    b = (tc - times[i]) / h
    rate = a * zeros[i] + b * zeros[i + 1] + ((a**3 - a) * m[i] + (b**3 - b) * m[i + 1]) * h**2 / 6.0
    return rate * t


def _monotone_convex_g_integral(g0: Tensor, g1: Tensor, x: Tensor) -> Tensor:
    """Integral from 0 to x of the Hagan-West correction g(x), with g(0) = g0 and g(1) = g1.

    The integral is 0 at x = 1 in every region, so each segment keeps its discrete forward.
    """
    x2, x3 = x * x, x * x * x
    region1 = g0 * (x - 2 * x2 + x3) + g1 * (-x2 + x3)

    eta2 = (g1 + 2 * g0) / _safe(g1 - g0)
    tail2 = (g1 - g0) * (x - eta2).clamp(min=0) ** 3 / _safe((1 - eta2) ** 2) / 3
    region2 = g0 * x + tail2

    eta3 = 3 * g1 / _safe(g1 - g0)
    head3 = torch.where(
        x < eta3,
        eta3 - (eta3 - x).clamp(min=0) ** 3 / _safe(eta3**2),
        eta3,
    )
    region3 = g1 * x + (g0 - g1) * head3 / 3

    eta4 = g1 / _safe(g0 + g1)
    a4 = -g0 * g1 / _safe(g0 + g1)
    left4 = torch.where(
        x <= eta4,
        eta4 - (eta4 - x).clamp(min=0) ** 3 / _safe(eta4**2),
        eta4,
    )
    right4 = (x - eta4).clamp(min=0) ** 3 / _safe((1 - eta4) ** 2)
    region4 = a4 * x + (g0 - a4) * left4 / 3 + (g1 - a4) * right4 / 3

    in1 = ((g0 < 0) & (g1 >= -0.5 * g0) & (g1 <= -2 * g0)) | (
        (g0 > 0) & (g1 <= -0.5 * g0) & (g1 >= -2 * g0)
    )
    in1 = in1 | ((g0 == 0) & (g1 == 0))
    in2 = ((g0 < 0) & (g1 > -2 * g0)) | ((g0 > 0) & (g1 < -2 * g0))
    in3 = ((g0 > 0) & (g1 < 0) & (g1 > -0.5 * g0)) | ((g0 < 0) & (g1 > 0) & (g1 < -0.5 * g0))
    return torch.where(in1, region1, torch.where(in2, region2, torch.where(in3, region3, region4)))


def monotone_convex_node_forwards(times: Tensor, zeros: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return the knots (with 0 added), the discrete forwards, and the instantaneous node forwards."""
    knots = torch.cat([times.new_zeros(1), times])
    integrals = torch.cat([zeros.new_zeros(1), zeros * times])
    discrete = (integrals[1:] - integrals[:-1]) / (knots[1:] - knots[:-1])
    if discrete.numel() == 1:
        return knots, discrete, discrete.repeat(2)
    left, mid, right = knots[:-2], knots[1:-1], knots[2:]
    inner = ((mid - left) * discrete[1:] + (right - mid) * discrete[:-1]) / (right - left)
    first = discrete[0] - 0.5 * (inner[0] - discrete[0])
    last = discrete[-1] - 0.5 * (inner[-1] - discrete[-1])
    return knots, discrete, torch.cat([first.reshape(1), inner, last.reshape(1)])


def monotone_convex(times: Tensor, zeros: Tensor, t: Tensor) -> Tensor:
    """Hagan-West (2006) monotone convex method, without the positivity collar.

    The forward curve is continuous, each segment reproduces its discrete forward, and a change
    to one input changes the forward curve on at most 3 adjacent segments.
    After the last node, the forward stays flat at the last node forward.
    """
    knots, discrete, node_fwd = monotone_convex_node_forwards(times, zeros)
    integrals = torch.cat([zeros.new_zeros(1), zeros * times])
    tc = t.clamp(max=knots[-1])
    i = _segments(knots, tc)
    width = knots[i + 1] - knots[i]
    x = (tc - knots[i]) / width
    g0 = node_fwd[i] - discrete[i]
    g1 = node_fwd[i + 1] - discrete[i]
    inside = integrals[i] + discrete[i] * (tc - knots[i]) + width * _monotone_convex_g_integral(g0, g1, x)
    return inside + node_fwd[-1] * (t - tc)


INTEGRATED_FORWARD: dict[Interpolation, Callable[[Tensor, Tensor, Tensor], Tensor]] = {
    Interpolation.LINEAR_ZERO: linear_zero,
    Interpolation.LOG_LINEAR_DISCOUNT: log_linear_discount,
    Interpolation.CUBIC_ZERO: cubic_zero,
    Interpolation.MONOTONE_CONVEX: monotone_convex,
}


def as_tensor(values: ArrayLike) -> Tensor:
    return torch.as_tensor(values, dtype=DTYPE)


@dataclass(frozen=True)
class ZeroCurve:
    """A discount curve defined by continuously compounded zero rates at node times (years)."""

    times: Tensor
    zeros: Tensor
    method: Interpolation

    def integrated_forward(self, t: ArrayLike) -> Tensor:
        return INTEGRATED_FORWARD[self.method](self.times, self.zeros, as_tensor(t))

    def discount(self, t: ArrayLike) -> Tensor:
        return torch.exp(-self.integrated_forward(t))

    def zero_rate(self, t: ArrayLike) -> Tensor:
        t = as_tensor(t)
        return self.integrated_forward(t) / t

    def forward_rate(self, t: ArrayLike) -> Tensor:
        """Instantaneous forward f(t) = dI/dt. The result stays differentiable in the node rates."""
        t = as_tensor(t).detach().clone().requires_grad_(True)
        (forward,) = torch.autograd.grad(
            self.integrated_forward(t).sum(), t, create_graph=True
        )
        return forward

    def with_zeros(self, zeros: Tensor) -> ZeroCurve:
        return ZeroCurve(self.times, zeros, self.method)


# Instruments and curve fitting ------------------------------------------------


def cashflow_schedule(maturity: float, frequency: int = 2) -> tuple[Tensor, Tensor]:
    """Payment times and accrual fractions, generated backward from maturity.

    The first period is short when the maturity is not a multiple of the coupon period.
    """
    period = 1.0 / frequency
    count = max(1, math.ceil(maturity / period - 1e-9))
    times = torch.tensor(
        [maturity - period * k for k in reversed(range(count))], dtype=DTYPE
    )
    accruals = torch.diff(times, prepend=times.new_zeros(1))
    return times, accruals


def bond_pv(curve: ZeroCurve, maturity: float, coupon: float, frequency: int = 2) -> Tensor:
    """Present value of a fixed-coupon bond with face value 1."""
    times, accruals = cashflow_schedule(maturity, frequency)
    return (coupon * accruals * curve.discount(times)).sum() + curve.discount(maturity)


def par_yield(curve: ZeroCurve, maturity: float, frequency: int = 2) -> Tensor:
    """The coupon that prices a bond at par: (1 - P(T)) / annuity."""
    times, accruals = cashflow_schedule(maturity, frequency)
    annuity = (accruals * curve.discount(times)).sum()
    return (1.0 - curve.discount(maturity)) / annuity


@dataclass(frozen=True)
class ParInstruments:
    """Par bonds: each instrument prices at 1 when its coupon equals its quoted par yield.

    A maturity of one coupon period or less is a single payment of 1 + quote * maturity,
    which is the bill price for a simple-interest yield.
    """

    maturities: Tensor
    quotes: Tensor
    pay_times: Tensor
    accruals: Tensor
    owner: Tensor

    @classmethod
    def from_par_yields(
        cls, maturities: ArrayLike, quotes: ArrayLike, frequency: int = 2
    ) -> ParInstruments:
        maturities, quotes = as_tensor(maturities), as_tensor(quotes)
        if not bool((maturities[1:] > maturities[:-1]).all()):
            raise ValueError("Maturities must be strictly increasing.")
        schedules = [cashflow_schedule(float(m), frequency) for m in maturities]
        return cls(
            maturities=maturities,
            quotes=quotes,
            pay_times=torch.cat([s[0] for s in schedules]),
            accruals=torch.cat([s[1] for s in schedules]),
            owner=torch.cat([torch.full((len(s[0]),), i) for i, s in enumerate(schedules)]),
        )

    def residuals(
        self, zeros: Tensor, method: Interpolation, quotes: Tensor | None = None
    ) -> Tensor:
        """Model price minus par for each instrument, on a curve with nodes at the maturities."""
        quotes = self.quotes if quotes is None else quotes
        curve = ZeroCurve(self.maturities, zeros, method)
        coupons = quotes[self.owner] * self.accruals * curve.discount(self.pay_times)
        coupon_pv = torch.zeros_like(quotes).index_add(0, self.owner, coupons)
        return coupon_pv + curve.discount(self.maturities) - 1.0


def fit_par_curve(
    instruments: ParInstruments,
    method: Interpolation,
    tolerance: float = 1e-10,
    max_iterations: int = 50,
) -> ZeroCurve:
    """Solve for the node zero rates that reprice every instrument at par (global Newton solve).

    A global solve works for non-local methods (cubic spline, monotone convex), where a
    sequential bootstrap would change the fit of earlier instruments.

    The tolerance is a price error per unit face: 1e-10 is $0.0001 per $1mm, about 1e-7 bp in
    yield. A tighter tolerance can fail for monotone convex. When the root is on a region
    boundary (on 2020-12-11 the flat 1M-6M segments have g1 = -2 g0), the residual is not
    differentiable at the root, and Newton stops near 1e-11.
    """
    q = instruments.quotes
    zeros = 2.0 * torch.log1p(q / 2.0)
    for _ in range(max_iterations):
        residual = instruments.residuals(zeros, method)
        if float(residual.abs().max()) < tolerance:
            return ZeroCurve(instruments.maturities, zeros, method)
        jacobian = torch.autograd.functional.jacobian(
            lambda z: instruments.residuals(z, method), zeros
        )
        zeros = zeros - torch.linalg.solve(jacobian, residual)
    raise RuntimeError(f"Curve fit did not converge in {max_iterations} iterations ({method}).")


def zero_quote_jacobian(curve: ZeroCurve, instruments: ParInstruments) -> Tensor:
    """dz/dq from the implicit function theorem: -(dR/dz)^-1 dR/dq at the fitted curve."""
    d_zeros = torch.autograd.functional.jacobian(
        lambda z: instruments.residuals(z, curve.method), curve.zeros
    )
    d_quotes = torch.autograd.functional.jacobian(
        lambda q: instruments.residuals(curve.zeros, curve.method, q), instruments.quotes
    )
    return -torch.linalg.solve(d_zeros, d_quotes)


def quote_sensitivity(
    curve: ZeroCurve,
    instruments: ParInstruments,
    value: Callable[[ZeroCurve], Tensor],
    bump: float = 1e-4,
) -> Tensor:
    """Change in value(curve) for a bump of each input quote, with the curve refit.

    The default bump is 1bp, so for a price function the result is the key-rate DV01 vector.
    For a vector-valued function, the result has shape (len(value), len(quotes)).
    """
    d_value = torch.autograd.functional.jacobian(
        lambda z: value(curve.with_zeros(z)), curve.zeros
    )
    return d_value @ zero_quote_jacobian(curve, instruments) * bump


def forward_roughness(curve: ZeroCurve, t_max: float, points: int = 3000) -> float:
    """Integral of the squared forward-curve slope, (f'(t))^2, over (0, t_max]."""
    grid = torch.linspace(t_max / points, t_max, points, dtype=DTYPE)
    forwards = curve.forward_rate(grid).detach()
    slope = torch.diff(forwards) / torch.diff(grid)
    return float((slope**2 * torch.diff(grid)).sum())


# U.S. Treasury par yield curve -----------------------------------------------

TREASURY_TENORS: dict[str, float] = {
    "1 Mo": 1 / 12, "1.5 Month": 1.5 / 12, "2 Mo": 2 / 12, "3 Mo": 3 / 12, "4 Mo": 4 / 12,
    "6 Mo": 0.5, "1 Yr": 1.0, "2 Yr": 2.0, "3 Yr": 3.0, "5 Yr": 5.0, "7 Yr": 7.0,
    "10 Yr": 10.0, "20 Yr": 20.0, "30 Yr": 30.0,
}


def treasury_instruments(par_yields_row: Mapping[str, float]) -> ParInstruments:
    """Par instruments from one row of the Treasury par yield table (percent quotes).

    Missing tenors are skipped. The Treasury curve is a constant-maturity curve, so the
    maturities are year fractions and not calendar dates.
    """
    pairs = [
        (years, float(par_yields_row[label]) / 100.0)
        for label, years in TREASURY_TENORS.items()
        if label in par_yields_row and not math.isnan(float(par_yields_row[label]))
    ]
    pairs.sort()
    return ParInstruments.from_par_yields([p[0] for p in pairs], [p[1] for p in pairs])
