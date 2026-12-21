"""SVI and SSVI parameterizations of the implied total variance w(k) = iv^2 T, with k = ln(K / F).

Raw SVI (Gatheral, 2004), one expiry:
    w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))

SSVI (Gatheral and Jacquier, 2014), all expiries at once:
    w(k, theta) = theta / 2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
    phi(theta)  = eta / (theta^gamma (1 + theta)^(1 - gamma))     (power law)
theta_t is the at-the-money total variance of expiry t.

Static arbitrage:
  * Butterfly (negative density) on one expiry: g(k) < 0 somewhere, with
        g(k) = (1 - k w' / (2 w))^2 - w'^2 / 4 (1 / w + 1 / 4) + w'' / 2.
  * Calendar (a longer option is cheaper) between expiries: w(k, T1) > w(k, T2) for some k and T1 < T2.
Raw SVI fits each expiry alone, so it can break both. SSVI with eta (1 + |rho|) <= 2, 0 < gamma <= 1/2,
and theta_t increasing has neither (Gatheral and Jacquier, 2014, Corollary 4.1 and Theorem 4.1). The fit
enforces these conditions through its parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm


def butterfly_g(w: np.ndarray, dw: np.ndarray, d2w: np.ndarray, k: np.ndarray) -> np.ndarray:
    return (1 - k * dw / (2 * w)) ** 2 - dw**2 / 4 * (1 / w + 0.25) + d2w / 2


@dataclass(frozen=True)
class RawSVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        d = np.asarray(k) - self.m
        return self.a + self.b * (self.rho * d + np.sqrt(d**2 + self.sigma**2))

    def dw(self, k):
        d = np.asarray(k) - self.m
        return self.b * (self.rho + d / np.sqrt(d**2 + self.sigma**2))

    def d2w(self, k):
        d = np.asarray(k) - self.m
        return self.b * self.sigma**2 / (d**2 + self.sigma**2) ** 1.5

    def g(self, k):
        k = np.asarray(k, dtype=float)
        return butterfly_g(self.w(k), self.dw(k), self.d2w(k), k)


CHECK_GRID = np.linspace(-1.5, 1.5, 301)  # log-moneyness grid for the arbitrage checks and penalties
PENALTY = 100.0
MARGIN = 1e-3  # the penalties target g >= MARGIN and w >= w_below + MARGIN * T / 100


def fit_raw_svi(k: np.ndarray, iv: np.ndarray, maturity: float, seed: int = 0, start: RawSVI | None = None,
                below: RawSVI | None = None, penalize: bool = False) -> RawSVI:
    """Least squares on the implied volatility.

    Without `start`, the fit tries 20 random starts. With `start`, it also tries that start. The parameter
    a is written as c - b sigma sqrt(1 - rho^2) with c >= 0, so the total variance is never negative.
    With `penalize`, extra residuals PENALTY * max(0, MARGIN - g(k)) and a similar calendar term
    on CHECK_GRID push the fit away from butterfly arbitrage and from calendar arbitrage against the
    shorter slice `below` (Gatheral and Jacquier, 2014, section 5)."""
    rng = np.random.default_rng(seed)
    w_max = float(np.max(iv**2 * maturity))
    floor = below.w(CHECK_GRID) if below is not None else None

    def unpack(x):
        c, b, rho, m, sigma = x
        return RawSVI(c - b * sigma * np.sqrt(1 - rho**2), b, rho, m, sigma)

    def residuals(x):
        model = unpack(x)
        fit_error = np.sqrt(np.maximum(model.w(k), 1e-12) / maturity) - iv
        if not penalize:
            return fit_error
        butterfly = PENALTY * np.maximum(MARGIN - model.g(CHECK_GRID), 0.0)
        calendar = (PENALTY * np.maximum(floor + MARGIN * maturity / 100 - model.w(CHECK_GRID), 0.0) / maturity
                    if floor is not None else [])
        return np.concatenate([fit_error, butterfly, calendar])

    lower = np.array([0.0, 1e-6, -0.999, 2 * min(k.min(), -0.05), 1e-4])
    upper = np.array([max(w_max, 1e-4), 4.0 / maturity, 0.999, 2 * max(k.max(), 0.05), 2.0])
    starts = []
    if start is not None:
        starts.append([start.a + start.b * start.sigma * np.sqrt(1 - start.rho**2), start.b, start.rho, start.m,
                       start.sigma])
    for _ in range(20 if start is None else 5):
        starts.append([rng.uniform(0, w_max / 2), rng.uniform(0.01, 1.0) * min(1.0, 1 / maturity),
                       rng.uniform(-0.9, 0.2), rng.uniform(k.min() / 2, max(k.max(), 0.05) / 2), rng.uniform(0.01, 0.5)])
    best = None
    for x0 in starts:
        fit = least_squares(residuals, np.clip(x0, lower + 1e-9, upper - 1e-9), bounds=(lower, upper), x_scale="jac")
        if best is None or fit.cost < best.cost:
            best = fit
    return unpack(best.x)


@dataclass(frozen=True)
class SSVI:
    rho: float
    eta: float
    gamma: float
    maturities: np.ndarray  # the quoted expiries, increasing
    thetas: np.ndarray  # at-the-money total variance at each expiry, increasing

    def phi(self, theta):
        return self.eta / (theta**self.gamma * (1 + theta) ** (1 - self.gamma))

    def theta(self, maturity):
        """Linear in T through (0, 0) and the quoted points, extended with the last slope."""
        t = np.concatenate([[0.0], self.maturities])
        th = np.concatenate([[0.0], self.thetas])
        maturity = np.asarray(maturity, dtype=float)
        slope_end = (th[-1] - th[-2]) / (t[-1] - t[-2])
        return np.where(maturity <= t[-1], np.interp(maturity, t, th), th[-1] + slope_end * (maturity - t[-1]))

    def theta_slope(self, maturity):
        t = np.concatenate([[0.0], self.maturities])
        th = np.concatenate([[0.0], self.thetas])
        slopes = np.diff(th) / np.diff(t)
        index = np.clip(np.searchsorted(t, np.asarray(maturity, dtype=float), side="left") - 1, 0, slopes.size - 1)
        return slopes[index]

    def w_theta(self, k, theta):
        p = self.phi(theta) * np.asarray(k)
        return theta / 2 * (1 + self.rho * p + np.sqrt((p + self.rho) ** 2 + 1 - self.rho**2))

    def w(self, k, maturity):
        return self.w_theta(k, self.theta(maturity))

    def slice(self, maturity: float) -> RawSVI:
        """The SSVI slice at one expiry is a raw SVI (Gatheral and Jacquier, 2014, Lemma 3.1)."""
        theta = float(self.theta(maturity))
        phi = float(self.phi(theta))
        root = np.sqrt(1 - self.rho**2)
        return RawSVI(theta / 2 * (1 - self.rho**2), theta * phi / 2, self.rho, -self.rho / phi, root / phi)

    def dw(self, k, maturity, h: float = 1e-4):
        return (self.w(np.asarray(k) + h, maturity) - self.w(np.asarray(k) - h, maturity)) / (2 * h)

    def d2w(self, k, maturity, h: float = 1e-4):
        k = np.asarray(k)
        return (self.w(k + h, maturity) - 2 * self.w(k, maturity) + self.w(k - h, maturity)) / h**2

    def dw_dt(self, k, maturity, h: float = 1e-6):
        theta = self.theta(maturity)
        dw_dtheta = (self.w_theta(k, theta + h) - self.w_theta(k, theta - h)) / (2 * h)
        return dw_dtheta * self.theta_slope(maturity)

    def g(self, k, maturity):
        k = np.asarray(k, dtype=float)
        return butterfly_g(self.w(k, maturity), self.dw(k, maturity), self.d2w(k, maturity), k)

    def local_variance(self, y, maturity):
        """Dupire local variance at log-moneyness y = ln(K / F_T) and time T (Gatheral, 2006, eq. 1.10).
        The denominator is the butterfly function g, so it is positive on an arbitrage-free surface."""
        return self.dw_dt(y, maturity) / self.g(y, maturity)


def fit_ssvi(slices: pd.DataFrame) -> SSVI:
    """Fit (rho, eta, gamma) and one theta per expiry to all quotes, by least squares on the implied vol.
    eta = 2 u / (1 + |rho|) with 0 < u < 1, and theta_i = theta_{i-1} + exp(z_i), so the no-arbitrage
    conditions hold for every parameter value."""
    groups = [g for _, g in slices.groupby("maturity")]
    maturities = np.array([g.maturity.iloc[0] for g in groups])
    atm = np.array([np.interp(0.0, g.k, g.w) for g in groups])
    atm = np.maximum.accumulate(atm)
    increments = np.log(np.maximum(np.diff(np.concatenate([[0.0], atm])), 1e-6))
    k = slices.k.to_numpy()
    index = np.searchsorted(maturities, slices.maturity.to_numpy())
    t = slices.maturity.to_numpy()

    def unpack(x):
        rho, u, gamma = x[:3]
        return SSVI(rho, 2 * u / (1 + abs(rho)), gamma, maturities, np.cumsum(np.exp(x[3:])))

    def residuals(x):
        model = unpack(x)
        return np.sqrt(model.w_theta(k, model.thetas[index]) / t) - slices.iv.to_numpy()

    start = np.concatenate([[-0.7, 0.5, 0.3], increments])
    lower = np.concatenate([[-0.999, 1e-4, 1e-3], np.full(increments.size, -20.0)])
    upper = np.concatenate([[0.999, 1.0, 0.5], np.full(increments.size, 2.0)])
    fit = least_squares(residuals, start, bounds=(lower, upper), x_scale="jac")
    return unpack(fit.x)


def normalized_call(k, w):
    """Undiscounted call price divided by the forward, for strike e^k F and total variance w (Black, 1976)."""
    root = np.sqrt(w)
    d1 = -k / root + root / 2
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - root)


def normalized_density(k, w, g):
    """d^2 c / dx^2 at x = K / F = e^k: the risk-neutral density of S_T / F. It equals n(d2) g(k) / (x sqrt(w)),
    so it is positive exactly when the butterfly function g is positive."""
    root = np.sqrt(w)
    return norm.pdf(-k / root - root / 2) * g / (np.exp(k) * root)


def implied_total_variance(k, price, iterations: int = 80):
    """Invert normalized_call by bisection on sqrt(w) (vectorized)."""
    low, high = np.full(np.shape(price), 1e-8), np.full(np.shape(price), 4.0)
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        too_low = normalized_call(k, mid**2) < price
        low, high = np.where(too_low, mid, low), np.where(too_low, high, mid)
    return (0.5 * (low + high)) ** 2


@dataclass(frozen=True)
class SliceSurface:
    """Raw SVI slices joined as Gatheral and Jacquier (2014, section 5) suggest.

    Between 2 expiries, the forward-normalized call price is linear in T at fixed k:
        c(k, T) = alpha c_i(k) + (1 - alpha) c_{i+1}(k),  alpha = (T_{i+1} - T) / (T_{i+1} - T_i).
    A convex combination of 2 arbitrage-free slices has a positive density, and c grows with T when the
    slices have no calendar arbitrage. So the surface has no static arbitrage between the expiries either.
    Dupire's formula then reads sigma_loc^2(K, T) = 2 dc/dT / (x^2 d^2c/dx^2) with x = K / F_T.
    Before the first expiry, w(k, T) = w_1(k) T / T_1."""
    maturities: np.ndarray
    slices: tuple[RawSVI, ...]

    def _bracket(self, maturity: float):
        i = int(np.searchsorted(self.maturities, maturity, side="left"))
        i = min(max(i, 1), len(self.slices) - 1)
        t0, t1 = self.maturities[i - 1], self.maturities[i]
        return self.slices[i - 1], self.slices[i], (t1 - maturity) / (t1 - t0), t1 - t0

    def call(self, k, maturity: float):
        k = np.asarray(k, dtype=float)
        if maturity <= self.maturities[0]:
            return normalized_call(k, self.slices[0].w(k) * maturity / self.maturities[0])
        lower, upper, alpha, _ = self._bracket(maturity)
        return alpha * normalized_call(k, lower.w(k)) + (1 - alpha) * normalized_call(k, upper.w(k))

    def w(self, k, maturity: float):
        k = np.asarray(k, dtype=float)
        if maturity <= self.maturities[0]:
            return self.slices[0].w(k) * maturity / self.maturities[0]
        return implied_total_variance(k, self.call(k, maturity))

    def density(self, k, maturity: float):
        k = np.asarray(k, dtype=float)
        if maturity <= self.maturities[0]:
            first, scale = self.slices[0], maturity / self.maturities[0]
            w = first.w(k) * scale
            return normalized_density(k, w, butterfly_g(w, first.dw(k) * scale, first.d2w(k) * scale, k))
        lower, upper, alpha, _ = self._bracket(maturity)
        return (alpha * normalized_density(k, lower.w(k), lower.g(k))
                + (1 - alpha) * normalized_density(k, upper.w(k), upper.g(k)))

    def local_variance(self, k, maturity: float):
        k = np.asarray(k, dtype=float)
        if maturity <= self.maturities[0]:
            first, scale = self.slices[0], maturity / self.maturities[0]
            g = butterfly_g(first.w(k) * scale, first.dw(k) * scale, first.d2w(k) * scale, k)
            return first.w(k) / self.maturities[0] / g
        lower, upper, _, width = self._bracket(maturity)
        dc_dt = (normalized_call(k, upper.w(k)) - normalized_call(k, lower.w(k))) / width
        return 2 * dc_dt / (np.exp(2 * k) * self.density(k, maturity))


def fit_slices(slices: pd.DataFrame, penalize: bool, ssvi: SSVI | None = None) -> SliceSurface:
    """Fit one raw SVI per expiry, from the shortest to the longest. With `penalize`, each slice starts from
    the SSVI slice and carries the butterfly and calendar penalties against the slice before it."""
    fitted: list[RawSVI] = []
    maturities = []
    for maturity, g in slices.groupby("maturity"):
        start = ssvi.slice(maturity) if ssvi is not None else None
        below = fitted[-1] if (penalize and fitted) else None
        fitted.append(fit_raw_svi(g.k.to_numpy(), g.iv.to_numpy(), maturity, start=start, below=below,
                                  penalize=penalize))
        maturities.append(maturity)
    return SliceSurface(np.array(maturities), tuple(fitted))
