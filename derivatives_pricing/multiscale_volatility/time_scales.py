"""Volatility time scales: simulated mean-reverting volatility and estimators of the time scale from returns
(Fouque et al. 2011, chapter 3).

Simulation (sections 3.1-3.4). Time is in years. kappa is the rate of mean reversion, so 1/kappa is the
time scale.
    two-state Markov chain (3.3.1)  sigma jumps between 2 values; each state lasts Exp(kappa) on average
    jump process (3.3.2)            at the times of a Poisson process with rate kappa, sigma takes a new
                                    value from its invariant distribution
    OU (3.3.3)                      dY = kappa (m - Y) dt + nu sqrt(2 kappa) dW, sigma = f(Y), Y ~ N(m, nu^2)
    CIR (3.3.4)                     see term_structure.short_rate_models.affine_one_factor.CIR
    returns (3.38)                  D_n = sigma_n eps_n, with corr(eps, OU noise) = rho

Estimation from intraday prices (section 3.5). X_n are 5-minute averaged prices.
    normalized fluctuations (3.39)  D_n = 2 (X_n - X_{n-1}) / (sqrt(dt) (X_n + X_{n-1})), same day only
    log fluctuations (3.43)         F_n = log |D_n| = log sigma_n + log |eps_n|
    variogram (3.44)-(3.45)         V_j = mean (F_{n+j} - F_n)^2  ~  2 gamma^2 + 2 nu^2 (1 - e^{-kappa j dt})
    day effect (3.47)               D_n = f(Y_n) g_n eps_n; g is the root mean square of D at each time of day
    spectrum (section 3.5.5)        periodogram of F ~ c + d kappa / (kappa^2 + omega^2) (Lorentzian)

The book normalizes the Lorentzian with the noise variance gamma^2 and nu^2. Here c and d are free, because
the periodogram scale depends on the FFT convention. Only kappa is compared with the variogram estimate.
The Lorentzian kappa is fitted by Whittle maximum likelihood. On 8 simulated years of 5-minute data
with a true time scale of 5 days, the Whittle estimates are 3.9 to 7.6 days and the variogram estimates
are 2.5 to 15.9 days. The variogram fit uses lags up to 5 days only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize

BARS_PER_DAY = 78  # 5-minute bars from 9:30 to 16:00
TRADING_DAYS = 252
FIVE_MINUTES = 1.0 / (TRADING_DAYS * BARS_PER_DAY)


def simulate_ou(kappa: float, m: float, nu: float, dt: float, steps: int, rng: np.random.Generator,
                y0: float | None = None, noise: np.ndarray | None = None) -> np.ndarray:
    """Exact OU path with invariant distribution N(m, nu^2). noise, if given, is the standard normal sequence."""
    decay = np.exp(-kappa * dt)
    step_std = nu * np.sqrt(1 - decay**2)
    noise = rng.standard_normal(steps) if noise is None else noise
    y = np.empty(steps + 1)
    y[0] = m if y0 is None else y0
    for n in range(steps):
        y[n + 1] = m + (y[n] - m) * decay + step_std * noise[n]
    return y


def simulate_markov_chain(kappa: float, levels: tuple[float, float], dt: float, steps: int,
                          rng: np.random.Generator) -> np.ndarray:
    """Symmetric two-state chain: the probability of a switch in one step is 1 - e^{-kappa dt}."""
    switches = rng.random(steps) < 1 - np.exp(-kappa * dt)
    state = np.concatenate([[rng.integers(2)], switches]).cumsum() % 2
    return np.asarray(levels)[state]


def simulate_jump(kappa: float, sample, dt: float, steps: int, rng: np.random.Generator) -> np.ndarray:
    """sample(rng, n) draws n values from the invariant distribution of sigma."""
    jumps = np.concatenate([[True], rng.random(steps) < 1 - np.exp(-kappa * dt)])
    values = sample(rng, int(jumps.sum()))
    return values[jumps.cumsum() - 1]


def correlated_returns(volatility: np.ndarray, rng: np.random.Generator, rho: float = 0.0,
                       vol_noise: np.ndarray | None = None) -> np.ndarray:
    """D_n = sigma_n eps_n (3.38). With vol_noise, eps_n = rho vol_noise_n + sqrt(1 - rho^2) eta_n."""
    eta = rng.standard_normal(volatility.size)
    if vol_noise is not None:
        eta = rho * vol_noise[: volatility.size] + np.sqrt(1 - rho**2) * eta
    return volatility * eta


def five_minute_prices(minute_prices: pd.DataFrame, max_jump: float = 0.01) -> pd.Series:
    """Average of the 1-minute prices in each 5-minute bar. The input has the columns timestamp and
    underlying_price. The silver SPY file has bad prints: on Saturday 2019-02-02 the price is half the
    true level, and in March 2020 single prints are 1% to 6% away from their neighbours. The function
    keeps weekdays only and drops prints that differ by more than max_jump from the median of the
    11 prints around them."""
    series = minute_prices.set_index("timestamp").underlying_price
    series = series[series.index.day_of_week < 5]
    median = series.rolling(11, center=True, min_periods=3).median()
    series = series[(series / median - 1).abs() <= max_jump]
    bars = series.resample("5min", label="left", closed="left").mean().dropna()
    return bars.between_time("09:30", "15:55")


def normalized_fluctuations(prices: pd.Series, dt: float = FIVE_MINUTES) -> pd.Series:
    """D_n of (3.39). The first bar of each day has no D_n, so the overnight change is not used."""
    x = prices.to_numpy()
    d = 2 * np.diff(x) / (np.sqrt(dt) * (x[1:] + x[:-1]))
    same_day = prices.index[1:].normalize() == prices.index[:-1].normalize()
    return pd.Series(d[same_day], index=prices.index[1:][same_day])


def intraday_profile(fluctuations: pd.Series) -> pd.Series:
    """g at each time of day: the root mean square of D_n at that time, divided by its overall mean."""
    rms = (fluctuations**2).groupby(fluctuations.index.time).mean() ** 0.5
    return rms / rms.mean()


def log_fluctuations(fluctuations: pd.Series, profile: pd.Series | None = None,
                     floor_quantile: float = 0.01) -> np.ndarray:
    """F_n = log |D_n / g_n|. A zero price change gives log 0, so |D| has a floor at a small quantile
    (the book also regularizes this step)."""
    d = fluctuations.to_numpy()
    if profile is not None:
        d = d / profile.reindex(fluctuations.index.time).to_numpy()
    magnitude = np.abs(d)
    return np.log(np.maximum(magnitude, np.quantile(magnitude[magnitude > 0], floor_quantile)))


def variogram(f: np.ndarray, max_lag: int) -> np.ndarray:
    """V_j for j = 1 .. max_lag (3.44)."""
    return np.array([np.mean((f[j:] - f[:-j]) ** 2) for j in range(1, max_lag + 1)])


@dataclass(frozen=True)
class TimeScaleFit:
    kappa: float  # per year
    noise: float  # 2 gamma^2 for the variogram, c for the spectrum
    amplitude: float  # 2 nu^2 for the variogram, d for the spectrum

    @property
    def days(self) -> float:
        return TRADING_DAYS / self.kappa


def variogram_model(lag_years, noise, amplitude, kappa):
    return noise + amplitude * (1 - np.exp(-kappa * lag_years))


def fit_variogram(values: np.ndarray, dt: float = FIVE_MINUTES) -> TimeScaleFit:
    lags = dt * np.arange(1, values.size + 1)
    start = (values[0], values[-1] - values[0], 1.0 / lags[values.size // 4])
    params, _ = curve_fit(variogram_model, lags, values, p0=start, bounds=([0, 0, 1e-3], [np.inf, np.inf, 1e6]))
    return TimeScaleFit(params[2], params[0], params[1])


def periodogram(f: np.ndarray, dt: float = FIVE_MINUTES) -> tuple[np.ndarray, np.ndarray]:
    """Angular frequencies (per year) and the periodogram |FFT|^2 dt / N of the demeaned series."""
    centered = f - f.mean()
    power = np.abs(np.fft.rfft(centered)) ** 2 * dt / f.size
    omega = 2 * np.pi * np.fft.rfftfreq(f.size, dt)
    return omega[1:], power[1:]


def lorentzian(omega, noise, amplitude, kappa):
    return noise + amplitude * kappa / (kappa**2 + omega**2)


def fit_lorentzian(omega: np.ndarray, power: np.ndarray, max_omega: float) -> TimeScaleFit:
    """Whittle maximum likelihood on the raw periodogram below max_omega. Each ordinate I(omega) is about
    exponential with mean S(omega), so the fit minimizes sum(log S + I / S). A least-squares fit to
    binned averages is not reliable: one year of 5-minute data has few ordinates below omega = kappa."""
    keep = omega <= max_omega
    w, ordinate = omega[keep], power[keep]
    floor = float(np.mean(power[omega > max_omega])) if np.any(omega > max_omega) else float(ordinate[-1])

    def negative_log_likelihood(x):
        spectrum = lorentzian(w, *np.exp(x))
        return float(np.sum(np.log(spectrum) + ordinate / spectrum))

    best = None
    for kappa in np.geomspace(w.min(), w.max() / 4, 12):
        start = np.log([floor, max(float(ordinate[w <= kappa].mean()) - floor, floor) * kappa, kappa])
        fit = minimize(negative_log_likelihood, start, method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        if best is None or fit.fun < best.fun:
            best = fit
    noise, amplitude, kappa = np.exp(best.x)
    return TimeScaleFit(kappa, noise, amplitude)
