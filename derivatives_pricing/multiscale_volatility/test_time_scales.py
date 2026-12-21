import numpy as np
import pandas as pd
import pytest

from derivatives_pricing.multiscale_volatility import time_scales as ts


def test_ou_path_has_the_invariant_mean_and_variance():
    y = ts.simulate_ou(kappa=50.0, m=-1.5, nu=0.4, dt=1 / 252, steps=200_000, rng=np.random.default_rng(0))

    assert y.mean() == pytest.approx(-1.5, abs=0.01)
    assert y.std() == pytest.approx(0.4, rel=0.02)


def test_markov_chain_switches_at_rate_kappa():
    dt, steps = 1e-3, 400_000
    path = ts.simulate_markov_chain(kappa=20.0, levels=(0.1, 0.3), dt=dt, steps=steps, rng=np.random.default_rng(0))

    switches_per_year = np.count_nonzero(np.diff(path)) / (steps * dt)

    assert set(np.unique(path)) == {0.1, 0.3}
    assert switches_per_year == pytest.approx(20.0, rel=0.05)


def simulated_log_fluctuations(days: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = ts.simulate_ou(ts.TRADING_DAYS / days, np.log(0.15), 0.5, ts.FIVE_MINUTES, ts.TRADING_DAYS * ts.BARS_PER_DAY - 1, rng)
    return np.log(np.abs(ts.correlated_returns(np.exp(y), rng)))


def test_variogram_and_spectrum_recover_a_time_scale_of_one_and_a_half_days():
    estimates = []
    for seed in range(4):
        f = simulated_log_fluctuations(1.5, seed)
        omega, power = ts.periodogram(f)
        estimates.append((ts.fit_variogram(ts.variogram(f, 5 * ts.BARS_PER_DAY)).days,
                          ts.fit_lorentzian(omega, power, 2 * np.pi * ts.TRADING_DAYS * 20).days))

    variogram_days, spectrum_days = np.median(estimates, axis=0)
    assert variogram_days == pytest.approx(1.5, rel=0.3)
    assert spectrum_days == pytest.approx(1.5, rel=0.3)


def test_five_minute_prices_drop_weekends_and_isolated_bad_prints():
    times = pd.date_range("2019-02-01 09:30", "2019-02-01 15:59", freq="1min")
    weekday = pd.DataFrame({"timestamp": times, "underlying_price": 270.0})
    weekday.loc[100, "underlying_price"] = 290.0
    saturday = pd.DataFrame({"timestamp": times + pd.Timedelta(days=1), "underlying_price": 135.0})

    bars = ts.five_minute_prices(pd.concat([weekday, saturday], ignore_index=True))

    assert bars.index.normalize().unique().tolist() == [pd.Timestamp("2019-02-01")]
    np.testing.assert_allclose(bars.to_numpy(), 270.0)
    assert len(bars) == ts.BARS_PER_DAY
