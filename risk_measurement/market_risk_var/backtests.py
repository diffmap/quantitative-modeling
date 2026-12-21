"""VaR and ES backtests.

  * Kupiec (1995) proportion of failures: is the breach rate equal to p = 1 - q? LR_POF ~ chi2(1).
  * Christoffersen (1998) independence: does a breach today change the chance of a breach tomorrow? It compares the
    breach rates after a non-breach day (pi_01) and after a breach day (pi_11). LR_IND ~ chi2(1), and the
    conditional coverage test LR_CC = LR_POF + LR_IND ~ chi2(2).
  * Basel traffic light: the number of 99% VaR breaches in 250 days. Green 0-4, yellow 5-9, red 10 or more.
  * ES exceedance ratio: mean realized loss on VaR breach days divided by mean forecast ES on those days.
    A ratio above 1 means that average breach losses exceed the forecast ES. This descriptive ratio is not a test.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

def _log_bernoulli(count: int, total: int, p: float) -> float:
    """count ln p + (total - count) ln(1 - p), with 0 ln 0 = 0."""
    out = 0.0
    if count:
        out += count * np.log(p)
    if total - count:
        out += (total - count) * np.log(1 - p)
    return out


def kupiec(breaches: np.ndarray, p: float) -> tuple[float, float]:
    """LR statistic and p-value."""
    breaches = np.asarray(breaches, dtype=bool)
    total, count = breaches.size, int(breaches.sum())
    lr = -2 * (_log_bernoulli(count, total, p) - _log_bernoulli(count, total, count / total))
    return float(lr), float(chi2.sf(lr, 1))


def christoffersen(breaches: np.ndarray) -> tuple[float, float]:
    """Independence LR statistic and p-value."""
    b = np.asarray(breaches, dtype=bool)
    prev, curr = b[:-1], b[1:]
    n00, n01 = int(np.sum(~prev & ~curr)), int(np.sum(~prev & curr))
    n10, n11 = int(np.sum(prev & ~curr)), int(np.sum(prev & curr))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    restricted = _log_bernoulli(n01 + n11, n00 + n01 + n10 + n11, pi)
    unrestricted = _log_bernoulli(n01, n00 + n01, pi01) + _log_bernoulli(n11, n10 + n11, pi11)
    lr = -2 * (restricted - unrestricted)
    return float(lr), float(chi2.sf(lr, 1))


def conditional_coverage(breaches: np.ndarray, p: float) -> tuple[float, float]:
    lr = kupiec(breaches, p)[0] + christoffersen(breaches)[0]
    return float(lr), float(chi2.sf(lr, 2))


def traffic_light(breaches_in_250_days: int) -> str:
    if breaches_in_250_days <= 4:
        return "green"
    return "yellow" if breaches_in_250_days <= 9 else "red"


def es_exceedance_ratio(losses: np.ndarray, var: np.ndarray, es: np.ndarray) -> float:
    """Compare mean loss and mean ES forecast on days when the VaR forecast is breached."""
    losses, var, es = map(np.asarray, (losses, var, es))
    breach = losses > var
    if not np.any(breach):
        return float("nan")
    return float(losses[breach].mean() / es[breach].mean())
