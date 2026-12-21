"""Today's zero curve from the Federal Reserve GSW (Gurkaynak, Sack, and Wright) Svensson parameters.

    zero(t)    = b0 + b1 L1(t) + b2 (L1(t) - e^{-t/tau1}) + b3 (L2(t) - e^{-t/tau2}),  Lk(t) = (1 - e^{-t/tauk}) / (t/tauk)
    forward(t) = b0 + b1 e^{-t/tau1} + b2 (t/tau1) e^{-t/tau1} + b3 (t/tau2) e^{-t/tau2}

GSW publishes the parameters in percent, for continuously compounded rates. The curve is smooth and has
analytic forwards, which the Hull-White and G2++ fits to the initial curve need.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from term_structure.curve_construction.method_comparison import load_gsw


@dataclass(frozen=True)
class SvenssonCurve:
    b0: float
    b1: float
    b2: float
    b3: float
    tau1: float
    tau2: float

    @classmethod
    def from_gsw(cls, date: str) -> SvenssonCurve:
        row = load_gsw().loc[date]
        return cls(*(row[c] / 100 for c in ("BETA0", "BETA1", "BETA2", "BETA3")), row.TAU1, row.TAU2)

    def zero_rate(self, t) -> np.ndarray:
        t = np.maximum(np.asarray(t, dtype=float), 1e-10)
        e1, e2 = np.exp(-t / self.tau1), np.exp(-t / self.tau2)
        l1, l2 = (1 - e1) / (t / self.tau1), (1 - e2) / (t / self.tau2)
        return self.b0 + self.b1 * l1 + self.b2 * (l1 - e1) + self.b3 * (l2 - e2)

    def forward_rate(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        e1, e2 = np.exp(-t / self.tau1), np.exp(-t / self.tau2)
        return self.b0 + self.b1 * e1 + self.b2 * (t / self.tau1) * e1 + self.b3 * (t / self.tau2) * e2

    def discount(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero_rate(t) * t)

    def par_swap_rate(self, start: float, end: float, frequency: int = 1) -> float:
        """Forward par rate of a swap with fixed payments every 1/frequency years from start to end."""
        payments = np.arange(start + 1 / frequency, end + 1e-9, 1 / frequency)
        annuity = float(np.sum(self.discount(payments))) / frequency
        return float((self.discount(start) - self.discount(end)) / annuity)
