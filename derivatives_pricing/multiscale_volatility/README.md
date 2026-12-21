# Multiscale stochastic volatility

_MFE project: use fast and slow volatility factors to explain SPY skew and first-order option corrections._

---

## Key question

Can a two-factor perturbation model reduce a high-dimensional stochastic-volatility calibration to four group parameters?

## Method map

```mermaid
flowchart LR
    accTitle: Multiscale Volatility Workflow
    accDescr: Fast and slow volatility factors produce perturbation prices, time-scale estimates, and SPY skew calibrations.
    factors[ Fast and slow factors] --> theory[ Perturbation expansion]
    theory --> groups[ Four group parameters]
    groups --> prices[ European and exotic prices]
    returns[ SPY returns] --> scales[ Variogram and spectrum]
    quotes[ SPY option quotes] --> fit[ Skew calibration]
    scales --> fit
    groups --> fit
```

![Two-factor skew calibration](figures/portfolio_figure.png)

*Figure 1: Representative calibrated-fit result from the report.*

## Key findings

The first-order error follows the predicted O(epsilon + delta) scaling in fast and slow regimes. On 2025-08-15, the fast-only, slow-only, and two-step fits have errors of 4.46, 2.84, and 2.02 volatility points. The two-step fit uses 140 out-of-the-money quotes across seven expiries. The time-scale estimates place SPY volatility near one to two trading days after the day effect is removed. The first-order price works best near the money because its correction is linear in Vega.

## Implementation

- perturbation.py: Group parameters, first-order prices, implied-volatility formula, and Heston limits
- skew_calibration.py: Fast-only, slow-only, and two-step fits
- time_scales.py: Variogram, day-effect, spectrum, and process simulation
- exotics.py: Binary, barrier, Asian, and American corrections
- report.pdf: Full theory checks and limitations

Run the tests with python -m pytest derivatives_pricing/multiscale_volatility.
