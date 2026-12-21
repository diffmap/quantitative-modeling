# Nelson–Siegel curves and yield forecasting

_MFE project: reduce the yield curve to factors and test forecasts against a random walk._

---

## Key question

Can a three- or four-factor curve model forecast future yields better than the no-change benchmark?

## Method map

```mermaid
flowchart LR
    accTitle: Yield Forecasting Workflow
    accDescr: Curve observations are represented by Nelson-Siegel or Svensson factors, then forecast with dynamic models and tested out of sample.
    yields[ Monthly yield curves] --> factors[ Nelson-Siegel or Svensson factors]
    factors --> two_step[ AR and VAR two-step forecasts]
    factors --> state_space[ Kalman state-space forecast]
    two_step --> compare[ Diebold-Mariano comparison]
    state_space --> compare
    compare --> benchmark[ Random-walk benchmark]
```

![Relative forecast error](figures/portfolio_figure.png)

*Figure 1: Representative relative-RMSE result from the report.*

## Key findings

Nelson–Siegel uses level, slope, and curvature. Svensson adds a second curvature term. The analysis compares two-step AR/VAR forecasts with a state-space model that estimates hidden factors by Kalman filtering and maximum likelihood. The evaluation uses month-end curves from 1994–2024 and a Diebold–Mariano test.

## Implementation

- nelson_siegel_curves.py: Nelson–Siegel, Svensson, and monthly curve fits
- factor_dynamics.py: Random walk, AR(1), VAR(1), and state-space models
- forecast_evaluation.py: Rolling evaluation, RMSE, and Diebold–Mariano tests
- report.pdf: Full forecasting analysis

Run the tests with python -m pytest term_structure/yield_forecasting.
