# Market risk: VaR and expected shortfall

_MFE project: compare market-risk forecasts, FRTB expected shortfall, and nonlinear option risk._

---

## Key question

When do historical, filtered, parametric, delta-gamma, and full-revaluation methods produce materially different risk measures?

## Method map

```mermaid
flowchart LR
    accTitle: Market Risk Measurement Workflow
    accDescr: Portfolio and option data feed VaR, expected shortfall, regulatory adjustments, and nonlinear option-risk tests.
    data[ ETF and option data] --> var[ Historical, filtered, and EWMA VaR]
    data --> option[ Short straddle P&L]
    var --> backtest[ Kupiec, Christoffersen, traffic light, and ES tests]
    var --> frtb[ FRTB liquidity horizons]
    option --> nonlinear[ Delta-normal, delta-gamma, and revaluation]
```

![Option P&L risk comparison](figures/portfolio_figure.png)

*Figure 1: Representative option-risk result from the report.*

## Key findings

The portfolio study forecasts daily risk for five ETFs from 2009–2026. It applies Kupiec, Christoffersen, and Basel traffic-light VaR checks. It reports the ES exceedance ratio as a descriptive comparison. FRTB ES uses 10–120-day liquidity horizons. The short at-the-money straddle shows where delta-normal VaR misses curvature and where full revaluation matters.

## Implementation

- var_models.py: EWMA volatility, rolling VaR, and ES
- backtests.py: Coverage, independence, and traffic-light tests, plus the ES exceedance ratio
- frtb.py: FRTB liquidity-horizon cascade
- delta_gamma.py: Exact delta-gamma cumulants, Cornish–Fisher, and Monte Carlo VaR
- report.pdf: Full risk-measurement analysis

Run the tests with python -m pytest risk_measurement/market_risk_var.
