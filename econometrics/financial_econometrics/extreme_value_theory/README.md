# Extreme value theory

_MFE project: estimate SPY tail risk with block maxima, peaks over threshold, and conditional EVT._

---

## Key question

Does modeling the tail directly improve 99% and 99.9% VaR and expected shortfall?

## Method map

```mermaid
flowchart LR
    accTitle: Extreme Value Theory Workflow
    accDescr: SPY losses feed GEV, GPD, and conditional EVT fits, which produce tail risk forecasts and backtests.
    losses[ SPY daily losses] --> gev[ Block maxima and GEV]
    losses --> gpd[ Peaks over threshold and GPD]
    losses --> filter[ GARCH filter]
    filter --> conditional[ Conditional EVT]
    gev --> risk[ VaR and ES]
    gpd --> risk
    conditional --> risk
```

![Tail fit and threshold evidence](figures/portfolio_figure.png)

*Figure 1: Representative tail-fit result from the report.*

## Key findings

GEV models block maxima. GPD models excess losses above a threshold. Conditional EVT removes volatility clustering with a GARCH filter before fitting the GPD. The rolling backtest compares historical simulation, unconditional EVT, conditional EVT, and normal or Student-t GARCH quantiles.

## Implementation

- evt.py: GEV and GPD maximum likelihood, mean excess, Hill, VaR, and ES
- conditional.py: Rolling VaR and ES forecasts
- report.pdf: Full tail-risk analysis

Run the tests with python -m pytest econometrics/financial_econometrics/extreme_value_theory.
