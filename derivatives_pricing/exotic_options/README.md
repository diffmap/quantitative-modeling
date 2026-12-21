# Exotic options

_MFE project: price path-dependent options and measure model risk across Black–Scholes, local volatility, and Heston._

---

## Key question

How much do discrete monitoring and the volatility model change prices for barrier, Asian, and lookback options?

## Method map

```mermaid
flowchart LR
    accTitle: Exotic Pricing Workflow
    accDescr: Market-implied volatility feeds three pricing models and path-dependent payoff estimators.
    surface[ volatility surface] --> models[ BS, local vol, and Heston]
    models --> paths[ Simulated paths]
    paths --> barrier[ Barrier payoff]
    paths --> asian[ Asian payoff]
    paths --> lookback[ Lookback payoff]
    barrier --> risk[ Model-risk comparison]
    asian --> risk
    lookback --> risk
```

![Barrier model-risk comparison](figures/portfolio_figure.png)

*Figure 1: Representative barrier model-risk result from the report.*

## Key findings

The Broadie–Glasserman–Kou continuity correction reduces discrete-monitoring error for barrier and lookback contracts. The Turnbull–Wakeman approximation and geometric control variate provide Asian-option checks. Models agree on the vanilla call because they share the same surface, but they disagree on exotics because they evolve the future smile differently.

## Implementation

- analytic.py: Barrier, lookback, continuity-correction, and Turnbull–Wakeman formulas
- simulation.py: Black–Scholes, local-volatility, and full-truncation Heston paths
- report.pdf: Full price and model-risk analysis

Run the tests with python -m pytest derivatives_pricing/exotic_options.
