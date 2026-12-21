# Derivatives pricing

_market-implied volatility, exotic payoffs, and stochastic volatility._

---

## Scope

SPY option quotes provide the input. The projects build an arbitrage-aware volatility surface, calibrate stochastic volatility, and price contracts that the market does not quote. 

```mermaid
flowchart LR
    accTitle: Derivatives Pricing Workflow
    accDescr: Option quotes feed a volatility surface, calibrated models, and exotic option prices.
    quotes[ SPY option quotes] --> surface[ Volatility surface]
    surface --> local[ Local volatility]
    surface --> heston[ Heston calibration]
    local --> exotics[ Exotic prices]
    heston --> exotics
    heston --> multiscale[ Multiscale corrections]
```

## Projects

| Project | Core question | Evidence |
|---|---|---|
| [Volatility surface](volatility_surface/) | How do SVI, SSVI, Dupire local volatility, and Heston fit market smiles? | Arbitrage checks and calibration plots |
| [Exotic options](exotic_options/) | How do monitoring, path dependence, and model choice change exotic prices? | Barrier model-risk figure |
| [Multiscale stochastic volatility](multiscale_volatility/) | How do fast and slow volatility factors explain skew and price corrections? | SPY fit and time-scale figures | The projects separate **market fit** from **model risk**. The volatility-surface analysis fits quoted vanilla options. The exotic-option and multiscale-volatility analyses test the consequences for unquoted contracts.
