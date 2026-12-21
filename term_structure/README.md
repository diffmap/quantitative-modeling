# Term structure

_yield curves, curve dynamics, hedging, and short-rate models._

---

## Scope

This subject builds the discount curve from market quotes, describes its movements, forecasts its factors, and uses short-rate models for rate derivatives. 

```mermaid
flowchart LR
    accTitle: Term Structure Workflow
    accDescr: Treasury quotes feed curve construction, factor analysis, forecasting, hedging, and short-rate option models.
    quotes[ Treasury quotes] --> curve[ Discount and yield curve]
    curve --> forecast[ Nelson-Siegel forecasts]
    curve --> pca[ PCA and hedging]
    curve --> rates[ Short-rate models]
    forecast --> decisions[ Fixed-income decisions]
    pca --> decisions
    rates --> decisions
```

## Projects

| Project | Core question |
|---|---|
| [Curve construction](curve_construction/) | How does interpolation change forwards and key-rate risk? |
| [Yield forecasting](yield_forecasting/) | Do Nelson-Siegel and state-space factors beat a random walk? |
| [PCA and hedging](curve_pca_hedging/) | Which curve factors and hedge rules reduce out-of-sample risk? |
| [Short-rate models](short_rate_models/) | How do Vasicek, CIR, Hull–White, Black–Karasinski, and G2++ price rate options? |

Term-premium decomposition and SOFR volatility modeling are not started.
