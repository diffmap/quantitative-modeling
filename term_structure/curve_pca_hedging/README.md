# Yield-curve PCA and hedging

_MFE project: identify curve factors and test 5Y hedges with only information available at the hedge date._

---

## Key question

Are level, slope, and curvature stable enough to support a low-dimensional hedge?

## Method map

```mermaid
flowchart LR
    accTitle: Yield Curve PCA Workflow
    accDescr: Yield changes feed principal components, regime comparisons, and out-of-sample hedge rules for a five-year position.
    changes[ Yield changes] --> pca[ Level, slope, and curvature]
    pca --> regimes[ Rolling and regime PCA]
    pca --> hedge[ 5Y hedge with 2Y and 10Y]
    hedge --> residual[ Out-of-sample residual risk]
```

![Out-of-sample hedge residuals](figures/portfolio_figure.png)

*Figure 1: Representative hedge-risk result from the report.*

## Key findings

PCA compresses correlated yield changes into a small set of movements. The analysis tests whether those movements change across central-bank regimes. It compares fixed amounts, interpolation weights, regression, and PCA hedge rules using only past data.

## Implementation

- yield_pca.py: Fixed-sign PCA, rolling PCA, and loading-angle comparisons
- hedge_ratios.py: Six hedge rules and the out-of-sample test
- report.pdf: Full factor and hedge analysis

Run the tests with python -m pytest term_structure/curve_pca_hedging.
