# Curve construction

_MFE project: measure how interpolation choices change Treasury forwards, key-rate risk, and hedge locality._

---

## Key question

What does a curve builder choose when many curves reproduce the same market quotes?

## Method map

```mermaid
flowchart LR
    accTitle: Curve Construction Workflow
    accDescr: Treasury quotes feed interpolation and Newton fitting, followed by forward-rate and risk comparisons.
    quotes[ Treasury quotes] --> interp[ Four interpolation methods]
    interp --> fit[ Bond-price fit]
    fit --> forwards[ Forward rates]
    fit --> risk[ Key-rate DV01 and locality]
    risk --> recommendation[ Method recommendation]
```

![Curve locality comparison](figures/portfolio_figure.png)

*Figure 1: Representative locality result from the report.*

## Key findings

Interpolation is a model choice. It changes forward-rate shape, risk locality, hedge weights, and bump-size stability even when all 13 Treasury quotes reprice exactly. The analysis uses 2019–2024 data and PyTorch derivatives. It compares the fitted curve with the Federal Reserve GSW curve.

## Implementation

- curve_fitting.py: Four interpolation methods, bond pricing, Newton fitting, and risk
- method_comparison.py: Locality, key-rate risk, bump size, leave-one-out, and GSW comparisons
- report.pdf: Full curve-building analysis

Run the tests with python -m pytest term_structure/curve_construction.
