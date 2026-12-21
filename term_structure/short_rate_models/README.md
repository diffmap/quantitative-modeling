# Short-rate models

_MFE project: calibrate short-rate models and value rate options, Bermudan swaptions, and callable bonds._

---

## Key question

Which short-rate model adds the right flexibility for curve fit, positivity, correlation, and early exercise?

## Method map

```mermaid
flowchart LR
    accTitle: Short Rate Model Workflow
    accDescr: An initial yield curve feeds calibrated short-rate models, trees, and option-pricing checks.
    curve[ Initial yield curve] --> models[ Vasicek, CIR, HW, BK, and G2++]
    models --> calibration[ Swaption calibration]
    models --> tree[ Trinomial tree]
    tree --> bermudan[ Bermudan and callable prices]
    models --> check[ PDE, forward-measure, and Monte Carlo checks]
```

![Short-rate model-risk comparison](figures/portfolio_figure.png)

*Figure 1: Representative model-risk result from the report.*

## Key findings

Vasicek and CIR provide closed-form bond prices but cannot fit today's curve without extensions. Hull–White fits the curve with time-dependent drift. Black–Karasinski models the log rate. G2++ adds two correlated factors for a swaption matrix. Tree pricing and Longstaff–Schwartz pricing are compared for early exercise.

## Implementation

- affine_one_factor.py, hull_white.py, and g2pp.py: Affine models, curve fit, bond options, and swaptions
- trinomial_tree.py and bermudan_lsm.py: Trees, Bermudan exercise, and callable bonds
- swaption_calibration.py: Synthetic matrix and calibration
- report.pdf: Full short-rate analysis

Run the tests with python -m pytest term_structure/short_rate_models.
