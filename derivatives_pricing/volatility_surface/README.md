# Volatility surface

_MFE project: fit an arbitrage-aware SPY volatility surface and use it for local-volatility and Heston pricing._

---

## Key question

How do raw SVI, SSVI, and penalized SVI balance fit quality, static-arbitrage control, and flexibility across strikes and expiries?

## Method map

```mermaid
flowchart LR
    accTitle: Volatility Surface Workflow
    accDescr: SPY option quotes produce an arbitrage-tested surface, a Dupire local-volatility model, and a calibrated Heston model.
    quotes[ SPY option quotes] --> svi[ SVI and SSVI fits]
    svi --> checks[ Butterfly and calendar checks]
    checks --> surface[ Price-interpolated surface]
    surface --> local[ Dupire local volatility]
    surface --> heston[ Heston calibration]
```

![SVI surface fit and calibration evidence](figures/portfolio_figure.png)

*Figure 1: Representative surface-fit result from the report.*

## Key findings

Raw SVI fits individual expiries well, but it does not prevent arbitrage between unquoted points. SSVI imposes stronger structure, while penalized SVI keeps more slice flexibility. Monte Carlo checks the local-volatility chain. Heston calibration compares Levenberg–Marquardt with differential evolution.

## Implementation

- svi.py: Raw SVI, SSVI, arbitrage checks, penalized fitting, and Dupire local variance
- local_vol.py: Local-volatility Monte Carlo and implied-volatility recovery
- heston_calibration.py: COS prices, local calibration, global calibration, and kappa profiles
- report.pdf: Full results and tables

Run the tests with python -m pytest derivatives_pricing/volatility_surface. The notebook uses the spy_options and fred silver tables.
