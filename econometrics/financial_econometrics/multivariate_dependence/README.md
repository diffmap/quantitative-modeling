# Multivariate dependence

_MFE project: model dynamic correlation and tail dependence for a four-ETF portfolio._

---

## Key question

How do DCC, BEKK, and copula choices change portfolio VaR when asset margins already use GJR-GARCH-t models?

## Method map

```mermaid
flowchart LR
    accTitle: Multivariate Dependence Workflow
    accDescr: GJR-GARCH margins feed dynamic correlation and copula models, which produce portfolio VaR forecasts.
    returns[ ETF returns] --> margins[ GJR-GARCH-t margins]
    margins --> dynamics[ DCC and scalar BEKK]
    margins --> copulas[ Gaussian, t, Clayton, and Gumbel copulas]
    dynamics --> var[ Portfolio VaR]
    copulas --> var
    var --> tests[ Kupiec and Christoffersen tests]
```

![Tail-dependence comparison](figures/portfolio_figure.png)

*Figure 1: Representative tail-dependence result from the report.*

## Key findings

The analysis separates marginal volatility from cross-asset dependence. It fits SPY, EFA, EEM, and HYG on 2007–2016 data, then tests fixed parameters on 2017–2026 data. The copula comparison includes Gaussian, Student-t, Clayton, Gumbel, and a C-vine selected by AIC. The final test measures 95% and 99% equal-weight portfolio VaR.

## Implementation

- pair_copulas.py and copulas.py: Pair copulas, C-vines, h-functions, AIC, and tail dependence
- dynamic.py: DCC and scalar BEKK quasi-maximum likelihood
- portfolio_var.py: Margins, copula simulation, and VaR
- report.pdf: Full dependence and VaR analysis

Run the tests with python -m pytest econometrics/financial_econometrics/multivariate_dependence.
