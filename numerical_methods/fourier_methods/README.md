# Fourier methods

_MFE project: compare FFT, COS, and Lewis pricing across stochastic-volatility and jump models._

---

## Key question

How does the characteristic-function method and the model's short-maturity behavior affect pricing accuracy?

## Method map

```mermaid
flowchart LR
    accTitle: Fourier Pricing Workflow
    accDescr: Five characteristic functions feed three Fourier pricers and a common SPY smile calibration.
    models[ BS, Heston, Bates, VG, and CGMY] --> cf[ Characteristic functions]
    cf --> fft[ Carr-Madan FFT]
    cf --> cos[ COS method]
    cf --> lewis[ Lewis integral]
    fft --> compare[ Accuracy and speed]
    cos --> compare
    lewis --> compare
    compare --> calibration[ SPY smile calibration]
```

![Fourier pricing accuracy](figures/portfolio_figure.png)

*Figure 1: Representative accuracy result from the report.*

## Key findings

Carr–Madan is efficient on its strike grid. COS uses cumulant-based truncation and cosine payoff coefficients. Lewis evaluates a real integral with Gauss–Legendre quadrature. Short-maturity pure-jump models are the difficult case because their characteristic functions decay more slowly.

## Implementation

- characteristic_functions.py: Black–Scholes, Heston, Bates, Variance Gamma, and CGMY
- fourier_pricers.py: Carr–Madan FFT, COS, and Lewis
- spy_smile_calibration.py: SPY surface, model prices, and vega-weighted calibration
- report.pdf: Full pricing and calibration comparison

Run the tests with python -m pytest numerical_methods/fourier_methods.
