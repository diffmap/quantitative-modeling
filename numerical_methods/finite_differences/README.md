# Finite difference methods

_MFE project: compare one-factor PDE schemes, early-exercise solvers, and two-factor Heston ADI methods._

---

## Key question

How do stability, payoff smoothness, and operator splitting control finite-difference pricing error?

## Method map

```mermaid
flowchart LR
    accTitle: Finite Difference Workflow
    accDescr: Option PDEs are discretized on one-factor and two-factor grids, then checked against analytic or Fourier prices.
    pde[ Pricing PDE] --> theta[ Explicit, implicit, and Crank-Nicolson]
    theta --> rannacher[ Rannacher smoothing]
    theta --> american[ PSOR and penalty]
    pde --> adi[ Douglas, CS, MCS, and HV ADI]
    theta --> check[ Reference prices]
    adi --> check
```

![Finite-difference convergence](figures/portfolio_figure.png)

*Figure 1: Representative convergence result from the report.*

## Key findings

Explicit schemes require a time-step limit. Implicit schemes remain stable but have first-order accuracy. Crank–Nicolson is second order, but Rannacher startup steps suppress gamma oscillations near the strike. PSOR and penalty methods handle American exercise. Four ADI schemes handle the Heston cross derivative.

## Implementation

- black_scholes_pde.py: Theta schemes, Rannacher steps, PSOR, penalty, delta, and gamma
- heston_adi.py: Non-uniform Heston grid and four ADI schemes
- report.pdf: Full stability and accuracy comparison

Run the tests with python -m pytest numerical_methods/finite_differences.
