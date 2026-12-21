# Monte Carlo methods

_MFE project: reduce Monte Carlo error for path-dependent prices, Greeks, and multilevel estimators._

---

## Key question

Which variance-reduction method gives the largest accuracy gain for a fixed computational budget?

## Method map

```mermaid
flowchart LR
    accTitle: Monte Carlo Workflow
    accDescr: Simulated paths feed variance reduction, Greek estimators, and multilevel Monte Carlo cost comparisons.
    paths[ Simulated paths] --> variance[ Antithetic and control variates]
    paths --> quasi[ Sobol and Brownian bridge]
    paths --> greeks[ Bump, likelihood ratio, and AAD Greeks]
    paths --> mlmc[ Multilevel Monte Carlo]
    variance --> cost[ Error versus cost]
    quasi --> cost
    mlmc --> cost
```

![MLMC cost comparison](figures/portfolio_figure.png)

*Figure 1: Representative multilevel cost result from the report.*

## Key findings

Antithetic variates, geometric-Asian control variates, Sobol points, and Brownian bridges reduce sampling error. Bump-and-revalue, likelihood-ratio, and pathwise AAD estimators have different payoff restrictions. MLMC moves work to coarse levels, with antithetic pairs improving Heston corrections.

## Implementation

- path_sampling.py: Pseudo-random, antithetic, Sobol, and Brownian-bridge paths
- asian_variance_reduction.py and mc_greeks.py: Asian estimators and Greek estimators
- multilevel_monte_carlo.py: Milstein GBM, full-truncation Euler Heston, and adaptive MLMC
- report.pdf: Full error and cost comparison

Run the tests with python -m pytest numerical_methods/monte_carlo.
