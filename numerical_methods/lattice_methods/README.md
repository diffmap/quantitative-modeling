# Lattice methods for option pricing

_MFE project: compare binomial and trinomial trees for convergence, early exercise, and SPY implied volatility._

---

## Key question

Which tree construction gives reliable prices when an American option can exercise at every node?

## Method map

```mermaid
flowchart LR
    accTitle: Lattice Pricing Workflow
    accDescr: Tree nodes propagate terminal payoffs backward and compare continuation with early exercise.
    model[ Stock model] --> tree[ CRR, JR, LR, and trinomial trees]
    tree --> european[ European payoff]
    tree --> exercise[ Early exercise value]
    exercise --> boundary[ Exercise boundary]
    european --> convergence[ Convergence study]
    exercise --> convergence
    convergence --> spy[ SPY implied volatility]
```

![Tree convergence result](figures/portfolio_figure.png)

*Figure 1: Representative convergence result from the report.*

## Key findings

CRR convergence oscillates when the strike falls between nodes. Leisen–Reimer places the strike more effectively and converges smoothly. Smoothing and Richardson extrapolation reduce the remaining error. A European model can misread early-exercise value as a volatility smile in in-the-money puts.

## Implementation

- binomial_trees.py: CRR, Jarrow–Rudd, Leisen–Reimer, trinomial, BBSR, and extrapolation
- spy_early_exercise.py: SPY American implied volatility and early-exercise premium
- report.pdf: Full convergence and market-data analysis

Run the tests with python -m pytest numerical_methods/lattice_methods.
