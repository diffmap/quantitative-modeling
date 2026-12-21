# Optimization

_portfolio decisions under estimation error and constraints._

---

## Scope

Portfolio rules are tested with rolling out-of-sample data. It compares optimized allocations with the equal-weight benchmark. 

```mermaid
flowchart LR
    accTitle: Portfolio Optimization Workflow
    accDescr: Return and covariance estimates feed constrained allocation rules, which are evaluated in an out-of-sample backtest.
    data[ ETF returns] --> estimates[ Return and covariance estimates]
    estimates --> rules[ Allocation rules]
    rules --> constraints[ Constraints and costs]
    constraints --> backtest[ Rolling backtest]
    backtest --> compare[ Compare with 1/N]
```

## Projects

| Project | Core question |
|---|---|
| [Portfolio construction](portfolio_construction/) | Do shrinkage, robust optimization, Black–Litterman, risk parity, HRP, or minimum CVaR beat 1/N out of sample? | Liability matching and dynamic optimization are not started.
