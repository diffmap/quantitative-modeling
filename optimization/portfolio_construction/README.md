# Portfolio construction

_MFE project: compare covariance estimators and allocation rules in an out-of-sample ETF backtest._

---

## Key question

Do estimation-error controls improve on the equal-weight portfolio after constraints, turnover, and costs?

## Method map

```mermaid
flowchart LR
    accTitle: Portfolio Construction Workflow
    accDescr: Rolling ETF returns feed covariance estimators and allocation rules before an out-of-sample performance comparison.
    returns[ 20 ETF returns] --> cov[ Sample, LW, OAS, and nonlinear shrinkage]
    cov --> alloc[ Allocation rules]
    alloc --> costs[ Constraints and turnover costs]
    costs --> backtest[ 60-month rolling backtest]
    backtest --> compare[ Compare with 1/N]
```

![Portfolio wealth comparison](figures/portfolio_figure.png)

*Figure 1: Representative wealth result from the report.*

## Key findings

The comparison includes minimum variance, constrained mean–variance, robust mean–variance, Black–Litterman, equal risk contribution, HRP, and minimum CVaR. It uses 20 ETFs, monthly observations from 2007, a rolling 60-month window, and monthly rebalancing. Jobson–Korkie with the Memmel correction tests Sharpe-ratio differences against 1/N.

## Implementation

- covariance.py: Four covariance estimators and correlation-matrix wrappers
- allocation.py: Allocation rules and constraints
- backtest.py: Drift, costs, rolling performance, and statistical comparison
- report.pdf: Full portfolio construction results

Run the tests with python -m pytest optimization/portfolio_construction.
