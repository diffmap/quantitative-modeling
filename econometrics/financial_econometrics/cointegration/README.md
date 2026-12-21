# Cointegration and statistical arbitrage

_MFE project: test ETF cointegration and control data snooping in pairs-trading backtests._

---

## Key question

Do cointegration tests identify spreads that remain useful after selection, transaction costs, and multiple-testing corrections?

## Method map

```mermaid
flowchart LR
    accTitle: Cointegration Workflow
    accDescr: ETF prices feed cointegration tests, spread models, a rule grid, and data-snooping tests.
    prices[ Weekly ETF prices] --> tests[ Engle-Granger and Johansen]
    tests --> spread[ OU and Kalman hedge ratios]
    spread --> grid[ 36 trading rules]
    grid --> backtest[ Walk-forward backtest]
    backtest --> comparison[One-sample t-test for selected rule]
```

![Pairs strategy performance](figures/portfolio_figure.png)

*Figure 1: Representative pairs-trading result from the report.*

## Key findings

The analysis tests 210 ETF pairs and the SHY–IEF–TLT basket. It selects five pairs every 26 weeks, trades for the next 26 weeks, and charges 5 basis points per unit of traded weight. A one-sample t-test compares the selected rule's weekly returns with zero. The rule is selected from the same test period, so this p-value is descriptive and does not correct for searching 36 rules.

## Implementation

- cointegration.py: ADF, Engle–Granger, Johansen, and VECM
- spread.py: Ornstein–Uhlenbeck fit and Kalman hedge ratio
- pairs.py: Walk-forward pair selection and trading rules
- report.pdf: Full statistical-arbitrage analysis

Run the tests with python -m pytest econometrics/financial_econometrics/cointegration.
