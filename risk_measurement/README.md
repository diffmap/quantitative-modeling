# Risk measurement

_market risk forecasts, regulatory capital, and option nonlinearity._

---

## Scope

Risk measurement connects a risk forecast to a backtest. It covers historical, filtered, and parametric VaR; expected shortfall; FRTB liquidity horizons; and option-book nonlinearities. 

```mermaid
flowchart LR
    accTitle: Market Risk Workflow
    accDescr: Market data feeds risk forecasts, statistical backtests, regulatory adjustments, and nonlinear option risk analysis.
    data[ Market and option data] --> forecast[ VaR and ES forecasts]
    forecast --> tests[ Coverage and ES tests]
    forecast --> frtb[ FRTB liquidity horizons]
    data --> options[ Option P&L]
    options --> nonlinear[ Delta-gamma and revaluation risk]
```

## Projects

| Project | Core question |
|---|---|
| [Market risk: VaR and ES](market_risk_var/) | How do VaR methods, FRTB ES, and option revaluation differ in practice? | Credit portfolio risk, banking-book interest-rate risk, and operational risk are not started.
