# Volatility forecasting

_MFE project: compare daily SPY variance forecasts from GARCH-type and realized-variance models._

---

## Key question

Does intraday information improve one-day-ahead variance forecasts after accounting for model complexity?

## Method map

```mermaid
flowchart LR
    accTitle: Volatility Forecasting Workflow
    accDescr: Daily and intraday SPY data feed GARCH-type and realized-variance models, which are compared out of sample.
    daily[ Daily returns] --> garch[ GARCH, GJR, and EGARCH]
    intraday[ 5-minute prices] --> rv[ Realized variance]
    rv --> har[ HAR-RV and Realized GARCH]
    garch --> evaluate[ QLIKE, MSE, and paired t-tests]
    har --> evaluate
```

![Volatility forecast evaluation](figures/portfolio_figure.png)

*Figure 1: Representative forecast result from the report.*

## Key findings

GARCH, GJR-GARCH, and EGARCH model return-only volatility. HAR-RV and Realized GARCH add intraday information. Rolling 1,000-day fits and 21-day refits create a fixed one-day-ahead out-of-sample comparison. QLIKE and MSE measure forecast loss. Paired t-tests compare daily losses with GARCH-t. Mincer–Zarnowitz regressions check forecast calibration.

## Implementation

- garch.py: GARCH, GJR-GARCH, and EGARCH with normal, Student-t, and skew-t innovations
- realized.py: SPY realized variance, HAR-RV, and Realized GARCH
- forecast.py and evaluation.py: Rolling forecasts and forecast comparison
- report.pdf: Full model comparison

Run the tests with python -m pytest econometrics/financial_econometrics/volatility_forecasting.
