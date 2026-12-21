# Financial econometrics

This part estimates and tests statistical models of financial time series. The models describe how returns, volatility, and dependence change over time. Each application implements the textbook models and compares them out of sample on real data.

Skipped panel methods and IV because they're intro and expected.

| Application | Question |
|---|---|
| [`volatility_forecasting/`](volatility_forecasting/) | How do GARCH-type models and realized-variance models (HAR-RV, Realized GARCH) forecast the daily SPY variance, and how do you compare variance forecasts? |
| [`multivariate_dependence/`](multivariate_dependence/) | How do copulas and dynamic correlation models (DCC, BEKK) describe the dependence of 4 ETFs, and how does the model change a 99% portfolio VaR? |
| [`cointegration/`](cointegration/) | How do the Engle-Granger and Johansen tests find cointegration, and how does a pairs-trading backtest control for data snooping? |
| not started | Asset pricing tests |
| [`fractional_differencing/`](fractional_differencing/) | How do GPH, local Whittle, and exact local Whittle estimate the memory parameter d, what is d for VIX, rates, spreads, and realized variance, and do FFD features or ARFIMA models forecast better? |
| [`extreme_value_theory/`](extreme_value_theory/) | How do the GEV and GPD distributions describe the tail of SPY daily losses, and how does conditional EVT change the 99% and 99.9% VaR? |
