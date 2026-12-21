# Fractional Differencing and Long Memory

## The concept

The fractional difference (1 - L)^d with a real d describes series between I(0) and I(1). This project implements the operator and 3 estimators of d, tests the estimators by Monte Carlo, and applies them to market data:

- **Operator.** The expanding-window version and the fixed-width window version (FFD) of Lopez de Prado (2018).
- **Estimators of d.** GPH, local Whittle, and exact local Whittle, on exact ARFIMA paths from the Davies-Harte method. The study includes a short-memory AR(1) term and level shifts that produce spurious long memory.
- **Market data.** d with 95% intervals, ADF, and KPSS for log VIX, the 10-year yield, the credit spread, the SPY log price, and the SPY log realized variance.
- **FFD features.** The minimum d at which the FFD log price passes ADF, the share of the price drift that the FFD series keeps, and an out-of-sample test of the feature as a predictor of 5-day SPY returns (Clark-West).
- **Forecasts.** ARFIMA(1, d, 0) against HAR for 1-day forecasts of SPY log realized variance (Diebold-Mariano).

The results are in [`report.pdf`](report.pdf).

## Files

| File | Contents |
|---|---|
| `fracdiff.py` | The binomial weights, the expanding-window operator, and FFD. |
| `long_memory.py` | The ARFIMA autocovariance, Davies-Harte simulation, the periodogram, GPH, local Whittle, and exact local Whittle. |
| `applications.py` | The Monte Carlo studies, KPSS, the market data, the FFD order search and return forecasts, the ARFIMA and HAR forecasts, and the Diebold-Mariano and Clark-West tests. |
| `test_fractional_differencing.py` | The tests. They compare results with exact identities, closed forms, and `statsmodels`. |
| `fractional_differencing.ipynb` | The notebook. It runs the studies and writes `figures/` and `tables/`. |
| `report.tex`, `report.pdf` | The write-up, with no code. |

The project uses the ADF test and its MacKinnon critical values from `cointegration/`, and the realized variance and the HAR design from `volatility_forecasting/`.

## Run

Run these commands from the `quantitative modeling` folder with the `qmodel` environment active:

```bash
python -m pytest econometrics/financial_econometrics/fractional_differencing     # tests, approximately 2 seconds
jupyter nbconvert --to notebook --execute --inplace \
  econometrics/financial_econometrics/fractional_differencing/fractional_differencing.ipynb   # approximately 30 seconds
cd econometrics/financial_econometrics/fractional_differencing && latexmk -pdf report.tex
```
