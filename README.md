# Quantitative Modeling

I studied economics and applied math as an undergraduate and recently finished my bachelor's degree. I built these 19 projects to teach myself how the two fields come together in financial engineering.

I chose topics common to Master of Financial Engineering (MFE) programs, including option pricing, yield curves, and portfolio risk. Each report starts with a question I tested. The companion notebook shows how I built and checked the model.

## Where to start

- **For a pricing puzzle**, try [Exotic options](derivatives_pricing/exotic_options/report.pdf). A continuously monitored barrier can knock out an option between two daily price checks.
- **For a forecasting puzzle**, try [Yield forecasting](term_structure/yield_forecasting/report.pdf). Three factors fit the Treasury curve closely, but forecasting the next curve is harder.
- **For a backtesting puzzle**, try [Cointegration](econometrics/financial_econometrics/cointegration/report.pdf). Choosing ETF pairs with future data makes an otherwise weak trading rule look profitable.

## Browse the projects

**Interest rates**\
[Treasury curve construction](term_structure/curve_construction/report.pdf) · [Yield forecasting](term_structure/yield_forecasting/report.pdf) · [Yield curve PCA and hedging](term_structure/curve_pca_hedging/report.pdf) · [Short-rate models](term_structure/short_rate_models/report.pdf)

**Numerical methods**\
[Monte Carlo](numerical_methods/monte_carlo/report.pdf) · [Finite differences](numerical_methods/finite_differences/report.pdf) · [Fourier pricing](numerical_methods/fourier_methods/report.pdf) · [Lattice methods](numerical_methods/lattice_methods/report.pdf)

**Derivatives pricing**\
[Exotic options](derivatives_pricing/exotic_options/report.pdf) · [The volatility surface](derivatives_pricing/volatility_surface/report.pdf) · [Multiscale stochastic volatility](derivatives_pricing/multiscale_volatility/report.pdf)

**Econometrics**\
[Cointegration](econometrics/financial_econometrics/cointegration/report.pdf) · [Extreme value theory](econometrics/financial_econometrics/extreme_value_theory/report.pdf) · [Fractional differencing](econometrics/financial_econometrics/fractional_differencing/report.pdf) · [Multivariate dependence](econometrics/financial_econometrics/multivariate_dependence/report.pdf) · [Volatility forecasting](econometrics/financial_econometrics/volatility_forecasting/report.pdf) · [Functional regression](econometrics/causal_inference/functional_regression/report.pdf)

**Optimization and risk**\
[Portfolio construction](optimization/portfolio_construction/report.pdf) · [Market risk, VaR, and expected shortfall](risk_measurement/market_risk_var/report.pdf)

## Working with the projects

Each project folder contains a report, a notebook, Python modules, and tests. The shared pricing and data modules live in `utils/qmcore/`.

### Build a report

Run the notebook first, because the report uses its figures and tables. Then compile the report in the application folder:

```bash
cd term_structure/curve_construction
latexmk -pdf report.tex
```

Each report loads the shared layout with `\usepackage{../../qmreport}`. The layout gives the title block, the headers, the figure and table commands (`\qmfigure`, `\qmtable`), and the boxes for results (`keyresult`) and definitions (`terms`).

## Setup

Create the Conda environment and install the package:

```bash
conda env create -f environment.yml
conda activate qmodel
pip install --no-deps particles==0.4
pip install --no-deps -e .
```

The `particles` package declares `numpy<2`, but it runs on numpy 2. The `--no-deps` flag stops pip from replacing the numpy 2 build from conda-forge.

QuantLib is a test oracle only. Logic modules must not import QuantLib. Only `test_*.py` files can use it.

## Data pipeline

The data root is `~/FinData/QuantModeling`. Set the `QM_DATA_ROOT` environment variable to use a different root.

```text
~/FinData/QuantModeling/
  bronze/<source>/retrieved_at=<UTC timestamp>/   raw downloads, never changed
  silver/<source>/<table>.parquet                 parsed tables from the latest bronze snapshot
```

### Commands

```bash
python -m qmcore.data list                  # show the sources and the data root
python -m qmcore.data update                # download and parse all sources
python -m qmcore.data update fred gsw       # download and parse 2 sources
python -m qmcore.data transform nyfed       # parse the latest bronze snapshot again
python -m qmcore.data spy-options           # reduce the SPY 1-minute option files
python -m qmcore.data spy-options --limit 20 --snapshot 15:30
```

The `ingest` command always writes a new bronze snapshot. The `transform` command replaces the silver tables for a source. The `spy-options` command skips an expiry file when its output is newer than its input.

### Sources

| Source | Silver tables | Coverage | Projects |
|---|---|---|---|
| `fred` | `observations` (long), `wide` | 34 series: Treasury CMT, TIPS, breakevens, DFF, SOFR, DTB3, credit spreads, VIX, macro | A2, A5, B1, D3 |
| `gsw` | `gsw` | Fed GSW zero, par, and forward curves and Svensson parameters, daily from 1961 | A2, A3, A5 |
| `treasury` | `par_yields`, `real_yields` | Treasury par curve from 1990, real curve from 2003 | A1, A2, A3 |
| `nyfed` | `sofr`, `acm_term_premium` | SOFR from 2018-04-02, ACM yields and term premia monthly from 1961 | A1, A5 |
| `ken_french` | One table for each file section | FF3, FF5, momentum, 25 size-B/M portfolios, 49 industries | B4, E1 |
| `yfinance` | `etf_daily` | 21 ETFs, daily OHLC, adjusted close, and dividends | B1, B2, B3, B5, E1, F1 |
| `spy_options` | `eod_snapshot/expiry=*.parquet`, `underlying_1min.parquet` | SPY options from 2017, 1 quote per contract per day at 15:45 | B1, D1, D2 |

### Known data limits

- FRED gives only the last 3 years of the ICE BofA OAS series (`BAMLC0A0CM`, `BAMLC0A4CBBB`, `BAMLH0A0HYM2`). For a longer credit spread history, use `DBAA` minus `DGS10`.
- The SPY option source files store strikes in thousandths of a dollar. The silver `strike` column is in dollars.
- Each SPY expiry file contains quotes for approximately the last 6 weeks before the expiry only.
- No free source gives swaption volatilities, cap volatilities, or CDS spreads. Projects A4, A6, D3, and D4 must use synthetic market data or proxies.

### Study windows

The projects are demonstrations, not production systems. Each project must load a short study window from silver, for example 2019-01-01 to 2024-12-31. Do not process the full history unless the method needs it.

## Tests

```bash
python -m pytest              # all tests in qmcore/ and the subject folders, including 1 test that downloads the GSW file
python -m pytest -m "not network"
```
