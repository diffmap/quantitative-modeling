# Linear Regression with a Hilbert-Space-Valued Covariate

## The concept

The model is Y = alpha + beta' X + <gamma, Z> + eps. X is a vector of scalar controls. Z is a function in a Hilbert space. In this project Z is a synthetic implied-variance surface on the irregular region of (log-moneyness, maturity) where options have quotes. The project implements HS-PCR of Li, Hoch, and Kosorok (arXiv:2504.16780) and tests it on synthetic data with known true values:

- **AS-PCA.** A cubic spline basis, made orthonormal with its Gram matrix, gives the principal components of Z.
- **Projection diagnostic.** The test of the paper's assumption A2 finds a basis that is too coarse for the sample size.
- **HS-PCR.** OLS of Y on X and the first m principal component scores. The 95% PVE rule selects m.
- **Inference.** The nonparametric bootstrap. Each bootstrap sample estimates the eigenfunctions again.
- **Monte Carlo study.** There are 3 designs: the paper design, confounding through the surface, and confounding through a low-variance mode that the PVE rule drops.

The results are in [`report.pdf`](report.pdf).

## Files

| File | Contents |
|---|---|
| `hspcr.py` | The spline basis, the Gram whitening, AS-PCA, the PVE rule, the A2 diagnostic, HS-PCR, and the bootstrap. |
| `simulation.py` | The surface domain, the 7 true modes, the 3 designs, and the Monte Carlo driver. |
| `test_functional_regression.py` | The tests. Each test compares a result with an exact value. |
| `functional_regression.ipynb` | The notebook. It runs the study and writes `figures/` and `tables/`. |
| `report.tex`, `report.pdf` | The write-up, with no code. |

## Deviations from the paper

- The paper prints the PVE rule with 1 - tau and tau = 0.95. That rule gives m = 1 for the paper's own designs, but the paper reports m = 6. This project uses tau.
- The paper recommends Rademacher wild bootstrap weights. Its assumption A5 requires positive weights with mean 1. This project uses multinomial weights.
- The paper's eigenfunctions are brain eigenimages (ADNI). This project uses closed-form surface shapes.
- The paper uses bivariate splines on triangulations. This project uses tensor B-splines with a Gram correction.

## Run

Run these commands from the `quantitative modeling` folder with the `qmodel` environment active:

```bash
python -m pytest econometrics/causal_inference/functional_regression    # tests, approximately 1 second
jupyter nbconvert --to notebook --execute --inplace \
  econometrics/causal_inference/functional_regression/functional_regression.ipynb   # approximately 3 minutes on 12 cores
cd econometrics/causal_inference/functional_regression && latexmk -pdf report.tex
```
