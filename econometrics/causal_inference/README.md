# Causal inference

This part estimates the effect of a variable D on an outcome Y. Each application states the identifying assumption, implements the estimators, and shows on synthetic data where each estimator works and where it fails.

| Application | Methods | Status |
|---|---|---|
| `ols_inference/` | FWL theorem, omitted-variable bias, HC0–HC3 and clustered standard errors, wild cluster bootstrap | not started |
| `instrumental_variables/` | 2SLS, LIML, first-stage F, effective F, Anderson-Rubin intervals, Sargan-Hansen J | not started |
| `difference_in_differences/` | TWFE, Goodman-Bacon decomposition, Callaway-Sant'Anna, Sun-Abraham, event-study pre-trends | not started |
| `regression_discontinuity/` | local linear RD, MSE-optimal bandwidth, robust bias-corrected intervals, density test | not started |
| `selection_on_observables/` | propensity score, IPW, AIPW, overlap diagnostics | not started |
| `double_ml/` | post-double-selection lasso, double/debiased machine learning with cross-fitting | not started |
| [`functional_regression/`](functional_regression/) | HS-PCR with a Hilbert-space-valued covariate (Li, Hoch, and Kosorok) | in progress |
