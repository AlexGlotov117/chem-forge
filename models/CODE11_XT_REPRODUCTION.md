# Strict Code 11 reproduction using two-input GPyTorch GPs

This baseline is deliberately local: one GP per (binary mixture, solid-component)
branch. A pure compound appearing with a different partner has a separate GP.
There is no pooling across mixtures, chemistry feature, path rotation, PCA,
contour-loss calibration or additional experimental target.

Inputs are overall x1 and temperature / K, exactly as in local Code 11. Component
1's pure anchors are at x1=1; component 2's are at x1=0. Every branch retains its
original one or two selected experimental gamma targets and 100 virtual gamma=1
points spanning that mixture's ideal-liquidus temperature range. The same
per-mixture MinMax scaler, zero log-gamma mean, isotropic RQ+White covariance,
Gaussian likelihood and exp(mean log gamma) prediction convention are used.
Source branch assignments, selected pure properties and SLE assumptions are
unchanged. The physical solver remains pure-solid equilibrium, constant Hfus,
no heat-capacity correction, and continuation from the pure-component endpoint.

## Distinct checks

- Parameter transfer copies the saved Code 11 scalar kernel/noise parameters into
  a float64 GPyTorch ExactGP. It is a numerical/backend equivalence check, not an
  independently learned model. No contour values are used for fitting.
- Independent fitting starts kernel parameters at 1 and likelihood variance at
  1e-5, fits only the sparse experimental/virtual targets by marginal likelihood,
  and uses SciPy L-BFGS-B. The likelihood floor is 1e-6. Invalid proposals are
  rejected; optimizer failure and best-finite-iterate predictions remain flagged.
- The designated holdout is not independently fitted. Its parameter-transfer
  panel only reproduces an already-fitted Code 11 reference; it is not a transfer
  or holdout-prediction evaluation. The study's original evaluation is unchanged.

The report distinguishes all modes and retains Code 11 warnings. Source cases
with no reference optimizer warning are processed first. Numerical diagnostic
gates are log-gamma contour RMSE <=1e-3 and maximum stable-liquidus difference
<=0.05 K; these are descriptive checks, not constraints applied to predictions.
Failed gates, optimizer warnings and phase coverage are saved explicitly.

## Numerical exceptions

Some one-point Code 11 references report convergence but have covariance condition
numbers around 1e15 to 1e17, variance around 1e8 and length scales around 1e6.
At these settings, identical covariance matrices can give different floating-point
Cholesky factors and posterior means in TensorFlow and PyTorch. Reconstructing
Code 11 with GPflow reproduces its saved values, while native GPyTorch can differ.
These cases are separately flagged using condition number >1e14, rather than being
silently counted as reliable matches. CSV round-trip precision was checked and
does not explain the observed large exceptions. Source references are preserved;
no fitted field is copied into the GPyTorch posterior and no numerical offset is
added to force agreement.

Independent likelihood optimization can also stop at a different RQ solution.
For the well-conditioned two-point tetrapropylammonium chloride/choline acetate
branch, generic alpha restarts and tighter likelihood tolerances were evaluated
from the independent GPyTorch fit, without Code 11 parameter initialization.
That diagnostic continuation is retained in `independent_refinement/`; it did
not meet the strict contour gate and is not substituted into the default-fit
comparison panels. It illustrates that equal model families/data do not guarantee
identical optimizer endpoints. The original and continued fits are both retained.

## Reproduce the reports

Use the existing eutectics environment:

```text
python -B data_processing/probe_code11_xt_reproduction.py <stage-run>
python -B data_processing/fit_code11_independent_torch.py <stage-run> <probe-output>
python -B data_processing/plot_code11_strict_reproduction.py <stage-run> <probe-output>
```

The two source stage folders are
`data/output/20261125/sle_gp_stages_073838_300372` (one point per branch) and
`data/output/20261125/sle_gp_stages_073903_404443` (two points per branch).
`diagnose_code11_numerical_parity.py <stage-run> <probe-output>` additionally
reconstructs exceptional parameter-transfer cases in GPflow and records covariance
agreement and conditioning. It imports zero White variance and floor likelihood
values via the original unconstrained parameter state to preserve exact boundary
values rather than replacing them with guessed positive values.

Contours contain Code 11, parameter-matched GPyTorch and independently fitted
GPyTorch on common Code 11 color limits. Out-of-range values saturate with colorbar
extensions and remain in numeric CSVs. SLE panels separate parameter transfer
from independently trained predictions. Latent SD includes White and excludes
likelihood; measurement and property uncertainty are not propagated. Source
optimizer convergence and conditional GP SD are not proof of numerical stability
or experimentally calibrated uncertainty. Descriptor experiments remain separate.
