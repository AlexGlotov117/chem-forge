# Learnable shared and regularized private partner kernels

This implements recommendation 1 only. It retains the original data, one/two
selected points per liquidus branch, 100 temperature-spanning gamma=1 anchors,
zero ln(gamma) mean, descriptor definition, White variance and Gaussian noise.
Code 11 and the independently fitted GPyTorch models remain fixed references.

Run in the existing WSL eutectics environment:

    python -B data_processing/iterate_partner_kernel_learning.py --workers 2

Resume an interrupted run:

    python -B data_processing/iterate_partner_kernel_learning.py --output <run-folder> --resume --workers 2

## Controlled iterations

The shared smooth covariance retains the original shared/private structure and
rho bounds [0,0.5]. Both primary mole fraction x_i and temperature/K remain
continuous inputs; there is no PCA or path-coordinate reduction.

1. Shared iteration: learn the shared RQ x and T length scales and alpha, with
   private kernels frozen at their independent benchmark fits.
2. Joint iteration: additionally learn each training partner's private smooth RQ
   variance, length scale and alpha. Gaussian regularization of their logarithms
   is centered on the independently fitted benchmark, with standard deviation
   0.5 (one SD corresponds to a multiplicative factor of exp(0.5)).
   Log changes are bounded to +/-1.5 to limit unstable departures.

Each iteration compares the original rho shrinkage scale 0.15 with a weaker
scale 0.5. Thus geometry and the sharing penalty can be assessed separately.
Shared length scales have log Normal(0,2) priors and alpha has log Normal(0,3),
in common training-only minmax-scaled coordinates. Rho and descriptor-length
bounds remain unchanged. The descriptor variant uses exactly the existing
calculated molar refractivity; this experiment does not introduce new chemistry.
The identity and descriptor variants are reported separately.

The model uses GPyTorch kernels with log-parameter transforms, float64 exact
Gaussian conditioning, diagonal whitening, explicit rescue-jitter records, two
predeclared optimizer starts and an explicit zero-sharing independent candidate.
The best finite regularized likelihood iterate is retained; convergence,
iteration-limit and numerical-rescue flags remain visible. Single-partner
primaries retain their independent models because there is no sharing evidence.
Noise is held fixed to isolate kernel learning from changes to anchor weighting.

## Training-system validation and final evaluation

Three inner validation mixtures are chosen deterministically from training
chemical identities, using primary coverage and partner counts. Each selected
primary must have at least three training partners before exclusion. Target
values, unselected observations and the designated held-out mixture play no role
in choosing these folds.

An entire inner mixture, including its virtual anchors and local fitted kernel,
is excluded in its fold. Only its originally selected one/two experimental points
per branch are used to score the predicted implicit liquidus. Each remaining
private kernel center was fitted within its own mixture, so excluded-mixture
targets do not enter another private kernel's center. Coordinate/descriptor
scalers and shared initial geometry are rebuilt from the remaining training rows.

Four adaptive configurations and a refitted frozen baseline are evaluated.
Selection first minimizes missing predictions, then validation liquidus RMSE.
The best shared and best joint settings are locked separately for each point
budget and partner-encoding mode. The overall validation choice can remain
frozen; new models are not automatically declared improvements.

After settings are locked, each model is fitted using the original selected rows
of all training mixtures. New full-mixture contour and SLE reports are produced
with the original Code 11 comparison scheme. Prior and anchor-only panels use the
same final fitted covariance, isolating conditioning rather than showing a prior
specified before learning. The designated holdout and all unselected observations
are evaluated only after configuration selection. Their errors do not trigger
another fit or configuration change.

Source pure-property estimates and their provenance remain unchanged. Some
estimates were originally inferred from full branches; consequently the inner
validation is conditional on those benchmark properties and is not entirely
independent of upstream property estimation. Only three inner mixtures are used.
The designated holdout was inspected in earlier work and is not a fresh blind
evaluation set. Code 11's holdout reference used local targets and is not a
cross-mixture prediction.

Output folders separate preserved references, inner validation, learned shared
kernels, regularized joint kernels and final evaluation. Each fit and completed
mixture report is checkpointed. Training fingerprints prevent accidental reuse
with different inputs, settings or model code. Raw observations and previous
results are not overwritten. Conditional GP SD does not propagate property,
measurement, processing or hyperparameter uncertainty.

The work runs the requested research fits and evaluations. No unit-test suite
is added or run.

## Interpreting the diagnostics

Root multiplicity and large adjacent changes in the solved liquidus curve remain
visible in the stored curves. The summary reports them alongside optimizer
attempts, coverage and scores; they are descriptive and do not retrospectively
change the locked configuration-selection criterion.

Run the output summary independently, without fitting, with:

    python -B data_processing/summarize_adaptive_kernel_run.py <run-folder>

Inherited fields shared_scales and shared_alpha record initialization geometry.
Actual learned values are in fitted_shared_lengthscales, fitted_shared_alpha,
and the fit section. Benchmark-centered private parameters and their fitted
values are stored separately. Parameter-center priors are empirical regularizers,
not independent experimental information.
