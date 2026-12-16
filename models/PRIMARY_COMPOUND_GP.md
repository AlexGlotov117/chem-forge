# Per-primary GP contour-matching experiment

This experiment assigns one exact GPyTorch GP to each canonical primary-compound
SMILES. Each primary's GP is reused across all of that compound's training
partners, irrespective of whether it was component 1 or 2 in the source mixture.
Primary identity selects the GP and is not a numerical feature.

1. `xT`: inputs are the primary component mole fraction x_i and temperature / K.
2. `xT_partner_MW`: add one input, partner molar mass / (g/mol), calculated with
   RDKit Descriptors.MolWt from the recorded partner SMILES. All fragments and
   counterions are included. This is average formula-unit molar mass, not exact
   isotopic mass. There is no fingerprint, primary descriptor, PCA or path rotation.

Each GP uses a MinMax scaler fitted on its training inputs only. The descriptor
is not multiplied by (1-x_i); each training partner instead receives its own 100
virtual gamma=1 targets at x_i=1 across that mixture's ideal-liquidus temperature
range. Anchors and predictions use the same input encoding. These virtual rows
are thermodynamic constraints, not experiments. Original selected experimental
source rows (one or two per branch), inferred gamma targets and source pure
properties are preserved.

## Candidate fitting and selection

The four predeclared candidates are isotropic RQ with learned White variance,
isotropic RQ with White variance fixed at 1e-10, anisotropic x,T RQ with learned
White variance, and anisotropic x,T RQ with White variance fixed at 1e-10. All use
a zero ln(gamma) mean, learned Gaussian likelihood noise (floor 1e-6), float64
and the existing SciPy L-BFGS-B implementation. Isotropic candidates additionally
try a length-scale initialization of 0.2. In the three-input anisotropic model,
x and T have separate scales and the original scalar RQ scale applies to the
single descriptor dimension. There is no path-length-ratio prior.

Each candidate is fit to the sparse inferred experimental targets and pure
anchors by marginal likelihood. Code 11 surface values are not supplied as GP
training targets. Candidates are then ranked separately for each primary and
input variant using branch-balanced RMSE in mean ln(gamma), on every fourth
point of the saved Code 11 contour grids. Only non-holdout Code 11 branches
without an upstream optimizer-failure warning enter this selection. Converged
GPyTorch fits are preferred. A primary with no trustworthy Code 11 reference
uses training marginal likelihood instead, explicitly labeled in the records.
Failed candidates and optimizer warnings are retained.

This is model tuning to a fitted reference, not independent experimental
validation. Code 11 optimizer-failure surfaces remain visible and scored
separately. The designated TMACl/TPACl chemical-system holdout is excluded from
both GP fitting and candidate selection; its outputs are computed after each
variant is locked. This system has been inspected in earlier exploratory work,
so this is not a newly untouched confirmatory holdout. The saved Code 11 model
for that system used its selected measurements and serves only as a reference.
No acquisition decisions or original data splits are rewritten.

## Reproduce

In the existing eutectics environment, run:

```text
python -B data_processing/tune_primary_gp_code11.py --stage-run data/output/20261125/sle_gp_stages_073838_300372
python -B data_processing/tune_primary_gp_code11.py --stage-run data/output/20261125/sle_gp_stages_073903_404443
```

The first source supplies one point per branch and the second supplies two.
Each run writes a fresh dated directory. Each input variant contains per-primary
training rows, all candidate parameters and state dictionaries, candidate scores,
selected settings, component contour comparisons and implicit SLE comparisons
against the saved Code 11 results. Contours retain the full reference grids and
common color scales. Experimental points and actual fitting selections are
shown; held-out GPyTorch panels have no training stars.

The same existing implicit SLE solver is used throughout. It uses source Tm and
Hfus, pure-component solid equilibrium, constant fusion enthalpy, no Cp
correction and exp(mean ln(gamma)) without a lognormal correction. SLE curves are
posterior-mean calculations; no GP, measurement or pure-property uncertainty is
propagated into phase bands. Latent ln(gamma) SD in the contours includes White
variance and excludes observation likelihood noise. Fixed small White variance
is an experimental modeling choice, not measured instrument uncertainty.

Physical SLE errors are saved separately for selected fitting points, unselected
points within training systems and the designated held-out system. These are
not interchangeable evaluation designs. Numerical failure and coverage remain
visible. Per-primary pooling may combine inconsistent source pure-property
estimates, and one molar-mass descriptor cannot uniquely identify chemistry.
Contour agreement alone is not evidence of better physical liquidus predictions.

## Direct contour-RMSE refinement

`data_processing/refine_primary_gp_code11.py --parent-experiment <initial-run>`
performs a second, explicit surrogate-calibration pass. The selected sparse
experimental conditioning targets and virtual anchors do not change. Kernel
hyperparameters are optimized against the usable training-system Code 11 mean
contours rather than marginal likelihood. Two bounded L-BFGS-B starts are used:
the initial selected GP and a smooth-temperature/short-partner-scale start.
The calibration grid takes every twelfth reference point; an accepted update
must converge and lower RMSE on the denser stride-four selection grid. Both are
training-reference grids, not independent validation sets. Held-out-system and
failed-Code-11 surfaces are excluded from both.

Accepted models use independent x,T (and, when present, partner-mass) length
scales with the positive RQ covariance. White variance is fixed at 1e-10 and the
total training nugget is optimized as Gaussian likelihood noise (range 1e-7 to
10 in log-gamma variance units). Matching means does not identify the split
between White and likelihood variance; the decomposition is an explicit modeling
choice and must not be interpreted as instrument noise. The sparse-data exact
posterior is reconstructed with GPyTorch for all delivered predictions and
uncertainty plots. The differentiable calibration objective uses the same RQ
covariance and a Cholesky solve. Bounds, optimizer attempts, rejected proposals,
before/after scores and states are retained. Original models are preserved when
there is no trustworthy reference or no converged improving update.

The initial experiment, its negative results, and all its plots remain in their
original output folders. Refinement writes new folders with the same paired
Code 11/GPyTorch contour and SLE plotting scheme. Physical SLE errors and phase
curve failure flags remain separate from the calibrated contour objective.


Mean-only reference calibration does not identify the absolute covariance scale,
or the split between White and Gaussian likelihood variance. The displayed
standard deviations are conditional on the chosen parameterization; they have
not been calibrated against experimental errors and must not be interpreted as
validated uncertainty bounds. The contour objective matches means only, not
Code 11 predictive standard deviations.
