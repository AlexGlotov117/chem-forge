# Direct SLE-temperature GP comparison

Run in the existing eutectics environment:

    python -B data_processing/compare_direct_liquidus_gp.py --workers 2

Resume with --output <run-folder> --resume. Results go to a new dated output
folder. Source workbooks and all previous comparisons remain unchanged.

## What the new model predicts

The target is observed liquidus temperature, in kelvin. No gamma, ln(gamma),
fusion enthalpy, or SLE inversion enters the new model. Composition and partner
information enter covariance; observed mixture temperature is only the target.

The model predicts a complete liquidus curve rather than one metastable solid
branch. Both branches' existing selected observations enter the same task.
This uses the same unique experiments as the activity models: one or two
points per original branch, hence normally two or four observations per
training mixture. No new experimental selections are made.

Use the original stored component ordering. Component 1 (zero-based index 0)
is the primary, x=x1 is its mole fraction, and component 2 is the partner.
There are six primary-compound groups in this dataset. Each primary has one
GP shared across its partners. No orientation averaging and no maximum of
two separately fitted branches is needed. This full-curve architecture
differs explicitly from the per-solid activity model.

Identity mode has categorical private partner corrections and a common shared
composition function. Descriptor mode additionally uses the existing RBF
covariance on training-scaled calculated partner molar refractivity. Private
partner identity remains in the descriptor-sharing architecture, as in the
current benchmark. No new chemical descriptor is introduced.

## Pure endpoints and mean function

The gamma=1 virtual rows are not SLE-temperature observations and are excluded.
Instead, each training mixture receives one pure-melting constraint at x1=0
and one at x1=1 using the same source pure-property means as the comparison.
They are labeled pure_melting_endpoint, not experimental observations.
Source types are retained: the tetramethylammonium bromide endpoint in the
urea mixture is an inherited quadratic SLE extrapolation, not a literature
measurement. It receives no assigned SD. This prior can carry information
from the earlier property-curation data; these scores are conditional on the
same fixed benchmark properties, not a from-scratch sparse-data evaluation.
No endpoint rows from the held-out system enter fitting.

The prior mean is the linear connection of known endpoint temperatures,

    m(x1) = x1*Tm_primary + (1-x1)*Tm_partner.

The GP conditions on (T_observed-m(x1))/100 K. Subtracting this known boundary
mean and scaling the temperature target are numerical/mean-function choices,
not an activity-coefficient transform. Known pure Tm is boundary metadata,
not an observed mixture-temperature predictor. The same pure-property
availability as the activity benchmark is assumed for an unseen partner.

Private 1D RQ kernels are fitted by training-only penalized marginal likelihood
and frozen for the existing partner-sharing fit. Log variance, lengthscale
and alpha have normal prior SDs 3, 1.5 and 1.5, respectively; three initial
lengthscales are 0.1, 0.5 and 2. Sharing rho has the existing [0,0.5] bounds and
half-normal scale 0.15; descriptor-scale prior and bounds are unchanged.
Neither reference surfaces nor held-out errors are used for fit selection.

Scaled likelihood variance 1e-6 (0.1 K SD) and white variance 1e-8 (0.01 K SD)
are fixed numerical/statistical regularization. These do not assign an
experimental mixture SLE-temperature uncertainty or a source-reported SD.
Optimizer flags and exact selected-temperature residuals are saved.

## Pure-property uncertainty

Only pure melting-point uncertainty affects this direct model. Fusion
enthalpy does not enter its mean, labels, endpoints or predictions.
Eligible between-source Tm SDs, positive input laws, 512 shared compound-wise
draws and source eligibility are reused from the retained comparison.
Unsupported SDs stay unassigned; no mixture-temperature/composition
uncertainty is added. Different pure compounds are independent under the
same stated assumption as the previous run.

Changing a pure Tm changes both the endpoint targets and the prior mean.
At the pure endpoints, the residual target remains zero. At a fixed
experimental SLE temperature, the residual changes by minus the mean change.
For w_c(x), the coefficient of pure compound c in the linear mean, the exact
fixed-kernel response is

    dT(q)/dTm_c = w_c(q) - K(q,X) C^-1 w_c(X_experimental).

The saved response coefficients preserve common errors across all mixtures
involving a pure compound. Direct-temperature predictions are affine in
pure Tm at frozen kernels, so property variance is the sum of coefficient
squares times the assigned variances. Shared draws provide the percentile
envelopes. Conditional GP latent variance is reported separately; their
sum is also stored without presenting a Gaussian interval as an exact
total predictive interval. Nonpositive predictions/draws are reported,
not clipped or silently discarded.

## Comparison and plots

Code 11 and the retained GP(x,T,partner)->ln(gamma)->SLE are loaded unchanged.
The one- and two-point experiment budgets and held-out chemical system are
unchanged. Code 11 used local selected data in the held-out system, whereas
partner models did not, so it is a local reference there.

Primary metrics use the same 101-point composition curves and interpolation
at observed compositions for all methods. Exact direct predictions at the
observed x are a separate diagnostic. Selected, unselected known-mixture and
held-out-system results are separate. Code 11 warning strata and finite
prediction counts are retained; no missing predictions are hidden.

Phase plots show all three models and observation residuals. GP and property
uncertainty bands have separate labels: the retained activity-model property
band includes Tm and Hfus, whereas the direct-model property band includes Tm
only. Pure endpoint/mean uncertainty is not experimental mixture noise.

The additional x,T contour figure shows the signed distance

    display T - predicted liquidus T(x),

in kelvin for every method. The black zero contour is the predicted phase
curve. Display T is a plotting axis, not a GP input. These are temperature
gap maps, not activity-coefficient contours or a second learned temperature
coordinate. Previous activity contours remain accessible in their original
folders.

The comparison changes the target, full-curve pooling and prior mean together.
It evaluates the explicitly specified direct model, not the isolated causal
effect of changing a target transform. Good liquidus fits do not identify
activity coefficients or establish correct off-path thermodynamics.
No test suite is added or run.
