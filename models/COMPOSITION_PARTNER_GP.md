# Composition and partner GP comparison

Run in the existing eutectics environment:

    python -B data_processing/compare_composition_partner_gp.py --workers 2

Resume a partial run with --output <existing-run-folder> --resume.
Outputs go to a new directory under data/output/20261201. No source workbook,
existing fitted model, Code 11 benchmark, or prior uncertainty output is edited.

## Input and target contract

There is one GP per pure primary compound, with primary mole fraction x_i and
partner information. Identity mode retains a categorical private correction
for each training partner plus a common shared composition function.
Descriptor mode multiplies the shared composition covariance by the existing
RBF kernel on training-scaled calculated partner molar refractivity. No new
descriptor is introduced and partner identity is not treated as an ordinal
continuous variable. Unseen partners have no fitted private correction.

Temperature does not enter any private/shared kernel or descriptor scaler.
The public method predict_x takes composition and partner information only.
An adapter discards the T column passed by legacy plotting helpers. Packed
tensors contain x_i, virtual-constraint precision count, task ID and scaled
descriptor; the precision count is noise metadata, not a kernel feature.

Targets are the same central SLE-inferred ln(gamma) values as in the retained
x,T comparison. Observed SLE temperatures are still used to infer those labels
under the existing pure-solid constant-Hfus equilibrium assumption. This is a
temperature-independent activity-coefficient approximation, not removal of
temperature from thermodynamics. No mixture-temperature uncertainty is added.

## Training and coincident anchors

The exact experimental row selections and the designated held-out chemical
system are preserved. No held-out values, reference contours or held-out
metrics are used for fitting or tuning. The original rows are snapshotted.

Without a T input, each branch's 100 virtual x=1, gamma=1 rows become coincident.
They are compressed to one zero target with unchanged total Gaussian precision:
the fixed independent white-plus-likelihood variance is divided by the count.
This is algebraically equivalent conditioning, not 100 new experiments or
a reweighting of selected experimental observations. Experimental rows stay
separate. Both raw and compressed conditioning tables are saved.

Each private 1D rational-quadratic kernel is fitted on training rows by penalized
marginal likelihood. Log variance, log lengthscale and log alpha have zero-mean
normal priors with SD 3, 1.5 and 1.5, respectively. Composition is 2*x_i-1.
Fixed likelihood variance is 1e-6 and latent white variance 1e-8, matching the
explicit small-noise convention rather than learning sparse-point noise.
Three training-only lengthscale starts are 0.1, 0.5 and 2; finite best iterates
and all optimizer statuses are recorded.

These private kernels are shared between the identity and descriptor fits
for each point budget. They are then frozen while the existing sharing
fraction and descriptor-lengthscale fitting routine is used: rho in [0,0.5],
half-normal rho scale 0.15, log descriptor-scale Normal(0,1), descriptor-scale
bounds [0.1,4]. Model selection is not repeated based on evaluation scores.
The retained 2D fits are not changed. This is a retrained 1D alternative, not
a claim that only geometry changed while all fitted hyperparameters stayed equal.

## Pure-property uncertainty and SLE

The current comparison is the completed joint Tm/Hfus spread run
data/output/20261201/pure_property_std_092646_565305. Its selected pure-property
means, eligibility, between-source SDs and 512 compound-wise draws are reused.
Tm/Hfus independence and positive lognormal input laws are the same assumptions.
Shared errors across a primary's partners are retained. Kernels are fixed during
post-fit propagation; property SD and conditional GP latent SD remain separate.

With l(x,j)=ln(gamma), equilibrium is solved as

    T = 1 / [1/Tm - R/Hfus * (ln(x_i) + l(x_i,j))].

A nonpositive or nonfinite denominator has no finite positive-temperature
solution and stays missing. There is at most one positive root per branch/x.
Pure endpoints retain Tm exactly. The same property draw changes inferred
training labels and the SLE equation; virtual gamma=1 labels stay zero.
SLE envelopes include property spread but not GP function draws.

## Comparisons and limitations

Each branch gets a three-model contour figure: Code 11, retained GP(x,T,partner),
and new GP(x,partner), with separate conditional latent SD and pure-property
SD rows. The no-T surfaces are invariant along the temperature axis. Common
mean/SD color scales can saturate; complete values remain in CSV.

Phase figures retain the original Code 11 curve and current model curve and
property envelope, then add the new curve and its property envelope. No
current comparison artifact is overwritten. Identity and descriptor variants,
and one- and two-point budgets, have separate folders.

Primary liquidus scores use the same stored 101-point composition grids and
interpolation at observed compositions for all models. Exact algebraic
new-model predictions at observed x are saved as a separate diagnostic.
Selected observations, unselected compositions in known systems and the
held-out chemical system are distinct score groups. Missing predictions are
counted; finite-only scores are explicitly labeled and the complete RMSE stays
missing if any prediction is missing. Code 11 optimizer-warning strata are also
saved. Code 11 used local points in the designated held-out system, whereas
partner-sharing models did not; it is a local reference, not an equivalent
held-out competitor.

The new approximation cannot represent different activity coefficients at
the same x and partner as T varies. Sparse liquidus data mostly constrain a
path, so matching held-out liquidus temperatures does not establish
temperature-independent activity coefficients away from that path.
No new test suite is added or run by this scientific comparison.
