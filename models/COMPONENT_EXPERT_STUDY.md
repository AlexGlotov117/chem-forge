# Four stages of symmetric compound-expert liquidus GPs

Run in the existing eutectics environment:

    python -B data_processing/run_component_expert_study.py --workers 2

Resume with --output <existing-folder> --resume. Results live under a new folder
in data/output/20261201, with one folder for each stage and identity/descriptor
subfolders. No previous model, Code 11 benchmark, workbook or source branch
assignment is overwritten. No test suite is added or run.

## Input and data contract

For a binary i+j, expert i receives its own mole fraction x_i and the identity/
descriptor of j, and predicts the i-solid branch temperature in K. Expert j
has exactly the same architecture with roles exchanged. Canonical compound
identity selects an expert; stored component order does not select different
architectures. The existing calculated partner molar refractivity is reused.

The existing benchmark covers 31 mixtures and 19 compounds. The designated
TMACl+TPACl chemical-system holdout is excluded from hyperparameter fits,
thermodynamic-prior decisions based on mixture observations, phase brackets,
and coordination likelihoods. Pure-property information remains available
under the same benchmark assumption as previous models.

There are 253 assigned training-branch points and 30 minimum_unassigned
training observations; the held-out system has 11 observations. The assigned
temperatures are used unchanged, in their original branches. Assignment by
side of the observed minimum is an inherited classification assumption,
not new confirmation of crystal identity. Minimum points keep their
unassigned source label throughout. One legacy single-branch/boundary-minimum
system outside the existing 31-system benchmark is retained in an exclusions
table; a missing branch is not invented.

There are no observed pure endpoints in this curated branch table. Pure
melting-point references must therefore be distinguished from mixture
observations and unconstrained branch extrapolation.

## Model common to stages 1-3

One GP per compound has private partner Matérn-5/2 curves plus a partially
shared composition function. The shared kernel optionally carries an RBF
of training-scaled partner molar refractivity. Partner identity is categorical,
not ordinal. Private corrections vary with composition and can change
curvature. The descriptor variant retains private identity corrections,
matching the existing sharing architecture. A new partner gets a private
prior with median training parameters, no fitted private correction.

Temperature is a target, never an input. Packed kernel rows contain own x,
partner task ID, scaled partner descriptor, and a value/derivative operation
flag. The flag is functional-observation metadata, not a temperature feature. No gamma transformation or SLE
temperature inversion is used. The mean is the expert's training-temperature
mean; residuals are scaled by 100 K. Stage 1 uses no pure-property conditioning.

Private variances and lengthscales, shared lengthscale and sharing parameters
are fitted on training data only. Log variances have SD-3 priors about zero;
log lengthscales have SD-1.5 priors about log(0.25), in mole-fraction units.
Lengthscales are bounded to [0.005,2]. Sharing rho is in [0,0.5] with
half-normal scale 0.15. Descriptor lengthscale has log Normal(0,1) prior
and [0.1,4] bounds. Stage 1 uses three lengthscale starts; stages 2 and 3
warm-start the preceding model and retain the lowest finite penalized MLL
iterate. Optimizer statuses and rescue jitter are exported.

The fixed 0.1 K statistical/numerical nugget is not a source-reported or
assigned mixture SLE-temperature measurement SD. No new measured mixture
temperature/composition uncertainty is added. Posterior envelopes describe
latent model functions under the stated priors, not total experimental error.

## Stage 1: dense component branches

Fit all assigned training data with the symmetric experts. This establishes
whether smooth partner-dependent branches can reproduce the experimental
trends without transforming temperatures through external pure properties.
Unassigned minimum temperatures are not fitted to an invented solid branch.

## Stage 2: supported pure melting-point priors

Add value-function priors at x_i=1 for compounds with a recorded supported
multi-source Tm SD and matching literature central value. Missing/single-source
SDs remain unassigned and get no artificial exact endpoint constraint.
The inherited SLE-extrapolated TMA bromide melting point is not used as a prior.

The same compound's source-property deviation is shared across all partners:
endpoint-prior noise includes sigma_Tm^2 times an all-ones block, rather than
independent repeated source errors. Tiny independent numerical regularization
keeps the Gaussian functional system stable. Only expert i's own endpoint is
conditioned; the other pure endpoint belongs to the other expert.

The functional prior is a Gaussian moment approximation using the recorded
between-source arithmetic mean and sample SD. It is descriptive source spread,
not SEM or SD/sqrt(n), and is not a claim of a literature-specified probability
law. This differs explicitly from the previous frozen-kernel lognormal input
sensitivity runs. The dense data and endpoint prior are assimilated jointly.

## Stage 3: weak near-pure fusion-slope priors

Under a pure solid, a regular liquid activity limit and fixed pressure,

    dT_i/dx_i at x_i=1 = R*Tm_i^2/Hfus_i.

The endpoint and slope relationships are SLE consistency checks; see NIST:
https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927746 (PDF page 39).

A slope prior requires supported matching literature Tm and Hfus spreads,
consistent selected means, and no explicit SLE-derived/estimated fusion value
in the combined citation. Thus TBACl and TEABr fusion means containing explicit
SLE estimates are excluded from these slope priors. Urea and TBABr qualify;
their full citations remain reviewable. This rule qualifies the prior only;
no property source value or scientific label is reclassified or deleted.

The slope central value is R*Tm^2/Hfus. First-order property propagation uses

    ds/dTm = 2*R*Tm/Hfus
    ds/dHfus = -R*Tm^2/Hfus^2.

Tm and Hfus inputs are independent under the same no-supplied-covariance
assumption as earlier runs. Their effects are shared across partners.
Endpoint/slope cross-covariance from the common Tm input is retained.
An additional independent slope-prior model softness of 50% of the slope
keeps the thermodynamic hint weak. This softness is not an invented pure-
property source SD or experimental measurement uncertainty. No global
monotonicity or curvature sign is imposed.

Stages 1-3 export posterior uncertainty budgets for process, numerical/
statistical regularization, Tm prior, Hfus prior and weak-slope-model terms.
These budgets are conditional on fitted hyperparameters.

## Stage 4: phase coordination with unknown solid identities preserved

Freeze all stage-3 hyperparameters. For training mixtures only:

1. Build an intersection bracket from the closest opposing assigned branches.
   Select a stage-3 predicted crossing within it, or the closest predicted
   branches if no crossing exists. Add a soft equality of the two branch
   temperatures there, with 1 K model softness.
2. At every assigned stable-liquidus point, add a soft upper bound requiring
   the competing solid branch not to overtop the observed temperature.
   The probit softness is 1 K and is a model tolerance, not a measurement SD.
3. For each minimum_unassigned observation, use the likelihood
   T_obs=max(T_0,T_1)+regularization, retaining unknown solid identity.

Coordination uses damped expectation propagation (up to 80 sweeps, damping
0.35). Each old Gaussian site is removed before its likelihood is revisited,
so observations are not counted repeatedly. Gaussian intersection factors are
assimilated exactly once before nonlinear site updates; censored Gaussian factors use their exact first two moments. The max-observation factor is partitioned into
the two possible active solids. Within each component it conditions a Gaussian
temperature observation and truncates the active-minus-other difference.
Mixture evidence and first two moments are computed analytically. If a
max-observation site's full EP cavity is improper, fractional EP backtracks
the site power. The powered max likelihood has an exact Gaussian-noise
moment calculation; the site update divides by that power, preserving one
original likelihood factor. This changes the approximation, not the physical
measurement variance or number of observations. Used powers, convergence
metrics and natural site parameters are exported. Moment
projection does not retain the full potentially bimodal distribution.
Factor-local active-solid probabilities are exported for review and do not
replace source assignments. The factor order, convergence changes, skipped sites and damping
backtracks are recorded. The initial single-pass result is preserved for
comparison; its later minimum updates could undo earlier stability bounds.

The finite candidate covariance receives an explicitly reported tiny eigenvalue
floor for numerical stability. Updates transfer to arbitrary expert queries
through the GP cross-covariance. The final posterior couples different compound
experts while preserving their input roles. All candidate requests, brackets,
factor diagnostics and joint moments are saved. The stage-3 base models are
referenced explicitly. No held-out temperatures or branch-bracket observations
enter these updates.

Stage-4 final variance includes joint phase coordination. Its input-budget
columns are explicitly precoord_ diagnostics, not a claim that the original
variance decomposition remains unchanged after nonlinear moment projection.

## Phase curves, uncertainty and evaluation

At intermediate composition, the central stable liquidus is the maximum
of the two expert posterior means, under the existing simple two-pure-solid
assumption. An absent compound's branch at exactly zero fraction is omitted;
no arbitrary zero-kelvin target is invented. Phase intersections and residual
competing-branch violations are reported rather than hidden.

A common composition grid and 512 coherent joint Gaussian function draws per
mixture provide latent-function phase envelopes. Stage 4 includes posterior
cross-expert covariance. Sampling eigenvalue repairs and nonpositive
temperature draws are reported. The posterior mean of the stable maximum is
stored separately from the maximum of branch means; they need not coincide.

Training-branch RMSE and stable-liquidus RMSE are separate. Unassigned training
minima join the likelihood only in stage 4. These are training diagnostics,
not held-out-composition validation. Only the designated chemical-system
holdout supplies independent system-level evaluation here.

Code 11 and previous activity GP curves retain their original sparse 2-point
training; 1- and 2-point source benchmarks are snapshotted. The full-data experts
use more training observations, and every comparison states that difference.
Code 11 was locally trained in the designated held-out system and is a
reference there, not an equivalent held-out competitor.

Every stage has identity/descriptor galleries containing two smooth branches,
stable phase predictions, observation residuals, phase-boundary temperature-gap
maps, expert-by-partner plots, source priors and fit diagnostics. Gap maps show
display T minus predicted liquidus T; display T is not a GP feature.
Solid branch lines indicate the assigned-data span; dotted portions are
extrapolation. Reference optimizer warnings stratify reports and never remove
experimental mixtures. These soft priors make the model thermodynamics-
informed; they do not establish a global Gibbs-energy representation or
Gibbs-Duhem consistency.
