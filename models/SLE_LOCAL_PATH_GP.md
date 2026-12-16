# Descriptor-free local path GP

Run `data_processing/compare_sle_path_gp.py --source-run <two-point-run>` in the
existing eutectics environment. The source's exact training rows and pure-anchor
rows are reused, with source-row selection checks. No SMILES, fingerprints,
chemical descriptors, component-name encoding or one-hot mixture inputs enter
the model. Chemical names are used only to index branch membership and reports.

Scale training x_i,T to [-1,1]. Each solid branch's two selected training points
define its local secant in scaled space. Use that secant as the s axis and its
orthogonal complement as n. Keep both coordinates, without whitening. Queries
on that branch use its fixed rotation about a single global training origin.
This is a local straight-path approximation, not a nonlinear curved chart.
The held-out chemical system uses a pooled training-covariance direction for
both branches, as agreed; no held-out observations estimate its direction.
Pure anchors have no mixture-specific path, so use the pooled transform.

Fit a zero-mean exact GP for ln(gamma) using the existing RQ+White kernel,
likelihood and optimizer. Give the path kernel two independent length scales
and a soft log-ratio prior:

    log(l_n / l_s) ~ Normal(log(3), 1).

The learned scales may violate l_n > l_s; this is a preference rather than a
hard constraint. Larger l_n favors smoothness across the path, allowing more
variation along s, and tends to produce bands crossing the path. It does not
guarantee posterior band direction. No derivative information is supplied.
The input trend is not evidence of the ln(gamma) gradient direction.

Controls are descriptor-free isotropic GP(x,T), matching the current base model
architecture, and axis-aligned anisotropic GP(x,T) with no scale-ratio prior.
Previous descriptor-conditioned runs are not fair matched controls. Both modes
retain the source training/evaluation rules: strict chemical-system holdout and
all-systems system-wise diagnostic. Preserve the existing measured-(x,T)
gamma-to-liquidus metric, and additionally report the existing implicit solver's
phase curve at measured composition with finite prediction counts.

Branch identity selects a training-derived coordinate transformation. Although
no chemical feature enters, this is branch geometry context. Different local
rotations alter cross-branch similarities; the exploratory shared-coordinate
assumption is not a thermodynamic equivalence of mixtures. In particular, a
pooled rotation for the unseen system may be inaccurate. Both transformed
coordinates are invertible for a given branch. No sample-specific translation
or coordinate is discarded. Pure anchors remain as originally recorded,
including duplicate points after removing chemical descriptors.

Keep the original pure-property estimates, branch assignments and SLE assumptions.
No new property or experimental uncertainty is introduced. Missing predictions
remain counted. Compare holdout scores and optimizer status together; do not
interpret the soft prior as proof of physical perpendicular gradients.

## Prior and training-stage contours

`data_processing/plot_sle_gp_stages.py --source-run <two-point-run>` plots
three columns for each solid branch: the GP before target conditioning,
a separately optimized anchor-only fit, and a separately optimized fit to
anchors plus the selected experimental training observations. The top row is
mean ln(gamma); the bottom row is latent ln(gamma) standard deviation. Color
scales and physical (x_i,T_K) grids are shared across stages within each figure.
Use `--split all_systems_sparse_fit --system "<system name>"` to display a
system with selected experimental training points. The default strict holdout
plot excludes all target observations from that system from both fits.

This is the descriptor-free path GP, with both s and n retained. The coordinate
map uses training inputs and is identical at all three stages. Thus the first
column precedes target conditioning, but follows training-input geometry
estimation. It uses the existing default hyperparameters (initial length scales
both 1), conditional on them rather than integrating over the soft hyperprior.
Anchor and full fits independently start from the existing initialization;
changes include hyperparameter optimization as well as conditioning. The third
column is the existing all-target fit, not a warm start from the anchor fit.

A zero prior mean and ln(gamma)=0 anchor targets give zero mean in both early
stages. Optimizing on zero anchor targets alone can collapse kernel variance
everywhere: a near-zero SD in that column is an optimization degeneracy, not
physical evidence of certainty far from anchors. SD includes the latent White
kernel and excludes likelihood noise. Measurement/property uncertainty is not
propagated. Warnings, parameters, coordinates, copied training rows, and plotted
surface CSVs are retained with the PNGs in a fresh dated output directory.
Only the recorded virtual anchor points are conditioned on; no analytical
pure-boundary override is applied to these diagnostic surfaces.

## Temperature-spanning virtual constraints (2026-11-25)

The contour and comparison scripts now default to `--anchor-policy reference-span`.
Use `--anchor-policy source` to recover the original single-temperature inputs.
`data_processing/sle_boundary_anchors.py` constructs 100 distinct gamma=1 points
at x_i=1, uniformly spaced over the union of ideal stable-liquidus temperature
ranges for the systems present in that split's training rows. Ideal ranges use
101 compositions, the source run's selected Tm and Hfus, constant fusion
enthalpy and no heat-capacity correction. Held-out mixture observations do not
set the range. The all-systems diagnostic retains its original included rows.

This applies the temperature-spanning principle in local reference Code 11 to
the existing shared descriptor-free GP. It is not a verbatim reference fit:
Code 11 fits separate component GPs and uses each system's ideal range. Here,
chemical identities are absent and identical pure-boundary constraints share
one 100-point grid. Source anchors are replaced in memory; experimental rows,
raw files, source output directories and evaluation splits are preserved. The
manifest records all training-system ranges, the union, count and provenance.
Both current and path GP comparison variants receive the same physical anchors.

The established pooled rotation for virtual anchors is retained. Branch query
rotations remain local, so these shared anchors do not directly condition every
branch's locally rotated pure boundary. This coordinate-context mismatch is a
limitation of the shared path experiment; the new temperature grid does not
resolve it. Anchor-only hyperparameter optimization still collapses variance.
Do not interpret its small latent SD as experimental certainty. GPyTorch's
negative-variance rounding warnings are retained by the stage plotting script.

## All-mixture one- and two-point stage plots

Run `data_processing/plot_all_sle_stages.py --source-run <two-point-source-run>
--points-per-branch 1` (or `2`) in the existing eutectics environment. The wrapper
fits the shared descriptor-free path GP once per stage and plots each eligible
mixture. Each fresh output folder contains two three-stage contour figures per
mixture, individual and combined SLE phase diagrams, surface/curve CSVs, model
parameters, coordinate maps, warnings, a manifest and an `index.html` plot index.
These are all-systems diagnostic fits; they do not replace the strict chemical
holdout evaluation. Experimental points shown in plots include unselected data;
only the selected points condition the full model.

The one-point fit takes representative rank 1 and the two-point fit takes ranks
1 and 2 from the same original source selection and split. Source observations,
properties and branch assignments are shared. Only selected experimental rows
and the 100 virtual pure-boundary anchors enter the fits. The retained one-point
branches use the pooled training-direction fallback because one point does not
define a local secant. Counts are recorded in experimental_training_counts.csv.
The pooled-anchor/local-branch coordinate limitation remains as documented
above. Ineligible mixtures retain their source exclusion reasons in
excluded_systems.csv; no unsupported branch or property value is synthesized.

## Code 11 versus saved shared GPyTorch plots

`data_processing/compare_code11_stage_plots.py --stage-run <stage-folder>` adds
`code11_vs_gpytorch/` beneath a completed one- or two-point stage run. It uses
the local cbb5a5f `mlAux.buildGP` and GPflow for separate component GPs, with
Code 11's RQ+White, log-gamma targets, isotropic scaled overall x1,T inputs,
learned likelihood noise and 100 pure-boundary anchors per GP spanning each
mixture's ideal-liquidus range. The original selected experimental source rows
and pure properties are reused. Code 11's active-learning loop is not rerun.

The saved shared GPyTorch model's contour CSVs and implicit phase-curve CSVs are
reused without refitting. Each mixture receives two component contour figures
(mean ln(gamma) and latent SD, Code 11 beside GPyTorch on common scales) and a
phase comparison showing both stable-liquidus predictions and each model's
component branches. Experimental observations and selected training points are
visible. Numerical surfaces, curves, original Code 11 training inputs, kernel
parameters, fit warnings, runtime versions, coverage and an HTML index are saved.

This comparison changes model architecture, coordinate maps, scaling and anchor
scheme as well as backend. It must not be interpreted as an isolated numerical
comparison of GPflow and GPyTorch. The current shared-path anchor-coordinate
limitation remains visible. Upstream buildGP reports optimizer failure via a
warning and does not return the SciPy OptimizeResult; those warnings are retained.
