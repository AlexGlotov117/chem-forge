# Pure-property source-spread propagation

Run with the existing eutectics environment:

    python -B data_processing/propagate_pure_property_std.py --samples 512 --workers 2

Resume with the same arguments plus --output <existing-folder> --resume.
Results go to a new folder under data/output/20261201. Neither source workbook,
previous uncertainty runs, central activity targets nor Code 11 benchmarks is
overwritten. No mixture-temperature or composition uncertainty is added.

## Eligibility and meaning

Fusion-enthalpy SD comes only from the averaged workbook's recorded
Between-Source Sample SD, requiring positive spread, at least two distinct
numeric literature records and two nonblank source strings. The selected
property must be literature-sourced and its central value must match the mean
associated with that SD. Both means and SDs are converted from kJ/mol to J/mol.
Missing SDs and single-source values stay unassigned. Generic Value Uncertainty
is not reclassified as SD. Melting-point eligibility reuses the prior reader.

The SD describes disagreement between recorded sources, not an instrument
standard deviation, standard error, or independent error at each composition.
It is not divided by sqrt(n). Some recorded Hfus sources are SLE-derived or
other estimates, rather than direct calorimetry; original source descriptions
are exported intact. This calculation does not adjudicate their independence,
source quality, polymorphism, or whether they should be pooled scientifically.

No joint Tm-Hfus covariance is supplied. Tm and Hfus are assumed independent
within a compound, and different compounds are independent. Each property is
drawn once per compound and shared across all partners, budgets, GP labels and
the SLE equation. These assumptions are explicit sensitivity-model choices.

## Thermodynamic targets

For fixed observed liquidus temperature T and primary-component mole fraction x,

    l = ln(gamma) = H/R * (1/Tm - 1/T) - ln(x).

This is an inferred activity coefficient under the existing pure-solid
equilibrium and constant-fusion-enthalpy approximation, not a direct gamma
measurement. No fusion heat-capacity correction is introduced.

First-order propagation, under the independence assumption, is

    var(l) = (H/(R*Tm^2))^2 var(Tm)
           + ((1/Tm - 1/T)/R)^2 var(H).

Both contributions and their sum are stored. Approximate gamma variance is
gamma_central^2 times this first-order ln(gamma) variance and is labeled as
first-order, not as an exact gamma variance.

For consistency with the prior Tm analysis, positive lognormal property input
laws are matched to recorded arithmetic means and SDs. Distribution shape is
an assumption; source SD does not establish it. Tm draws retain seed 20261130;
the independent Hfus generator uses seed 20261201. All draws are exported.

Let U=1/Tm, dU=U-1/Tm0, dH=H-H0. Any propagated conditional mean change is

    delta = a*dU + b*dH + c*dU*dH.

For an activity target, a=H0/R, b=(1/Tm0-1/T)/R, c=1/R when both
properties have supported spreads; coefficients involving unsupported
properties vanish only for this conditional sensitivity calculation.
For a fixed-kernel GP, each coefficient is propagated through K(q,X) C^-1.
Virtual gamma=1 labels have zero coefficients and remain zero.

Writing u=E[dU], v=var(U), w=var(H), the exact ln(gamma) response moments are

    E[delta] = a*u
    var(delta) = a^2*v + (b+c*u)^2*w + c^2*v*w.

The three nonnegative terms are an orthogonal Tm, Hfus, and interaction
decomposition. The Hfus term uses the mean inverse Tm under the input law;
the separate first-order columns use the original central Tm. Thus a small
difference between the Hfus terms is expected. With m=E[Tm], s=SD(Tm),

    u = (s/m)^2/m
    v = ((1+(s/m)^2)*s/m^2)^2.

The full correlated target covariance is exported as an NPZ matrix with an
explicit CSV row index. Its diagonal equals the exact target variances;
cross-partner and cross-composition covariance for the same compound is
retained. Pairs involving wholly unsupported targets stay NaN. Zero
cross-compound entries apply only to supported targets under independence.
No diagonal independent target-noise approximation is injected into GP fitting.

Gamma percentile intervals come from joint shared input draws, exponentiating
ln(gamma) percentiles. Exact gamma moments are not claimed under these
positive input laws. Original gamma/ln(gamma) central columns are preserved;
nonlinear marginal mean shifts are stored separately.

## GP and phase reporting

Retained identity-sharing and descriptor-sharing fits are loaded without
training or changing their noise, kernels, scalers, anchor locations or selected
observations. The 1-point and 2-point budgets and designated holdout are retained.
Fixed-kernel GP latent variance is separate from property-induced variance;
their sum is the conditional marginal variance under this sensitivity model.
No uncertainty-aware hyperparameter refit is performed.

SLE envelopes use the same property draws in inferred targets and the
thermodynamic equation. GP function draws are not included. Root continuation
uses the existing base temperature nodes and appends nodes for wide Tm draws.
Central Code 11 and retained GP curves remain visible. Root coverage,
multiplicity and central reconstruction differences are reported. Intervals
from resolved draws are literature-property sensitivity envelopes, not
calibrated total predictive or measurement confidence intervals.

Unsupported property contributions are held fixed only for this analysis.
Blank SDs do not assert that those properties are physically known exactly.
