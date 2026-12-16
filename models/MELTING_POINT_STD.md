# Recorded melting-point standard deviations

This opt-in experiment uses only the existing Between-Source Sample SD in
pure_component_literature_averaged.xlsx. At least two distinct numeric literature
records and source strings are required, and the selected SLE melting-point mean
must match the catalog mean. A single source's generic Value Uncertainty is not
assumed to be a standard deviation. Missing and single-record SDs stay blank.
No source workbook, stored observation, prior benchmark or central fit is edited.

The current SLE dataset qualifies tetrabutylammonium bromide, tetraethylammonium
bromide, tetramethylammonium chloride, tetrapropylammonium chloride and urea.
Other catalog compounds can qualify but have no current SLE mixture.
The input SD describes literature disagreement; it is not an instrument SD or
standard error. It is not divided by sqrt(number of records).

Run in the existing eutectics environment:

    python -B data_processing/propagate_melting_point_std.py --samples 512 --workers 2

Resume a partially completed run:

    python -B data_processing/propagate_melting_point_std.py --output <run-folder> --resume --samples 512 --workers 2

## Correlated target and phase propagation

At fixed Hfus and observed binary temperature T,

    ln(gamma) = Hfus/R * (1/Tm - 1/T) - ln(x_i).

A primary's uncertain Tm changes every inferred experimental target of that
primary together. Virtual gamma=1 targets stay at ln(gamma)=0. The same Tm sample
is used across every partner, every model/point budget and the SLE equation.
Different compounds are sampled independently because no cross-compound
covariance is supplied. No independent per-observation Tm noise is injected.

With frozen GP kernels the posterior mean is linear in the training targets.
If b contains Hfus/R on experimental rows and zero on anchors, its exact
conditional response is

    a(q) = K(q,X) C^-1 b
    mean(q | Tm*) = mean(q | Tm0) + a(q) * (1/Tm* - 1/Tm0).

The response includes partner sharing and source Hfus values. It is used in the
same implicit SLE equation with Tm*, accounting for the cancellation near
observed training points that is lost by perturbing only the final SLE equation.
This is conditional propagation with fixed hyperparameters and scalers, not
uncertainty-aware hyperparameter learning or a joint posterior update of Tm.

## Distribution and uncertainty components

A positive lognormal input law is matched to each recorded arithmetic mean and
SD. The distributional shape is an explicit assumption; source SD alone does not
specify it. Latin-hypercube normal scores supply 512 reproducible draws. This
avoids negative kelvin values and undefined inverse-temperature moments of a
normal distribution extending to zero. Wide source discrepancies still produce
wide envelopes and substantial extrapolation.

If c=SD(Tm)/mean(Tm), then

    E[1/Tm] - 1/mean(Tm) = c^2/mean(Tm)
    SD(1/Tm) = (1+c^2)*SD(Tm)/mean(Tm)^2.

Property-induced ln(gamma) SD is abs(a(q))*SD(1/Tm). Conditional GP latent SD is
kept separately. Their squared sum gives the marginal ln(gamma) variance under
this fixed-kernel mixture. Fusion-enthalpy, binary-temperature, processing and
hyperparameter uncertainties are not added. SLE envelopes propagate Tm only,
using conditional GP mean functions rather than GP function draws.

No SD is assigned to excluded compounds. Holding those properties fixed in this
sensitivity calculation does not claim they are physically known exactly.

## Numerical and reporting limitations

The original central curves and Code 11 references are retained unchanged.
The original root-search temperature nodes are kept; extra nodes are appended
when large Tm draws need a higher domain. Reconstruction on that extended domain
is recorded separately, since additional SLE roots can change continuation.
Missing roots and multiplicity are exposed. Envelopes are computed from resolved
draws, with coverage reported at every composition; incomplete coverage is marked.

These are literature-property sensitivity envelopes, not calibrated measurement
confidence intervals or total SLE predictive intervals. The retained frozen
models are used because the newer adaptive fits had unresolved phase-curve
pathologies. This experiment does not select or retune a model using holdout
results. Source SDs for multi-source means remain descriptively labeled in the
unchanged workbook.

Guidance on correlated inputs and propagating specified input distributions:
https://doi.org/10.59161/JCGM101-2008
