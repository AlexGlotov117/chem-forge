# Step 1 with explicit pure-melting training data

Run in the existing eutectics environment:

    python -B data_processing/repeat_step1_with_pure_temperatures.py --workers 2

Resume with --output <run-folder> --resume. A new dated output folder preserves
the original four-stage study and all Code 11/activity-model comparisons.

## Requested change

The original step 1 used only branch-assigned SLE temperatures. This repeat
adds explicit pure-Tm observations to its fitting vector and refits the same
GP covariance and hyperparameters. It does not add a thermodynamic mean,
fusion-slope prior, max-likelihood minimum constraint or phase coordination.

There is one expert per compound. Inputs remain own-compound mole fraction
and other-compound identity/descriptor; each expert fits its own solid branch.
A pure point is added only at the expert's own x_i=1, never at the partner's
pure endpoint in that expert. The partner's expert handles that other end.

All 253 assigned training-mixture temperatures are unchanged. The 30 training
minimum points retain unknown solid identity and remain unfitted, as in
original step 1. No endpoint task copies or mixture-temperature observations
from the designated held-out mixture enter optimization. Pure data available
in training tasks can transfer through the compound expert. Predictions at
unseen partner tasks, including their endpoints, retain model uncertainty;
an unobserved private partner correction has not been fitted.

## Pure endpoints and provenance

Eighteen of the nineteen experts have positive, consistent, literature-sourced
pure melting-point values. Each is represented once in every existing
training partner task so the corresponding curve sees its own pure endpoint.
These are copies of one property datum, not new independent measurements.

The TMA bromide melting point in the urea mixture is inherited from quadratic
SLE extrapolation. It is not independent measured/literature pure data and is
excluded from fitting. It remains a flagged reference in plots and tables.
No source value or observation label is changed.

The fitting-observation CSV distinguishes assigned_branch_temperature from
pure_melting_training_observation and retains source identity and uncertainty
status. The optimizer, target vector and Gaussian conditioning all include
the added pure observations. The original SLE-only mean, 100 K scaling,
Matérn-5/2 shared/private kernel, priors, three starting lengthscales and
statistical nugget are retained.

## Supported source uncertainty

Use only the previously supported recorded Between-Source Sample SD for
TBABr, TEABr, TMACl, TPACl and urea. This describes literature disagreement,
not an experimental mixture-temperature SD or standard error of the mean.
It is not divided by sqrt(n).

For a compound with source SD s, pure endpoint observations across all its
partners have the common source-error covariance

    N_pure = s^2 * 1 * 1^T,

in K squared. They do not receive independent source errors. Repeated copies
therefore do not manufacture increasingly precise literature values.
Source means and source SDs remain unchanged in the exported provenance.
Different compounds remain independent because no joint source covariance is supplied.

Other literature endpoints have no supported source SD. Their SD fields stay
missing and they are held fixed only for this conditional comparison.
This is not a claim of physically exact melting temperatures. The existing
0.1 K numerical/statistical GP nugget stabilizes all rows and is not a
substitute source SD or an assigned mixture-temperature uncertainty.
Narrow endpoint GP bands for these cases are conditional on that fixed value.

The latent posterior and its error budget separate process, numerical
regularization and pure-Tm training-source contributions. Do not add the
source SD to the latent posterior a second time. Posterior endpoint SD can
differ from source SD because mixture observations and the GP covariance
also condition the endpoint prediction. Input source SD itself is unchanged.

A Gaussian observation with a supplied variance is mathematically equivalent
to soft boundary conditioning. Calling it fitting data does not create a
different Bayesian rule. Relative to the old stage 2, the substantive change
is inclusion of all eighteen eligible literature compounds, including those
whose SD remains unassigned; old stage 2 used only the five supported-SD
compounds. The repeat also uses the original step-1 fitting starts.

## Results and limitations

Identity and descriptor variants have separate model states, fitting tables,
pure-endpoint residuals, phase curves, temperature-gap maps, expert-by-partner
plots and before/after comparisons. Pure-Tm markers and one-source-SD error
bars are shown explicitly. Unknown source SDs and excluded extrapolated
endpoints have different labels. Original step 1 remains unchanged.

Mixture branch fits and stable-liquidus fits are reported separately. This
repeat does not coordinate competing branches, so fitting own-branch data
well does not guarantee that the competing branch stays below each observed
stable-liquidus temperature. Training diagnostics are in-sample; the
designated chemical-system holdout remains independent of mixture fitting.
Code 11 and prior activity models retain their original sparse training
budgets and are reference comparisons with different data amounts.
The temperature-gap maps are display T minus predicted liquidus, not new
activity-coefficient contours or a temperature input to the GP.

No test suite is added or run.
