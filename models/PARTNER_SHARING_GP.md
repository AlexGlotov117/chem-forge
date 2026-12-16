# Partner-sharing 2D GP study

Run the requested research experiment from the existing WSL eutectics environment:

    python -B data_processing/run_partner_sharing_study.py --date 20261125

An interrupted run reuses completed stages, saved fitted models, and finished mixture reports:

    python -B data_processing/run_partner_sharing_study.py --date 20261125 --output <existing-output-folder> --resume

The entry point creates four separate folders beneath a new dated study folder:
1. Independent per-mixture/solid-branch GP(x,T), preserving the previously fitted
   GPyTorch and Code 11 benchmark artifacts.
2. One model per canonical primary compound, with a common latent 2D response
   and an independent 2D correction for each partner.
3. The same structure with partner correlation given by an RBF kernel on one
   predeclared descriptor: RDKit Wildman-Crippen calculated molar refractivity.
4. Evaluation of locked models against liquidus observations and Code 11,
   separating selected compositions, unselected compositions, and the designated
   held-out chemical system.

Both one-point and two-point selections are retained for every stage. The
source stage folders and independent benchmark folders are explicit in SOURCES.
Source data, original model implementations, and existing results are untouched.

## Statistical contract

For a primary compound and partners j,k, the smooth covariance is

    (1-rho) delta(j,k) K_private_j(z,z')
      + rho sqrt(v_j v_k) K_shared(z,z') K_partner(j,k)

where z=(primary mole fraction x_i, temperature/K). Both coordinates are retained;
there is no PCA, path rotation, temperature removal, or descriptor multiplication
by composition. The private RQ kernels, White variances, and Gaussian noise are
frozen at the existing independent GPyTorch fits. rho=0 recovers the independent
statistical model in exact arithmetic. Each partner retains at least half its
private smooth covariance because rho is bounded to [0,0.5].

The shared RQ geometry uses the geometric median of numerically usable training
fits, converted to common coordinates. Scaling uses selected training inputs and
their original anchors only. Per-primary sharing is rank one with equal
standardized loadings. The identity stage learns no unrestricted task covariance
matrix. The descriptor stage replaces the constant partner covariance by an RBF
on training-minmax-normalized calculated molar refractivity. Complete recorded
partner SMILES, including counterions, supply the calculated descriptor.

Only rho and the optional descriptor length scale are optimized. The objective
is training negative log marginal likelihood plus a half-normal shrinkage penalty
on rho (scale 0.15) and a Normal(0,1) penalty on log descriptor length scale.
Three predeclared starts (rho=0,0.05,0.2), including the zero-sharing objective,
are retained. No Code 11 contour values, unselected experimental targets, or
designated held-out-system targets enter the sharing objective. The covariance
hyperparameters are empirical Bayes estimates; baseline posteriors are not used
as new priors or pseudo-observations. Targets enter Gaussian conditioning once.

The covariance is implemented with GPyTorch kernels and an ExactGP container.
Conditioning uses explicit float64 Torch Cholesky solves after diagonal
whitening, to avoid silently applying a backend default jitter. If numerical
rescue jitter is needed, its normalized magnitude is stored. Optimizer failures,
ill-conditioned source references, missing roots, and ambiguous roots are exposed.

## Thermodynamic and evaluation contract

Training targets are SLE-inferred ln(gamma), not directly measured activity
coefficients. The original assigned pure-solid equilibrium, constant fusion
enthalpy and no heat-capacity correction assumptions are unchanged. Source pure
properties and their literature/estimated provenance are copied alongside each
stage. Per-primary properties may vary across source mixtures; they are not
silently reconciled.

Each training partner receives the original Code 11 100 gamma=1 anchors at
x_i=1 across that mixture's ideal-liquidus temperature range. The designated
held-out mixture contributes neither experimental rows nor virtual training
anchors. Its private correction has zero posterior mean and training-median
prior parameters. Shared transfer can provide a prediction; the identity stage
has no chemical means to distinguish one unseen partner from another.

Code 11's held-out-system panels were locally fitted to that system in the
earlier benchmark. They are labeled local reference fits, not out-of-system
predictions. Stage 1 does not claim an independent-model generalization
prediction for that system.

The three conditioning panels use the SAME fitted covariance to isolate target
conditioning. The unconditioned panel is benchmark-informed and is not a genuine
prior specified before hyperparameter learning. The original benchmark reports,
including earlier plotting conventions, remain copied in the stage-1 folder.

Primary reported liquidus error comes from the implicit phase curve evaluated
at each observed composition, using the original 101-composition/501-temperature
bracket grid and continuation from the pure endpoint. The original
temperature-conditioned SLE diagnostic is also reported separately. Missing
predictions are retained and counts are explicit; aggregate RMSE is not computed
by dropping failures. Code 11 contour similarity is a secondary diagnostic.
Some source pure-property estimates use full observed branches; therefore errors
on unselected compositions do not constitute completely independent validation.
The designated holdout has also been inspected during earlier experiments.

Conditional latent GP SD includes White variance and excludes Gaussian
likelihood. Measurement, processing, and pure-property uncertainty are not
newly propagated and should not be equated to these SD values. Calculated molar
refractivity is a structural proxy, not measured interaction chemistry, and its
fragment approximation is limited for ionic species. Descriptor collisions and
out-of-training-range inputs remain visible in the stored inputs.

No test suite is added or run. Running this entry point performs the
user-requested research experiment and generates its scientific reports.

## Completion audit

After all stages finish, check artifact completeness and preservation of the
Code 11 numeric references with:

    python -B data_processing/audit_partner_sharing_study.py <existing-output-folder>

The audit records sparse-point counts, anchor counts and temperature coverage,
Code 11 checksums, PNG integrity, required grids/tables, and local report links.
It writes completion_audit.json and completion_counts.csv. This checks that the
requested experiment was completed; it does not establish predictive validity.

The ExactGP FixedNoise likelihood container can emit a rounding notice for
archived values just below its 1e-6 default floor. The explicit conditioning
solve uses the original frozen noise vector stored in the kernel, not that
container's rounded values. These notices are distinct from optimizer failures.
