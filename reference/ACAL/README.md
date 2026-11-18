# Original Abranches experimental SLE reference

Source: https://github.com/MaginnGroup/ACAL
Paper-era commit (default): `cbb5a5fc9a8eb1c0bb6d1620959aaf12138acad7`
Current-source commit: `339eef3b5b052f31a7d4991963202138c3694c83`
Paper: https://doi.org/10.1002/aic.18141

`Code/11_AL_Binary_SLE_Experimental.py` and `Code/lib/*.py` are unchanged
upstream files at the current-source commit. The historical script is preserved
byte-for-byte as `Code/11_AL_Binary_SLE_Experimental_2022.py`; its original name
in the 2022 commit is `11_AL_Binary_SLE_Experimental.py`. The library files are
identical at both commits. The 2024 script changes branch assignment and mirrors
the observed branch when the other branch has no observations. The default
reproduction uses the original 2022 script, before those changes.
`UPSTREAM_README.md` is the upstream citation. Numerical equality to the
published figure is not assumed: package versions and optimizer diagnostics
are saved with each run.

Run from the repository root:

```bash
conda run --no-capture-output -n eutectics python -m data_processing.run_abranches_sle_reference
```

Use `--revision current` to run the version with the 2024 edits instead.

For a completed run, isolate posterior calculations from optimizer outcomes:

```bash
conda run --no-capture-output -n eutectics python -m data_processing.sle_backend_diagnostics data/output/YYYYMMDD/abranches_sle_RUN
```

This exports `shared_parameter_backend_diagnostics.csv` using the saved
GPyTorch fit parameters in both backends, without changing either independently
fitted curve. The tiny common noise/white floors used for positive parameter
transforms are recorded in the CSV.

The runner executes the actual upstream script once for each built-in system:
ChCl/urea, thymol/menthol, and thymol/TOPO. An AST configuration override selects
the system; scientific statements and library functions remain upstream code.
Interactive displays and progress bars are suppressed, every training fit
is recorded, and the original posterior's `predict_f` is compiled with
`tf.function` to accelerate scalar solver calls. The NumPy and TensorFlow seeds
are 42 (upstream NRTL uses random
initialization). The original GPflow active-learning loop selects points and
assigns branches. Its original seven-parameter NRTL fit and thermodynamic solver
are used without replacing them with the previous repository NRTL model.

Our independent GPyTorch component GPs receive exactly the final upstream
training matrices, gamma targets, 100 virtual endpoint points per component,
and the upstream scaler. They use only x1 and temperature, with zero mean,
isotropic RQ + White, learned Gaussian likelihood, float64 and L-BFGS-B.
Predictions use the latent posterior, gamma=exp(mu), and sigma_gamma=gamma*sigma.
Endpoint points are observations subject to the model's noise terms, not hard
constraints. Each GP backend fits its own hyperparameters. Optimizer status and
hyperparameters are exported so numerical differences remain visible.
The GPyTorch optimizer rejects nonfinite or numerically non-positive-definite
line-search proposals. If it reports failure, the best finite evaluated iterate
is retained and explicitly flagged in the parameter export; this does not
constitute optimizer convergence. Upstream convergence warnings remain in logs.

The shared upstream SLE solver assumes simple eutectic behavior, immiscible pure
solids and negligible heat-capacity correction. It includes the upstream
solid-transition term if applicable. No chemical encoding or mixture pooling is
used. This first comparison replays the original AL training set in GPyTorch;
it does not run a separate GPyTorch acquisition campaign.

Each dated output contains a separate temperature-versus-composition plot for
each system (PNG/PDF), plus separate ideal and post-AL-step plots. The progression
overlays experimental data, final original NRTL, and each GP's phase curve as
AL points accumulate. It also saves selected points in acquisition order,
training matrices, exact NRTL fit data, properties, parameters, versions and
source hashes. Temperature errors for unselected AL-pool points are diagnostic,
not blind validation scores. Pure endpoints come from the upstream property
table. Uncertainties for the experimental data are not given.

The NRTL curve comes directly from the upstream seven-parameter
`NRTL_Binary_fit` and `NRTL_Binary_getGamma` functions. The fit uses the activity
coefficients inferred from the final AL-selected points, not every experimental
point. With two or three selected points total, the seven parameters are weakly
identified. The original script uses one random initial value for six
parameters, Nelder-Mead, bounds of +/-1e6 for the first six values, and alpha
between 0.1 and 0.6. The initial alpha is zero despite its bound, which produces
SciPy's "initial guess is not within bounds" warning. See each system's
`nrtl_fit_data.csv`, `nrtl_parameters.csv`, and `system_config.json`.
Diagnostic temperatures are interpolated from the original 101-composition
liquidus grid at the experimental compositions.

The extra reference dependencies are in `requirements-reference.txt`; the main
workflow also uses the repository's NumPy, SciPy, pandas, matplotlib,
scikit-learn, PyTorch and GPyTorch packages. TensorFlow 2.15 requires NumPy <2.
