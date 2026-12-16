# Reproducible SLE research milestones

The repository is a master research workspace. The two supported milestone suites are below. Historical exploratory scripts remain available; a publication release is still a separate scientific decision. The joint model is operational but has biased property inference and under-calibrated intervals.

## Environment

Use Python3.10. `environment-sle.yml` and `requirements-sle.txt` record the observed working numerical environment. For the pinned Code11/GPflow comparison, additionally install `requirements-reference.txt` (TensorFlow2.15.1, GPflow2.9.2). The original `environment.txt` is retained as a legacy CEA environment; it does not describe these runs. Creating a new environment from these specifications has not been verified. The verification report records the actual existing environment used.

## Run both milestones from the repository root

```bash
python -B workflows/run_milestones.py --milestone all --output data/output/20261216/milestone_verification --draws 32 --workers 2 --include-reference
```

Use a new output folder for every fresh verification. The wrapper refuses an already completed verification. It logs every command and exit code, fits without historical model caches, preserves model diagnostics, and writes `REPORT.md`, `verification.json`, and an HTML result index. Runs may take several minutes. Thirty-two draws are an integration/assessment setting, not a publication-level calibration study. Omit `--include-reference` when the optional GPflow environment is unavailable; doing so does not verify the upstream reference runtime.

## Milestone1: fitting activity models and reconstructing phase diagrams

- Six local models: constant-tau NRTL, constant-energy NRTL, quadratic-temperature energy NRTL, GP(T) NRTL energies, direct activity GP(x), and direct activity GP(x,T). Each uses two historical observations per solid branch, preserving the sparse split. Seventeen development/validation mixtures are fitted locally; a local fit inside a validation mixture is explicitly not zero-shot prediction.
- Five global ordered-pair models: constant-in-composition energy descriptors, composition-dependent energy descriptors, composition/temperature-dependent energy descriptors, direct activity composition/descriptors, and direct activity composition/temperature/descriptors. These use119 observations in14 training mixtures; three validation mixtures/25 observations are predicted without mixture fitting.
- Conventional comparison: direct SLE-derived activity points and NRTL constant-tau, constant-energy, and seven-parameter quadratic-energy fits, with fixed inputs versus source-perturbation uncertainty. Verification limits this descriptive all-points-fit study to the17 allowed development/validation systems. The default historical runner still supports its original30-system study.
- Optional upstream comparison: the pinned paper-era Abranches Code11 GPflow code and matched GPyTorch backend for its three built-in systems. Original source and provenance remain under `reference/ACAL/`.

These are distinct experiments with different training scopes. Do not pool their scores or call in-sample curves evidence of chemical-system generalization. Frozen branch labels, minima exclusions, source uncertainty, component ordering and chemical-system roles are retained. The reserved four primary systems are not fitted or evaluated by the verification wrapper.

## Milestone2: shared pure-property/activity joint distribution

First rebuild the original option1 baseline (no-feedback control, joint direct activity and GE/NRTL comparator), then rebuild the refined comparison (restored pure evidence, direct-temperature likelihood, cut control, broad-prior control and20 fusion-enthalpy profile fits). Melting temperature and fusion enthalpy remain uncertain correlated shared variables. Formation enthalpy is absent. The refined runner accepts `--baseline` to reference the newly built baseline rather than a dated cached run.

Fresh MAP values are compared with preserved historical results when those files are present. Root closure, invalid training-root counts, profile convergence, source preservation, reports and expected fit counts are checked. Historical results are useful regression references but are not required to run a fresh clone: the original baseline is regenerated first.

## Layout and provenance

- `data/input/`: original literature workbooks and broader source datasets; do not overwrite.
- `data/benchmarks/`: small frozen input contracts, roles, exclusions, source uncertainty and pinned conventional fit seeds, with SHA256/source manifests. These replace runtime dependence on dated outputs for the supported suites.
- `data/output/`: local generated fits, figures, reports and verification logs; excluded from Git.
- `data/archive/`: local verified archives of individually reviewed superseded runs; excluded from Git. Restore a run with `python -B tools/archive_research_outputs.py --restore data/output/20261125/RUN_NAME`.
- `models/`, `encoders/`, `data_processing/`: active and historical scientific implementations; unique code is retained because a weak result remains useful comparative evidence.
- `reference/ACAL/`: pinned upstream source, provenance and optional runtime requirements.
- `__temp__/`: retained legacy entry points, not the supported milestone launch path.

## GitHub preparation

Generated outputs, caches, spreadsheet locks, download-zone metadata, editor settings and local archives are excluded. Previously tracked generated files have been removed from the index only; meaningful local results remain on disk or in the documented archive. Those removals are staged locally, while source/documentation edits remain available for review. No commit, push, remote modification, or history rewrite is performed. Existing Git history still contains earlier generated artifacts; this cleanup does not erase them from historical commits.

Review with `git status`, inspect `git diff` and `git diff --cached`, then decide what to commit yourself. Frozen benchmark inputs and source workbooks are required for reproduction. The code retains the distinction between source values, inferred activity labels and model predictions.

## Historical-version caution

The original cached local hybrid comparison predates the competing-solid branch-identity factors already enabled in the current model before cleanup. A fresh run of current code is therefore not a numerical reproduction of that older objective. Source snapshots and unchanged frozen-input hashes document the distinction; optimizer warnings are retained. The preserved `01_temperature_gp_phase_valid` study is the matching-version local reference: all102 fresh objectives match exactly and optimizer outcomes are unchanged. The recent joint models also have matching implementations and are checked by fresh MAP reproduction.
