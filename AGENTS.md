# Paper 01 Coding Instructions

## Project purpose

Develop a reproducible, thermodynamics-informed workflow for predicting phase behavior in borohydride-based mixtures. The first target is TBABH/AB. The code should support the minimum viable study while allowing later additions such as chemistry-conditioned activity-coefficient models, 3D descriptors, pure-component property prediction, and NASA CEA calculations.

This is a research codebase. Preserve scientific traceability, uncertainty, and the distinction between measured results, literature values, model-derived quantities, and assumptions.

Treat this directory as the master research repository. It may retain legacy code, exploratory scripts, reusable components, and broader datasets that support the work. The eventual paper release should be a deliberate, focused subset containing only the relevant scripts, configurations, dependencies, and data needed to reproduce the reported results. Keep the paper workflow identifiable and reproducible within the master repository so that subset can be assembled without relying on implicit local state or unrelated legacy files.

## Before changing code

- Inspect the existing repository, instructions, data schemas, and relevant code before editing. Preserve working code and the user's established workflow.
- Make the smallest change that completes the requested task. Do not build speculative abstractions or implement future tiers unless asked.
- Keep model implementations modular so the MVP can run without the pure-property MTGPR.
- Do not add or run tests unless the user explicitly asks for testing or verification. Do not claim that code was tested unless it was.
- Do not silently overwrite source data, raw instrument files, or user-authored documents.

## Scientific rules

- Use consistent units and identify them in stored data and reports. Use mole fraction with an explicit component ordering and basis.
- Keep raw instrument files immutable. Derived files must retain links to their source files and processing configuration.
- Distinguish DSC events: melting/liquidus, glass transition, cold crystallization, and decomposition are not interchangeable labels. Automated processing may propose event locations, but ambiguous assignments must remain reviewable and be flagged.
- Infer activity coefficients from SLE data only under an explicit solid-phase/equilibrium assumption. Record that these are inferred quantities, not direct measurements. Do not use glass-transition or decomposition onsets as SLE points.
- Preserve the uncertainty and provenance of literature pure-component properties, digitized phase-diagram points, experimental observations, and model outputs. Never replace missing values with undocumented guesses.
- Keep measurement uncertainty, processing uncertainty, input-property uncertainty, and GP predictive uncertainty distinguishable where practical; propagate them through thermodynamic calculations.
- The primary endpoint is the TBABH/AB liquidus behavior. Decomposition onset is secondary, glass transition tertiary, and CEA is a later extension.
- Compare the composition/temperature GP, chemistry-conditioned GP, ideal-mixture calculation, and NRTL only on clearly identified data and assumptions. Do not describe one as superior without a fair comparison.

## Experimental design and evaluation

- Treat all TBABH/AB measurements as one cumulative dataset. Each new run should be reusable by every model variant.
- Keep any designated holdout compositions out of fitting, tuning, and acquisition decisions until final evaluation.
- Record active-learning selections, the data available at selection time, model/configuration version, and acquisition rationale. Active learning guides experiments; it is not automatically a novel method claim.
- For cross-mixture evaluation, distinguish held-out compositions within a mixture from held-out chemical systems. They test different forms of generalization.

## Implementation preferences

- Prefer clear scientific Python code and explicit data contracts over a monolithic script. Follow the repository's existing language, style, and dependency choices if already established.
- Use the existing top-level structure where it fits the Paper 01 workflow: activity-coefficient predictors belong under `models/`, SMILES-to-descriptor methods under `encoders/`, and DSC/TGA/MS raw-data conversion and processing under `data_processing/`. Reuse legacy code selectively; do not inherit its assumptions or contracts without checking them.
- Separate instrument ingestion/processing, curated observations, property sources, thermodynamic calculations, model implementations, acquisition, and reporting.
- Keep paper-relevant scripts and their configurations, data inputs, and dependencies explicit enough to extract into a publication release. Avoid making reproducibility depend on untracked files, machine-specific paths, or unrelated legacy workflows.
- Treat measured/literature pure-component properties as the MVP source. Provide a replaceable interface so MTGPR predictions can be added later without rewriting phase-equilibrium code.
- Make processing parameters and model settings explicit and versioned. Reports should show how raw signals became reported values and uncertainty.
- Use plots and tables that expose data, assumptions, fit quality, uncertainty, and failure cases. Do not hide poor predictions or out-of-domain inputs.

## Communication

For substantive changes, summarize what changed, the scientific assumptions affected, and any unverified behavior. Ask before making a change that would alter the scientific meaning of stored observations or silently change the study's evaluation design.
