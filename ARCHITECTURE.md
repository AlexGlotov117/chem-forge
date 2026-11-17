# Paper 01 Software Architecture

## Goal and design boundary

The software will turn literature and experimental information into traceable thermodynamic phase predictions for borohydride-based mixtures. The MVP centers on TBABH/AB and a chemistry-conditioned Gaussian Process (GP) for activity coefficients, compared with the composition/temperature-only GP and conventional thermodynamic baselines. DSC/TGA-MS processing supplies reviewed observations with uncertainty. Pure-component MTGPR and CEA are later extensions.

Keep a narrow, end-to-end TBABH/AB path working before generalizing to every instrument, compound, and phase phenomenon. Add capability through replaceable modules, not by expanding one script.

## Data flow

```mermaid
flowchart LR
    A[Raw instrument files and literature sources] --> B[Import and provenance]
    B --> C[Processed signals and candidate events]
    C --> D[Reviewed observations with uncertainty]
    D --> E[Thermodynamics and GP models]
    E --> F[Predictions, acquisition choices, and reports]
```

Each derived record must be traceable back to its source file or literature reference, sample or mixture, processing settings, and software/model version.

## Logical components

### 1. Sources and metadata

Represent compounds, mixtures, samples, instrument runs, literature sources, and model configurations explicitly.

- A mixture records component identifiers, component order, composition basis, and mole fraction.
- A sample records preparation details and links to one or more instrument runs.
- A literature datum records citation, digitization status, reported uncertainty, and any assumptions used to interpret it.
- A run records instrument/software information, method, calibration references, raw-file locations, and acquisition date.

Keep raw files unchanged. Store parsed and processed data separately. Never make a processed result the only surviving copy of an observation.

### 2. Instrument ingestion and thermal processing

Use format-specific readers behind a common interface. A reader converts a vendor export into normalized channels with units, timestamps/temperature, and source-file references. Avoid assuming a single vendor format.

Processing should be configurable and reproducible:

- DSC: baseline handling and candidate onset/peak/event features.
- TGA: mass normalization, mass-loss steps, and candidate onset temperatures.
- MS: channel mapping, signal processing, and time/temperature alignment with the thermal run where applicable.
- FTIR: retain spectra and metadata; provide assigned peak features only when an explicit, reviewable procedure exists.

Save intermediate signals, processing parameters, detected event markers, quality flags, and plots. Automated event detection proposes values; an operator can accept, correct, or reject ambiguous assignments. Record all such changes.

### 3. Curated observation layer

Store reported observations independently of the raw signal processing. An observation should include:

- value, units, uncertainty, and uncertainty type;
- event label: melting/liquidus, glass transition, cold crystallization, decomposition onset, or other;
- composition, component order, and sample/run identifiers;
- source and processing provenance;
- review status and quality flags.

Only interpretable melting/liquidus observations enter the SLE fitting path. Other events remain available for separate analysis and plotting. Literature points derived from figures should retain digitization uncertainty or a quality flag.

### 4. Property sources

Define a common property-provider interface for pure-component melting temperature and fusion enthalpy/entropy, returning values, uncertainties, source, and method.

- MVP provider: measured or literature values.
- Later provider: MTGPR predictions for missing properties.

Use trusted measured/literature values when available. Do not require MTGPR for the MVP. The thermodynamic calculation should not need to know which provider supplied a value, but reports must preserve that provenance.

### 5. Thermodynamics and phase prediction

Keep thermodynamic calculations separate from ML fitting:

- SLE branch calculations use pure-component properties and the appropriate component activity coefficient under documented phase assumptions.
- The simple-eutectic interpretation assigns each liquidus branch to its corresponding end-member solid only when the data support that assumption.
- Ideal-mixture behavior provides a baseline.
- NRTL is an optional comparator when data make its parameters identifiable.
- Propagate uncertainty from observations and pure-component properties into activity coefficients and predicted phase boundaries.

Do not force glass-transition or decomposition data into an equilibrium liquidus model. A future broader phase map may display these as separate, protocol-dependent boundaries or outputs.

### 6. GP model interface

Provide a shared interface for fitting, predicting means and uncertainty, and serializing model configuration/results. Implement model variants separately:

1. Composition/temperature-only GP baseline, analogous to the existing Abranches-style workflow.
2. Chemistry-conditioned GP with composition, temperature, and descriptors for both mixture components; later versions may add pair-specific descriptors.

The MVP comparison uses the same TBABH/AB training observations and held-out compositions for both models. The chemistry-conditioned GP may additionally train on eligible literature SLE systems, including the tetraalkylammonium-halide and KCl/LiCl datasets. Report which data informed each model. Do not treat all literature points as equally certain.

Longer-term upgrades may predict excess Gibbs energy and derive both activity coefficients under explicit thermodynamic consistency constraints. Keep that as a distinct model implementation rather than silently changing the MVP GP's target or interpretation.

### 7. Active learning

Active learning consumes the current curated dataset and one selected acquisition policy, then returns a proposed composition, predicted information value/uncertainty, constraints, and model/configuration version. The experimental campaign is one cumulative dataset; do not create separate experimental datasets for each model variant.

Record the acquisition history. Keep fixed validation observations outside fitting and acquisition. A future policy may combine uncertainty or disagreement across candidate models, but the MVP need not claim that active learning is novel.

### 8. Reporting and audit trail

Generate a report that exposes the information flow:

1. Raw-file/source inventory and metadata.
2. Raw and processed signal plots, baselines, and event markers.
3. Accepted/rejected event assignments and reasons.
4. Reported values, uncertainty components, and provenance.
5. Literature-data assumptions and phase-branch interpretation.
6. Model inputs, data split, settings, prediction intervals, and comparison results.
7. Acquisition recommendation and rationale, when requested.

Reports should distinguish measured, literature, inferred, and predicted quantities visually and in labels.

## Suggested package boundaries

Adapt these boundaries to the existing repository rather than creating duplicate code:

```text
src/
  data/          schemas, source records, validation
  io/            instrument and literature readers
  processing/    DSC, TGA, MS, and FTIR processing
  properties/    measured/literature and future MTGPR providers
  thermodynamics/ SLE, activity-coefficient transformations, baselines
  models/        composition-only and chemistry-conditioned GPs
  acquisition/   active-learning policies and experiment proposals
  reporting/     plots, tables, provenance reports
```

## Growth path

1. MVP: TBABH/AB data ingestion, reviewed DSC events, measured/literature pure properties, chemistry-conditioned activity-coefficient GP, composition-only GP baseline, liquidus prediction, uncertainty, and report.
2. Extend literature SLE coverage and component descriptors; add cross-mixture validation and uncertainty-aware data integration.
3. Add consistent 3D pure-component descriptors, then pair-specific interaction descriptors where feasible.
4. Add thermodynamically constrained excess-Gibbs-energy models and missing pure-property MTGPR predictions.
5. Add separate decomposition/glass-transition models and CEA coupling when the phase workflow is established.

Each addition should preserve the MVP path and make its inputs, assumptions, and outputs inspectable.
