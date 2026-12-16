# Mixture-temperature noise sensitivity

Run from Eutectics using its existing Python environment:

    python -B -u data_processing/run_mixture_temperature_noise.py --workers 2

All code, input snapshots and outputs belong to Eutectics. The default output is a new folder under data/output/20261201. An explicit --output reuses identical-source checkpoints. The original no-mixture-temperature-noise study is preserved at data/output/20261201/monotonic_mean_comparison.

For each of the constant, ideal-SLE and van Laar means, repeat the symmetric compound experts with partner identity and the existing descriptor. Each expert uses its own mole fraction and fits its own solid branch temperatures across partner tasks. The same training observations, unassigned-minimum labels, pure-property policy, five-site soft derivative prior and held-out binary system are retained.

The first noise setting uses reported mixture-temperature uncertainty where available. The populated workbook entries report u(T)<1 K. A Gaussian 1 K SD is a conservative upper-bound modeling approximation, not an exact measured SD. Missing reported uncertainty stays unassigned in stored provenance; the conditional fit has no reported variance contribution there and retains its existing numerical nugget.

The second setting adds an independent assumed 2 K SD to every training-mixture temperature, variance 4 K2. At rows with the reported scale, their variances add: 1+4 K2, plus the separate .01 K2 numerical nugget. Assumed noise is not relabeled as measured uncertainty. Source central values are unchanged; no random jitter is applied. Composition uncertainty is outside this comparison.

Reported and assumed variance enter the assigned-branch likelihood separately. The unknown-solid minimum likelihood uses the same pointwise temperature variance. Other-branch stability factors combine their original 1 K model tolerance and the pointwise variance in quadrature. Intersection and derivative prior tolerances remain unchanged. Phase factors remain the existing approximate coordination model; this is not a new exact joint phase-assignment likelihood.

Pure melting endpoints receive no extra mixture noise. Supported Tm/Hfus spreads retain their shared compound-level covariance and linearized joint property/GP conditioning. Pre-coordination variance budgets distinguish pure properties, reported mixture variance, assumed mixture variance, process and numerical contributions; these are not a decomposition of the final EP posterior. Latent-function plot bands exclude noise on a future measured temperature.

The van Laar coefficients are frozen at the retained training-only baseline estimates across noise settings to isolate the GP likelihood-noise change. GP kernel hyperparameters are refitted for each setting. Van Laar coefficient uncertainty is omitted; held-out binary pairs retain the ideal-mean fallback.

Rebounds, oscillations and between-site negative slopes remain unresolved model issues. Adding likelihood variance relaxes interpolation but does not guarantee monotone curves. Reports retain negative-slope counts, slope sign changes, downward excursions and squared curvature over both [.05,1] and the observed branch span. Smoothing settings are fixed before held-out evaluation. Training fit and smoothness are in-sample diagnostics, not evidence of transferability.

Source workbooks remain immutable. No tests are added or run; execution consists of the requested scientific fits and reporting.
