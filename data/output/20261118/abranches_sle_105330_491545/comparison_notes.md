# Experimental SLE reference comparison

This run executes the unchanged paper-era ACAL experimental SLE source from
commit cbb5a5fc9a8eb1c0bb6d1620959aaf12138acad7. All three systems, experimental
points, pure properties, NRTL fitting, and SLE calculations come from that source.
The upstream libraries are unchanged. Execution details and package versions
are in run_manifest.json. GPyTorch uses only composition and temperature and
reuses the original final AL training arrays, branch assignments, 100 endpoint
points per component, and scaler.

The figure contains experimental data (with property-derived pure endpoints),
original NRTL, original GPflow GP, and our independently optimized GPyTorch GP.
Selections are numbered. These are results of running the source with the
recorded environment; they are not a claim of exact reproduction of the
published Figure 9 numerical curves.

Maximum temperature differences between independently fitted GP backends:

| System | Maximum difference (K) |
| --- | ---: |
| ChCl/Urea | 0.000175 |
| Thymol/Menthol | 0.02749 |
| Thymol/TOPO | 33.93 |

The original GPflow optimizer warns about convergence. In the paper-era
thymol/TOPO fit, its component-1 RQ variance grows to approximately 4.8e8,
lengthscale to 2.4e6, and alpha to 5.7e8. The independent GPyTorch optimizer
finds a different fit. Its invalid covariance trial step is rejected and counted
in gpytorch_parameters.json. Do not interpret this discrepancy as a demonstrated
scientific advantage of either model.

The shared-parameter diagnostic uses the saved GPyTorch parameters in both
backends without refitting or changing the displayed curves. Across all six
component GPs the largest absolute difference in predicted ln(gamma) is
8.21e-11; training kernel entries differ by at most 4.45e-16. This supports
agreement of the covariance and posterior implementations at common parameters,
while independent optimization remains a source of disagreement.

Experimental fit quality and backend agreement are separate quantities.
Per-system temperature_metrics.csv contains descriptive errors on all interior
points and on unselected AL-pool points; these are not blind holdout scores.
No chemical descriptors or cross-mixture training are used.
