# Post-cleanup verification, 2026-12-16

Status: **passed**. Fresh scientific integration fits were run after cleanup using the existing eutectics environment. See `data/output/20261216/milestone_verification/REPORT.md` and `verification.json` for exact commands, runtime, checks, warnings and source hashes. Generated results are deliberately not versioned.

- Local model optimizer warnings: 7 of 102 fits; all retained in the scientific reports.
- The matching phase-valid local reference has the same optimizer outcomes. The older non-phase-valid cache is a different model version and is not a regression target.
- Global optimizer convergence: 5 of 5 models. Predictive performance and uncertainty remain separate scientific checks.
- Pinned paper Code11 backend maximum differences [ChCl/urea, Thymol/menthol, Thymol/TOPO] are [0.00017487888965206366, 0.027492423334564364, 33.931504146404336] K. The third discrepancy is known and is not a successful backend-parity result.

No commit, push or history rewrite was performed. Original source workbooks and reserved primary-mixture roles were preserved. The joint model remains a research prototype, not a calibrated autonomous experimental planner.
