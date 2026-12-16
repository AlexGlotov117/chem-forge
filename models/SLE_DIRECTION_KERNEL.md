# Exploratory perpendicular SLE kernel

Run with the existing `eutectics` environment:

```bash
python data_processing/compare_sle_direction_kernel.py --source-run data/output/20261124/sparse_shared_identity_sle_1rep_175508_924516
```

Compare the original isotropic shared GP, an axis-aligned anisotropic GP, and a
perpendicular-oriented anisotropic GP. Both x_i and T and the existing role-aware
chemical descriptors remain inputs. Zero mean, RQ shape, white kernel, targets,
pure anchors, splits, thermodynamic assumptions, optimizer and noise constraints
follow the baseline. The anisotropic controls have two x,T length scales plus
the original shared chemistry-block scale.

The original training scaler maps x_i,T to [-1,1], including training pure
anchors in scaling. Estimate the dominant covariance eigenvector from selected
experimental training inputs only: exclude virtual anchors, unselected points,
evaluation rows and gamma targets. Rotate that trend by +90 degrees to obtain
the primary perpendicular axis, and retain a parallel secondary axis. Both
orthonormal coordinates remain inputs without whitening or further scaling.
Each split fits its own rotation, recorded with its scaler bounds and eigenvalues.
With one selected point per branch, this is a pooled input direction; the data
do not support reliable local directions for each branch.

To orient the covariance long axis perpendicular rather than merely swapping
coordinate labels, impose:

    l_perpendicular = l_parallel + positive_gap.

Both the parallel scale and positive gap are learned by training marginal
likelihood. Initial effective scales are 1.001 perpendicular and 1 parallel;
near-isotropy is possible as the gap approaches zero. This ordering is an
explicit modeling assumption requested by the user. The axis-aligned control
is unrestricted and starts with both scales equal to one.

For fixed chemistry, squared distance is

    (delta_perpendicular / l_perpendicular)^2
      + (delta_parallel / l_parallel)^2.

Chemistry contributes its original sum of squared differences divided by the
shared chemistry length scale squared. The covariance is the existing scaled
RQ function of that distance plus the white kernel.

Two freely learned scales on axes swapped by 90 degrees describe the same
kernel family. The perpendicular scale-order restriction changes that family
and gives the orientation a real effect. Earlier output folders retain the
unrestricted along/cross analysis and an intermediate axis-swap-only run. The
`perpendicular_long_axis_constraint` model-record flag identifies the corrected
variant.

This is an input-correlation prior, not derivative information. It does not
establish a direction for the gradient of ln(gamma), and it does not force
posterior contours to be perpendicular. Cross-path behavior remains weakly
identified by sparse data. Component roles and solid-branch thermodynamic
construction are preserved.

Source-row selections are checked before evaluation. Strict chemical-system
holdout and all-systems diagnostic results remain distinct. Figures include
ln(gamma) contours, SLE phase curves, training rotation, and fitted kernel
correlation. Metrics retain the measured-(x,T) gamma-to-liquidus calculation and
the implicit phase solver interpolated at measured composition, with coverage.
No measurement/property uncertainty is newly assumed or propagated, and no
holdout tuning occurs.
