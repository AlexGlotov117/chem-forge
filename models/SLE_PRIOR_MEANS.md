# Exploratory SLE prior means

Run `data_processing/compare_sle_prior_means.py --source-run <saved-run>` using the
same environment as the existing SLE workflow. Optional settings:
`--linear-angle-degrees 45 --radial-center 1 0`.

The source run supplies observations, selected properties, eligibility, liquidus
branch assignments, holdout and representative-point count. Selected source-row
identities are checked against the saved selections. Source workbooks and
historical outputs are preserved. The PC1 experiment is retired from the active
expanded workflow.

Let z=(scaled x_i, scaled T). Both coordinates retain the original training-only
[-1,1] scaling. The compared means of f=ln(gamma) are:

- Baseline: m(z)=0.
- Linear: m(z)=a+b[cos(theta) z_x + sin(theta) z_T]. Theta defaults to 45 degrees
  from the positive scaled composition axis. The gradient is b times the stated
  direction; a negative b reverses its orientation.
- Radial: m(z)=a+b ||z-c||. The center c defaults to (1,0), meaning pure
  composition and the midpoint of the training temperature scaling range.
  This center and the circular prior contours are explicit modeling assumptions.
  Circular geometry depends on scaling; it is not invariant to physical units.
  The radius is continuous but not differentiable exactly at its center.

Coefficients a,b are estimated by ordinary least squares on training ln(gamma),
including the existing virtual pure anchors. Angle and center are fixed before
holdout evaluation, never optimized against holdout results. This is an
empirical training-estimated mean, with no uncertainty assigned to a,b.

The residual GP, chemical descriptors, branch roles, kernel, optimizer, noise
constraints, training targets, pure anchors and evaluation remain as in the
source baseline. Hyperparameters are refitted under each mean. The mean depends
only on x_i,T; the existing residual also retains its chemistry inputs. This is
not a change to a descriptor-free GP. Pure gamma=1 anchors constrain the
posterior; radial or linear means alone need not satisfy the endpoint relation
for all temperatures. Existing surface endpoint plotting conventions remain.

Experimental SLE branches provide information along sampled paths. No derivative
observations or perpendicular-gradient claims are introduced here. Off-path
predictions and normal gradients remain dependent on the assumed mean and
kernel. Posterior contours need not be straight or concentric.

`fit_metrics.csv` preserves the existing measured-(x,T) activity-coefficient and
liquidus calculation and records prediction coverage. This liquidus metric uses
measured T as a GP input, as the previous workflow did. Separately,
`implicit_liquidus_metrics.csv` scores the existing phase solver's liquidus curve
at measured composition, using interpolation on its fixed composition grid.
Report these metrics separately. The strict held-out chemical system stays out
of fitting; the all-systems diagnostic fits that system and is not a chemical
holdout result. Prior-mean-only and posterior contour figures expose the
assumptions separately. No source property uncertainty is newly propagated.
