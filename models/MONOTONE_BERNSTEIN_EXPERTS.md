# Monotone, limited-curvature thermodynamic component experts

Each pure compound has one expert across its partners, in either stored component position. Inputs are its own mole fraction and partner identity or the existing molar-refractivity descriptor. Targets remain that compound solid branch temperatures.

T(x,p)=Tm-D sum_k w_k I_k(x), k=0,...,3. I_k(x)=integral from x to 1 of 4 B_k,3(u). Weights are softmax-positive and sum to one. D=(Tm-1 K) sigmoid(a). Therefore T(1)=Tm, T(0)=Tm-D>1 K, and T'(x)=4D sum_k w_k B_k,3(x)>0. T is quartic and T'' quadratic: at most two inflections. These statements hold throughout [0,1] for all parameter samples and for their mean. Finite T at x=0 is a continuation of an absent solid branch, not an observed endpoint. Absent branches are masked in phase reporting.

Against one mixture fraction, one component branch rises and the other falls, so they intersect at most once. The stable-liquidus convention is max(branches); its eutectic corner is allowed to be sharp. Soft training intersection brackets encourage a crossing but cannot guarantee that unsupported data are physically consistent.

The unrestricted composition GP is replaced by four latent shape parameters per training partner, with a Gaussian process prior across partners. Covariance is 1.5^2 times (.8 identity + .2 shared kernel), shared kernel constant or existing partner-descriptor RBF. Descriptor scaling is training-only; hyperparameters are predeclared. Training coefficient centers are positive-quartic projections of ideal-SLE or frozen training-only van Laar baselines. Held-out pair coefficients use ideal centers plus conditional Gaussian transfer, never withheld temperatures.

Thermodynamic temperature guidance at nine fractions .1,...,.9 uses a 30 K model scale. A near-pure log-slope ratio prior, SD .5, guides the derivative toward R Tm^2/Hfus. These are model regularizers, not independent measured observations. Constant fusion enthalpy, no heat-capacity correction, and the existing simple-eutectic/pure-solid assumption are retained. Curves need not obey the baseline equation exactly; no Gibbs-Duhem consistency is claimed for the two independent component experts.

One Tm parameter belongs to the compound and is common to all partners. Supported Tm/Hfus spreads become positive lognormal priors preserving the selected mean and SD. Literature values with missing source SD stay fixed conditional values, with missing SD still unassigned. SLE-derived fusion estimates remain flagged. The one SLE-derived Tm reference is not an independent measured endpoint; its logTm is inferred without a literature likelihood within numerical 100-2000 K bounds. Its posterior is model-derived and potentially weakly identified. Source properties are preserved beside posterior summaries and never overwritten.

Mixture noise is unchanged from the preceding comparison: reported u(T)<1 K represented conservatively by a 1 K Gaussian scale where available, plus assumed extra 2 K SD and separate .1 K nugget. Other-branch probits combine mixture variance with 1 K model softness. Unknown minima use a max-of-two likelihood and retain their unknown solid labels. Intersection brackets use training compositions only.

Joint MAP fits all experts and supported source-property latents. A bounded residual least-squares trust-region refinement follows the initial L-BFGS fit, using the same objective and data. Both solver histories are recorded. Uncertainty uses a local residual Gauss-Newton Gaussian approximation. The observed full Hessian had negative curvature directions and is retained as a diagnostic, rather than used for bands. Gauss-Newton eigenvalue floors and parameter clipping are recorded. This is not MCMC or a guarantee of a unimodal posterior. Curves are evaluated from transformed parameter samples, not Gaussian function-space draws. Bands represent latent-curve uncertainty and exclude a future observation's noise. Source/shape correlations remain in the posterior; no additive source/shape variance decomposition is claimed.

Same 31 mixtures, 253 assigned training temperatures, 30 unassigned training minima, and 11 held-out-system temperatures. Prior 2 K-noise GP and Code 11 benchmarks remain unchanged. Curve family, endpoint representation, property inference and priors change together; this is an architectural comparison, not a single-knob ablation. Code 11 uses sparse local data. Optimizer failures, large residuals, property shifts, uncertainty limitations and extrapolations remain visible. A quartic may underfit complex branches. Shape guarantees do not establish correct scientific assumptions.

Run inside Eutectics:

    python -B -u data_processing/run_structural_shape_study.py --workers 2

No tests added or run; execution is the requested scientific fitting and reporting.
