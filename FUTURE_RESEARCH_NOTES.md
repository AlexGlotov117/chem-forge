# Future research notes

## 2026-12-09 — Compare information-preserving chemical encoders

User-requested future research idea; deferred until chemical representation/encoding becomes the focus. This note does not change current models, evaluation splits, or the implementation plan.

Compare chemical representation/compression methods that aim to retain useful information, rather than relying only on variance thresholds and collinearity filtering:

- PCA and current variance/correlation-based selection as reference methods.
- Mutual-information-based selection or dimensionality reduction, with the information target stated explicitly.
- Learned encoders, including autoencoders trained with reconstruction loss and potentially task-informed encoders.
- Other suitable molecular encoding approaches as justified at that stage.

Assess reconstruction quality where applicable, information retained about melting temperature/fusion enthalpy and mixture behavior, downstream SLE predictive performance, cross-mixture generalization, uncertainty calibration, latent dimension, and computational cost. Reconstruction quality alone does not establish that an encoding preserves the information useful for prediction.

Fit encoders and select representation settings using training/validation data only, respecting compound/chemical-system holdouts. PCA and mutual-information methods need not share the same training objective as an autoencoder; compare downstream utility fairly rather than assuming all encoders require reconstruction loss.

