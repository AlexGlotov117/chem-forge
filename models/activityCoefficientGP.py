"""Chemistry-conditioned Gaussian-process activity-coefficient predictor.

The GP is trained on log activity coefficients and returns positive activity
coefficients with log-normal predictive means and variances. Its component
tasks are statistically correlated, but no thermodynamic consistency
constraint is imposed.
"""

import numpy as np
import torch
import gpytorch
from sklearn.preprocessing import StandardScaler

from encoders.chemicals import MixtureEncoder


class _ActivityCoefficientMTGP(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_i, train_y, likelihood, num_tasks):
        super().__init__((train_x, train_i), train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(
                nu=1.5,
                ard_num_dims=train_x.shape[-1],
                lengthscale_constraint=gpytorch.constraints.GreaterThan(1e-2),
            )
        )
        self.task_covar_module = gpytorch.kernels.IndexKernel(
            num_tasks=num_tasks, rank=1
        )

    def forward(self, x, task_index):
        mean = self.mean_module(x)
        covariance = self.covar_module(x) * self.task_covar_module(task_index)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)


class ActivityCoefficientGP:
    """Predict activity coefficients for an ordered n-component mixture.

    Parameters
    ----------
    num_epochs : int
        Number of exact-GP optimization steps.
    learning_rate : float
        Adam learning rate.
    seed : int
        Torch seed used to initialize GP parameters.

    Notes
    -----
    ``fit`` expects component activity coefficients, not log coefficients.
    Internally the model fits ``ln(gamma_i)``. Composition columns, target
    columns, and the supplied SMILES list must all use the same component
    ordering. Temperatures are in kelvin and compositions are mole fractions.
    ``smiles_list`` may be one shared ordered component list for all rows or a
    per-row list of mixture components. Per-row SMILES enable training across
    multiple chemical systems; the component order in each row must match the
    composition columns and gamma targets. Every row in one fit has the same
    number of components.
    """

    def __init__(self, num_epochs=1000, learning_rate=0.01, seed=42):
        if num_epochs < 1:
            raise ValueError("num_epochs must be at least 1.")
        self.num_epochs = int(num_epochs)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.encoder = MixtureEncoder()
        self.x_scaler = StandardScaler()
        self.model = None
        self.likelihood = None
        self.num_components = None
        self.log_gamma_mean_ = None
        self.log_gamma_std_ = None
        self.is_fitted = False

    def fit(self, smiles_list, compositions, temperatures, activity_coefficients,
            verbose=False):
        """Fit rows of mixture state and component gamma values.

        ``smiles_list`` is either ``[smiles_1, ..., smiles_n]`` shared by all
        rows or ``[[smiles_1, ..., smiles_n], ...]`` with one ordered mixture
        per sample.
        """
        gamma = np.asarray(activity_coefficients, dtype=float)
        if gamma.ndim == 1:
            gamma = gamma.reshape(1, -1)
        features = self.encoder.fit_transform(
            smiles_list, compositions, temperatures,
            activity_coefficients=gamma,
        )
        expected_shape = (features.shape[0], self.encoder.num_components_)
        if gamma.shape != expected_shape:
            raise ValueError(
                f"activity_coefficients must have shape {expected_shape}; got {gamma.shape}."
            )
        if np.any(np.isinf(gamma)) or np.any(gamma[~np.isnan(gamma)] <= 0):
            raise ValueError(
                "Observed activity coefficients must be positive; use NaN for missing targets."
            )
        self.num_components = self.encoder.num_components_
        if self.num_components < 1:
            raise ValueError("At least one component is required.")

        log_gamma = np.full_like(gamma, np.nan, dtype=float)
        valid = np.isfinite(gamma)
        log_gamma[valid] = np.log(gamma[valid])
        self.log_gamma_mean_ = np.nanmean(log_gamma, axis=0)
        self.log_gamma_std_ = np.nanstd(log_gamma, axis=0)
        for task_index in range(self.num_components):
            if not np.any(valid[:, task_index]):
                raise ValueError(
                    f"No activity-coefficient observations for component {task_index}."
                )
        self.log_gamma_std_[self.log_gamma_std_ == 0] = 1.0
        scaled_targets = (log_gamma - self.log_gamma_mean_) / self.log_gamma_std_

        scaled_features = self.x_scaler.fit_transform(features)
        x_rows, task_ids, y_values = [], [], []
        for row_index in range(scaled_features.shape[0]):
            for task_index in range(self.num_components):
                value = scaled_targets[row_index, task_index]
                if np.isfinite(value):
                    x_rows.append(scaled_features[row_index])
                    task_ids.append(task_index)
                    y_values.append(value)

        torch.manual_seed(self.seed)
        train_x = torch.as_tensor(np.asarray(x_rows), dtype=torch.float32)
        train_i = torch.as_tensor(np.asarray(task_ids), dtype=torch.long)
        train_y = torch.as_tensor(np.asarray(y_values), dtype=torch.float32)
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.model = _ActivityCoefficientMTGP(
            train_x, train_i, train_y, self.likelihood, self.num_components
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate
        )
        marginal_log_likelihood = gpytorch.mlls.ExactMarginalLogLikelihood(
            self.likelihood, self.model
        )
        for epoch in range(1, self.num_epochs + 1):
            self.model.train()
            self.likelihood.train()
            optimizer.zero_grad()
            output = self.model(train_x, train_i)
            loss = -marginal_log_likelihood(output, train_y)
            loss.backward()
            optimizer.step()
            if verbose and (epoch == 1 or epoch % 100 == 0 or epoch == self.num_epochs):
                print(f"Epoch {epoch}/{self.num_epochs} | loss={loss.item():.5f}")

        self.model.eval()
        self.likelihood.eval()
        self.is_fitted = True
        return self

    def predict_log_activity_coefficients(self, smiles_list, compositions,
                                          temperatures):
        """Return predictive mean and variance of ln(gamma), component-wise."""
        if not self.is_fitted:
            raise RuntimeError("Fit the activity-coefficient GP before prediction.")
        features = self.encoder.transform(smiles_list, compositions, temperatures)
        scaled_features = self.x_scaler.transform(features)
        n_samples = scaled_features.shape[0]
        means_scaled = np.empty((n_samples, self.num_components), dtype=float)
        variances_scaled = np.empty_like(means_scaled)

        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            x_tensor = torch.as_tensor(scaled_features, dtype=torch.float32)
            for task_index in range(self.num_components):
                task_ids = torch.full(
                    (n_samples,), task_index, dtype=torch.long
                )
                predictive = self.likelihood(self.model(x_tensor, task_ids))
                means_scaled[:, task_index] = predictive.mean.cpu().numpy()
                variances_scaled[:, task_index] = predictive.variance.cpu().numpy()

        means = means_scaled * self.log_gamma_std_ + self.log_gamma_mean_
        variances = variances_scaled * (self.log_gamma_std_ ** 2)
        return means, variances

    def predict(self, smiles_list, compositions, temperatures):
        """Return positive gamma predictive means and variances.

        The returned arrays have shape ``(n_samples, n_components)``. Means
        and variances are the log-normal moments implied by the GP posterior
        over ``ln(gamma)``.
        """
        log_mean, log_variance = self.predict_log_activity_coefficients(
            smiles_list, compositions, temperatures
        )
        gamma_mean = np.exp(log_mean + 0.5 * log_variance)
        gamma_variance = (
            np.expm1(log_variance)
            * np.exp(2.0 * log_mean + log_variance)
        )
        return gamma_mean, gamma_variance


class _SingleTaskGP(gpytorch.models.ExactGP):
    """One-output exact GP used by the independent-task baseline."""

    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(
                nu=1.5,
                ard_num_dims=train_x.shape[-1],
                lengthscale_constraint=gpytorch.constraints.GreaterThan(1e-2),
            )
        )

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


class IndependentActivityCoefficientGP:
    """Fit one independent single-task GP per component activity coefficient.

    The encoder and input representation match ``ActivityCoefficientGP``;
    only cross-component task covariance is removed.
    """

    def __init__(self, num_epochs=1000, learning_rate=0.01, seed=42):
        self.num_epochs = int(num_epochs)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.encoder = MixtureEncoder()
        self.x_scaler = StandardScaler()
        self.models = []
        self.likelihoods = []
        self.num_components = None
        self.log_gamma_mean_ = None
        self.log_gamma_std_ = None
        self.is_fitted = False

    def fit(self, smiles_list, compositions, temperatures, activity_coefficients,
            verbose=False):
        gamma = np.asarray(activity_coefficients, dtype=float)
        if gamma.ndim == 1:
            gamma = gamma.reshape(1, -1)
        features = self.encoder.fit_transform(
            smiles_list, compositions, temperatures,
            activity_coefficients=gamma,
        )
        self.num_components = self.encoder.num_components_
        if gamma.shape != (features.shape[0], self.num_components):
            raise ValueError("activity_coefficients shape does not match mixture inputs.")
        if np.any(np.isinf(gamma)) or np.any(gamma[np.isfinite(gamma)] <= 0):
            raise ValueError("Observed activity coefficients must be positive; use NaN for missing targets.")

        log_gamma = np.full_like(gamma, np.nan)
        valid = np.isfinite(gamma)
        log_gamma[valid] = np.log(gamma[valid])
        self.log_gamma_mean_ = np.nanmean(log_gamma, axis=0)
        self.log_gamma_std_ = np.nanstd(log_gamma, axis=0)
        self.log_gamma_std_[self.log_gamma_std_ == 0] = 1.0
        features_scaled = self.x_scaler.fit_transform(features)
        self.models, self.likelihoods = [], []

        for task_index in range(self.num_components):
            task_mask = valid[:, task_index]
            if not np.any(task_mask):
                raise ValueError(f"No observations for component task {task_index}.")
            train_x = torch.as_tensor(features_scaled[task_mask], dtype=torch.float32)
            train_y = torch.as_tensor(
                (log_gamma[task_mask, task_index] - self.log_gamma_mean_[task_index])
                / self.log_gamma_std_[task_index], dtype=torch.float32
            )
            torch.manual_seed(self.seed + task_index)
            likelihood = gpytorch.likelihoods.GaussianLikelihood()
            model = _SingleTaskGP(train_x, train_y, likelihood)
            optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
            mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
            for epoch in range(1, self.num_epochs + 1):
                model.train()
                likelihood.train()
                optimizer.zero_grad()
                loss = -mll(model(train_x), train_y)
                loss.backward()
                optimizer.step()
                if verbose and (epoch == 1 or epoch % 100 == 0 or epoch == self.num_epochs):
                    print(f"Task {task_index + 1}, epoch {epoch}/{self.num_epochs}: loss={loss.item():.5f}")
            model.eval()
            likelihood.eval()
            self.models.append(model)
            self.likelihoods.append(likelihood)

        self.is_fitted = True
        return self

    def predict_log_activity_coefficients(self, smiles_list, compositions, temperatures):
        if not self.is_fitted:
            raise RuntimeError("Fit the independent activity-coefficient GPs before prediction.")
        features = self.encoder.transform(smiles_list, compositions, temperatures)
        x_scaled = self.x_scaler.transform(features)
        x_tensor = torch.as_tensor(x_scaled, dtype=torch.float32)
        means = np.empty((len(x_scaled), self.num_components))
        variances = np.empty_like(means)
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for task_index, (model, likelihood) in enumerate(zip(self.models, self.likelihoods)):
                posterior = likelihood(model(x_tensor))
                means[:, task_index] = (
                    posterior.mean.cpu().numpy() * self.log_gamma_std_[task_index]
                    + self.log_gamma_mean_[task_index]
                )
                variances[:, task_index] = (
                    posterior.variance.cpu().numpy() * self.log_gamma_std_[task_index] ** 2
                )
        return means, variances

    def predict(self, smiles_list, compositions, temperatures):
        log_mean, log_variance = self.predict_log_activity_coefficients(
            smiles_list, compositions, temperatures
        )
        gamma_mean = np.exp(log_mean + 0.5 * log_variance)
        gamma_variance = np.expm1(log_variance) * np.exp(2.0 * log_mean + log_variance)
        return gamma_mean, gamma_variance
