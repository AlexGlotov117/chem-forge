"""Abranches-style independent composition-temperature GP in GPyTorch.

This implementation follows the paper's experimental SLE setup: one GP per
component, log activity-coefficient targets, min-max-scaled composition and
temperature inputs, zero mean, an RQ covariance kernel, and a learned Gaussian
likelihood. Pure-component endpoint observations are supplied by the caller.
"""

import numpy as np
import torch
import gpytorch
from sklearn.preprocessing import MinMaxScaler

from encoders.chemicals import MixtureEncoder


class _AbranchesSingleGP(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RQKernel(
                ard_num_dims=train_x.shape[-1],
                lengthscale_constraint=gpytorch.constraints.GreaterThan(1e-4),
            )
        )

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


class AbranchesActivityCoefficientGP:
    """Fit one independent GP to one component's ln(gamma_i)."""

    def __init__(self, num_epochs=500, learning_rate=0.01, seed=42):
        self.num_epochs = int(num_epochs)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.x_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.model = None
        self.likelihood = None
        self.is_fitted = False

    def fit(self, composition_temperature, gamma, virtual_points=None, verbose=False):
        x = np.asarray(composition_temperature, dtype=float)
        y = np.asarray(gamma, dtype=float).reshape(-1)
        if x.ndim != 2 or x.shape[1] != 2 or len(x) != len(y):
            raise ValueError("Inputs must be [x1, temperature] rows matching gamma targets.")
        valid = np.isfinite(y) & (y > 0) & np.all(np.isfinite(x), axis=1)
        x, y = x[valid], y[valid]
        if virtual_points is not None:
            virtual_x = np.asarray(virtual_points, dtype=float)
            if virtual_x.ndim != 2 or virtual_x.shape[1] != 2:
                raise ValueError("virtual_points must have columns [x1, temperature].")
            x = np.vstack((x, virtual_x))
            y = np.concatenate((y, np.ones(len(virtual_x))))
        if len(x) < 3:
            raise ValueError("At least three finite SLE/virtual observations are required.")

        y_log = np.log(y)
        x_scaled = self.x_scaler.fit_transform(x)
        train_x = torch.as_tensor(x_scaled, dtype=torch.float32)
        train_y = torch.as_tensor(y_log, dtype=torch.float32)
        torch.manual_seed(self.seed)
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.model = _AbranchesSingleGP(train_x, train_y, self.likelihood)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        for epoch in range(1, self.num_epochs + 1):
            self.model.train()
            self.likelihood.train()
            optimizer.zero_grad()
            loss = -mll(self.model(train_x), train_y)
            loss.backward()
            optimizer.step()
            if verbose and (epoch == 1 or epoch % 100 == 0 or epoch == self.num_epochs):
                print(f"Epoch {epoch}/{self.num_epochs}: loss={loss.item():.5f}")
        self.model.eval()
        self.likelihood.eval()
        self.is_fitted = True
        return self

    def predict(self, composition_temperature):
        if not self.is_fitted:
            raise RuntimeError("Fit the Abranches-style GP before prediction.")
        x = np.asarray(composition_temperature, dtype=float)
        x_scaled = self.x_scaler.transform(x)
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            pred = self.likelihood(
                self.model(torch.as_tensor(x_scaled, dtype=torch.float32))
            )
        mu = pred.mean.cpu().numpy()
        sigma = np.sqrt(pred.variance.cpu().numpy())
        return np.exp(mu), np.exp(mu) * sigma


class ChemistryConditionedAbranchesGP:
    """Abranches-style component GPs with selected SMILES features added.

    The GP mean, RQ kernel, likelihood, optimizer, log-gamma target, and
    min-max scaling follow :class:`AbranchesActivityCoefficientGP`. The only
    added inputs are component descriptors selected by the repository's
    ``MixtureEncoder`` (variance, collinearity, and mutual-information steps).
    Composition and temperature remain the first two inputs, in that order.
    """

    def __init__(self, num_epochs=500, learning_rate=0.01, seed=42):
        self.num_epochs = int(num_epochs)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.encoder = MixtureEncoder()
        self.x_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.models = []
        self.likelihoods = []
        self.num_components = None
        self.is_fitted = False

    def _features(self, smiles_list, compositions, temperatures, gamma=None,
                  fit_encoder=False):
        compositions = np.asarray(compositions, dtype=float)
        if compositions.ndim == 1:
            compositions = compositions.reshape(1, -1)
        if fit_encoder:
            encoded = self.encoder.fit_transform(
                smiles_list, compositions, temperatures,
                activity_coefficients=gamma,
            )
        else:
            encoded = self.encoder.transform(smiles_list, compositions, temperatures)
        # MixtureEncoder emits [temperature, ordered mole fractions, chemistry].
        # Use x1, T to match the composition-temperature baseline exactly.
        return np.column_stack((encoded[:, 1], encoded[:, 0], encoded[:, 3:]))

    def fit(self, smiles_list, compositions, temperatures, activity_coefficients,
            virtual_points=None, verbose=False):
        gamma = np.asarray(activity_coefficients, dtype=float)
        if gamma.ndim == 1:
            gamma = gamma.reshape(-1, 1)
        if gamma.ndim != 2 or gamma.shape[1] != 2:
            raise ValueError("activity_coefficients must have two ordered component columns.")
        x = self._features(smiles_list, compositions, temperatures, gamma, fit_encoder=True)
        if len(x) != len(gamma):
            raise ValueError("Inputs and activity_coefficients must have matching rows.")
        valid = np.isfinite(gamma) & (gamma > 0)
        if np.any(np.isinf(gamma)) or np.any(gamma[np.isfinite(gamma)] <= 0):
            raise ValueError("Finite activity coefficients must be positive; use NaN for missing targets.")
        if virtual_points is not None:
            vp_smiles, vp_compositions, vp_temperatures, vp_gamma = virtual_points
            vp_x = self._features(vp_smiles, vp_compositions, vp_temperatures)
            vp_gamma = np.asarray(vp_gamma, dtype=float)
            if vp_gamma.shape != (len(vp_x), 2):
                raise ValueError("virtual_points gamma must have shape (n_virtual, 2).")
            x = np.vstack((x, vp_x))
            gamma = np.vstack((gamma, vp_gamma))
            valid = np.isfinite(gamma) & (gamma > 0)
        self.num_components = gamma.shape[1]
        x_scaled = self.x_scaler.fit_transform(x)
        self.models, self.likelihoods = [], []
        for task in range(self.num_components):
            mask = valid[:, task]
            if mask.sum() < 2:
                raise ValueError(f"Component {task} needs at least two finite training targets.")
            train_x = torch.as_tensor(x_scaled[mask], dtype=torch.float32)
            train_y = torch.as_tensor(np.log(gamma[mask, task]), dtype=torch.float32)
            torch.manual_seed(self.seed + task)
            likelihood = gpytorch.likelihoods.GaussianLikelihood()
            model = _AbranchesSingleGP(train_x, train_y, likelihood)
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
                    print(f"Task {task + 1}, epoch {epoch}/{self.num_epochs}: loss={loss.item():.5f}")
            model.eval()
            likelihood.eval()
            self.models.append(model)
            self.likelihoods.append(likelihood)
        self.is_fitted = True
        return self

    def predict(self, smiles_list, compositions, temperatures):
        if not self.is_fitted:
            raise RuntimeError("Fit the chemistry-conditioned GP before prediction.")
        x_scaled = self.x_scaler.transform(
            self._features(smiles_list, compositions, temperatures)
        )
        tensor = torch.as_tensor(x_scaled, dtype=torch.float32)
        means = np.empty((len(x_scaled), self.num_components))
        stds = np.empty_like(means)
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for task, (model, likelihood) in enumerate(zip(self.models, self.likelihoods)):
                posterior = likelihood(model(tensor))
                mu = posterior.mean.cpu().numpy()
                sigma = np.sqrt(posterior.variance.cpu().numpy())
                means[:, task] = np.exp(mu)
                stds[:, task] = np.exp(mu) * sigma
        return means, stds
