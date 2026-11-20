"""Independent component activity-coefficient GPs with SMILES descriptors.

This first-pass model keeps one GP per ordered component position. The GP for
component i receives only that component's mole fraction, temperature, and
SMILES descriptor vector; it does not receive the partner's identity.
"""

import numpy as np
import torch
import gpytorch
from scipy.optimize import minimize
from sklearn.preprocessing import MinMaxScaler
from linear_operator.utils.errors import NotPSDError
from models.abranches_sle_torch import WhiteKernel


class _ExactComponentGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.rq = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel())
        self.white = WhiteKernel()

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.rq(x) + self.white(x)
        )


class ComponentDescriptorGP:
    """Abranches-style exact RQ GP, extended with one component's descriptors."""

    def __init__(self):
        self.input_scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
        self.descriptor_scaler = MinMaxScaler(feature_range=(-1.0, 1.0))

    def fit(self, x_composition_temperature, descriptors, gamma):
        base = np.asarray(x_composition_temperature, dtype=float)
        descriptors = np.asarray(descriptors, dtype=float)
        gamma = np.asarray(gamma, dtype=float).reshape(-1)
        if base.shape[0] != len(gamma) or descriptors.shape[0] != len(gamma):
            raise ValueError("Inputs and gamma targets must have matching rows.")
        if not np.all(np.isfinite(base)) or not np.all(np.isfinite(descriptors)):
            raise ValueError("GP inputs must be finite.")
        if not np.all(np.isfinite(gamma)) or np.any(gamma <= 0):
            raise ValueError("Gamma targets must be finite and positive.")

        scaled_base = self.input_scaler.fit_transform(base)
        scaled_desc = self.descriptor_scaler.fit_transform(descriptors)
        # Keep the full descriptor block while giving it unit RMS scale as a
        # block, so its width does not swamp composition and temperature.
        scaled_desc /= np.sqrt(max(1, scaled_desc.shape[1]))
        train_x = torch.as_tensor(np.column_stack((scaled_base, scaled_desc)), dtype=torch.float64)
        train_y = torch.as_tensor(np.log(gamma), dtype=torch.float64)

        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(1e-6)
        ).double()
        self.model = _ExactComponentGP(train_x, train_y, likelihood).double()
        self.model.rq.outputscale = 1.0
        self.model.rq.base_kernel.lengthscale = 1.0
        self.model.rq.base_kernel.alpha = 1.0
        self.model.white.initialize(raw_variance=self.model.white.raw_variance_constraint.inverse_transform(torch.tensor(1.0, dtype=torch.float64)))
        likelihood.noise = 1e-5
        self.model.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, self.model)
        parameters = list(self.model.parameters())
        best = {"loss": np.inf, "values": None}
        self.rejected_steps = 0

        def unpack(values):
            offset = 0
            with torch.no_grad():
                for parameter in parameters:
                    size = parameter.numel()
                    parameter.copy_(torch.from_numpy(values[offset:offset + size]).reshape(parameter.shape))
                    offset += size

        def objective(values):
            unpack(values)
            self.model.zero_grad()
            try:
                loss = -mll(self.model(train_x), train_y) * len(train_y)
                loss.backward()
            except NotPSDError:
                self.rejected_steps += 1
                return np.inf, np.zeros_like(values)
            gradient = np.concatenate([p.grad.detach().numpy().ravel() for p in parameters])
            value = float(loss.detach())
            if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
                self.rejected_steps += 1
                return np.inf, np.zeros_like(values)
            if value < best["loss"]:
                best.update(loss=value, values=values.copy())
            return value, gradient

        initial = np.concatenate([p.detach().numpy().ravel() for p in parameters])
        self.optimization = minimize(objective, initial, jac=True, method="L-BFGS-B")
        self.used_best_finite_iterate = not self.optimization.success
        unpack(best["values"] if self.used_best_finite_iterate else self.optimization.x)
        self.model.eval()
        self.n_training_rows = len(train_y)
        self.n_descriptor_features = descriptors.shape[1]
        return self

    def predict(self, x_composition_temperature, descriptors):
        base = np.asarray(x_composition_temperature, dtype=float)
        descriptors = np.asarray(descriptors, dtype=float)
        scaled_base = self.input_scaler.transform(base)
        scaled_desc = self.descriptor_scaler.transform(descriptors)
        scaled_desc /= np.sqrt(max(1, scaled_desc.shape[1]))
        x = torch.as_tensor(np.column_stack((scaled_base, scaled_desc)), dtype=torch.float64)
        with torch.no_grad():
            posterior = self.model(x)
            mean = np.exp(posterior.mean.numpy())
            std = mean * np.sqrt(posterior.variance.numpy())
        return mean, std

    def parameters_record(self):
        return {
            "rq_variance": self.model.rq.outputscale.item(),
            "lengthscale": self.model.rq.base_kernel.lengthscale.item(),
            "rq_alpha": self.model.rq.base_kernel.alpha.item(),
            "white_variance": self.model.white.variance.item(),
            "likelihood_variance": self.model.likelihood.noise.item(),
            "optimizer_success": bool(self.optimization.success),
            "optimizer_message": str(self.optimization.message),
            "used_best_finite_iterate_after_optimizer_failure": self.used_best_finite_iterate,
            "rejected_nonfinite_or_nonpositive_definite_steps": self.rejected_steps,
            "training_rows": self.n_training_rows,
            "descriptor_feature_count": self.n_descriptor_features,
        }
