"""Abranches-style exact GP with supplied heteroscedastic target variances."""

import numpy as np
import torch
import gpytorch
from scipy.optimize import minimize
from linear_operator.utils.errors import NotPSDError

from models.abranches_sle_torch import ExactSLEGP


class UncertaintyAwareSLETorch:
    """RQ + White GP trained on log(gamma) with fixed per-observation noise.

    ``observation_variance`` is the variance in log(gamma), not gamma. An
    additional learned global likelihood variance remains available to capture
    model discrepancy beyond the supplied measurement uncertainty.
    """

    def fit(self, x, gamma, scaler, observation_variance,
            learn_additional_noise=True, minimum_fixed_noise=None,
            fixed_white_variance=None):
        x = np.asarray(x, dtype=float).reshape(-1, 2)
        gamma = np.asarray(gamma, dtype=float).reshape(-1)
        variance = np.asarray(observation_variance, dtype=float).reshape(-1)
        if not (len(x) == len(gamma) == len(variance)):
            raise ValueError("Inputs, gamma targets, and variances must have matching rows.")
        if np.any(gamma <= 0) or not np.all(np.isfinite(gamma)):
            raise ValueError("Gamma targets must be finite and positive.")
        if np.any(variance <= 0) or not np.all(np.isfinite(variance)):
            raise ValueError("Observation variances must be finite and positive.")
        self.scaler = scaler
        train_x = torch.as_tensor(scaler.transform(x), dtype=torch.float64)
        train_y = torch.as_tensor(np.log(gamma), dtype=torch.float64)
        fixed_noise = torch.as_tensor(variance, dtype=torch.float64)
        if minimum_fixed_noise is None:
            likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
                noise=fixed_noise, learn_additional_noise=learn_additional_noise
            ).double()
        else:
            with gpytorch.settings.min_fixed_noise(double_value=minimum_fixed_noise):
                likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
                    noise=fixed_noise, learn_additional_noise=learn_additional_noise
                ).double()
        self.model = ExactSLEGP(train_x, train_y, likelihood).double()
        self.model.rq.outputscale = 1.0
        self.model.rq.base_kernel.lengthscale = 1.0
        self.model.rq.base_kernel.alpha = 1.0
        self.model.white.initialize(raw_variance=self.model.white.raw_variance_constraint.inverse_transform(
            torch.tensor(1.0, dtype=torch.float64)))
        if fixed_white_variance is not None:
            self.model.white.initialize(raw_variance=self.model.white.raw_variance_constraint.inverse_transform(
                torch.tensor(fixed_white_variance, dtype=torch.float64)))
            self.model.white.raw_variance.requires_grad_(False)
        if learn_additional_noise:
            likelihood.second_noise_covar.noise = 1e-3
        self.model.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, self.model)
        parameters = [p for p in self.model.parameters() if p.requires_grad]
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
        if best["values"] is None:
            raise RuntimeError("GP optimization did not produce a finite likelihood value.")
        unpack(best["values"] if self.used_best_finite_iterate else self.optimization.x)
        self.fitted_loss = best["loss"] if self.used_best_finite_iterate else float(self.optimization.fun)
        self.model.eval()
        self.training_rows = len(train_y)
        self.fixed_noise_median = float(np.median(variance))
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float).reshape(-1, 2)
        scaled = torch.as_tensor(self.scaler.transform(x), dtype=torch.float64)
        with torch.no_grad():
            posterior = self.model(scaled)
            mean_ln = posterior.mean.numpy()
            std_ln = np.sqrt(posterior.variance.numpy())
        return np.exp(mean_ln), np.exp(mean_ln) * std_ln, mean_ln, std_ln

    def parameters_record(self):
        return {
            "rq_variance": self.model.rq.outputscale.item(),
            "lengthscale": self.model.rq.base_kernel.lengthscale.item(),
            "rq_alpha": self.model.rq.base_kernel.alpha.item(),
            "white_variance": self.model.white.variance.item(),
            "additional_likelihood_variance": (
                self.model.likelihood.second_noise_covar.noise.item()
                if self.model.likelihood.second_noise_covar is not None else 0.0),
            "median_fixed_observation_variance_ln_gamma": self.fixed_noise_median,
            "negative_log_marginal_likelihood": self.fitted_loss,
            "optimizer_success": bool(self.optimization.success),
            "optimizer_message": str(self.optimization.message),
            "used_best_finite_iterate_after_optimizer_failure": self.used_best_finite_iterate,
            "rejected_nonfinite_or_nonpositive_definite_steps": self.rejected_steps,
            "training_rows": self.training_rows,
        }
