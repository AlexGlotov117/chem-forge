"""Binary excess-Gibbs GP with consistent component activity coefficients.

The dimensionless excess Gibbs energy is

    gE/(RT) = x(1-x) [A0(pair,T) + A1(pair,T)(2x-1)].

Each A is affine in (T_ref/T - 1), corresponding to constant excess enthalpy
and entropy over the fitted temperature interval. The two component log
activity coefficients are partial molar derivatives of the *same* gE surface.
"""

import numpy as np
import gpytorch
import torch
from scipy.optimize import minimize
from sklearn.preprocessing import MinMaxScaler


T_REF_K = 500.0


def rk_basis(x, component):
    """Basis multiplying the two Redlich-Kister coefficients in ln(gamma_i)."""
    x = np.asarray(x, dtype=float)
    component = np.asarray(component, dtype=int)
    g = x * (1.0 - x)
    dg0 = 1.0 - 2.0 * x
    dg1 = dg0 * (2.0 * x - 1.0) + 2.0 * g
    b0 = np.where(component == 0, g + (1.0 - x) * dg0, g - x * dg0)
    b1 = np.where(component == 0, g * (2.0 * x - 1.0) + (1.0 - x) * dg1,
                  g * (2.0 * x - 1.0) - x * dg1)
    return np.column_stack((b0, b1))


class _ExcessGibbsKernel(gpytorch.kernels.Kernel):
    has_lengthscale = False

    def __init__(self, chemistry_width):
        super().__init__()
        self.chemistry_width = chemistry_width
        self.chemistry = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel())
        self.register_parameter("raw_temperature_scale", torch.nn.Parameter(torch.zeros(1, dtype=torch.float64)))
        self.register_constraint("raw_temperature_scale", gpytorch.constraints.Positive())

    @property
    def temperature_scale(self):
        return self.raw_temperature_scale_constraint.transform(self.raw_temperature_scale)

    def forward(self, x1, x2, diag=False, **kwargs):
        # Columns are RK basis 0/1, inverse-temperature offset, then scaled
        # symmetric pair descriptors. The inputs are already role invariant.
        b1, b2 = x1[..., :2], x2[..., :2]
        q1, q2 = b1 * x1[..., 2:3], b2 * x2[..., 2:3]
        if diag:
            factor = (b1 * b2).sum(-1) + self.temperature_scale * (q1 * q2).sum(-1)
            return self.chemistry(x1[..., 3:], x2[..., 3:], diag=True) * factor
        factor = b1 @ b2.transpose(-1, -2) + self.temperature_scale * q1 @ q2.transpose(-1, -2)
        return self.chemistry(x1[..., 3:], x2[..., 3:]).to_dense() * factor


class _ExcessGibbsGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood, chemistry_width):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = _ExcessGibbsKernel(chemistry_width)

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


class ExcessGibbsSLEGP:
    def fit(self, basis, temperature_K, pair_descriptors, ln_gamma,
            lengthscale_starts=()):
        pair_descriptors = np.asarray(pair_descriptors, dtype=float)
        self.scaler = MinMaxScaler(feature_range=(-1, 1)).fit(pair_descriptors)
        self.width = pair_descriptors.shape[1]
        x = torch.as_tensor(self._inputs(basis, temperature_K, pair_descriptors), dtype=torch.float64)
        y = torch.as_tensor(np.asarray(ln_gamma, dtype=float), dtype=torch.float64)
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(1e-6)).double()
        self.model = _ExcessGibbsGP(x, y, likelihood, self.width).double()
        self.model.covar_module.chemistry.outputscale = 1.0
        self.model.covar_module.chemistry.base_kernel.lengthscale = 1.0
        self.model.covar_module.chemistry.base_kernel.alpha = 1.0
        likelihood.noise = 1e-3
        self.model.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, self.model)
        parameters = list(self.model.parameters())
        best = {"value": np.inf, "parameters": None}

        def assign(values):
            start = 0
            with torch.no_grad():
                for parameter in parameters:
                    count = parameter.numel()
                    parameter.copy_(torch.as_tensor(values[start:start + count]).reshape(parameter.shape))
                    start += count

        def objective(values):
            assign(values)
            self.model.zero_grad()
            try:
                with gpytorch.settings.max_cholesky_size(2048):
                    loss = -mll(self.model(x), y) * len(y)
                    loss.backward()
                value = float(loss.detach())
                gradient = np.concatenate([p.grad.detach().numpy().ravel() for p in parameters])
            except (RuntimeError, ValueError):
                return np.inf, np.zeros_like(values)
            if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
                return np.inf, np.zeros_like(values)
            if value < best["value"]:
                best.update(value=value, parameters=values.copy())
            return value, gradient

        starts = [np.concatenate([p.detach().numpy().ravel() for p in parameters])]
        for lengthscale in lengthscale_starts:
            self.model.covar_module.chemistry.base_kernel.lengthscale = float(lengthscale)
            starts.append(np.concatenate([p.detach().numpy().ravel() for p in parameters]))
        self.optimization_attempts = [
            minimize(objective, start, jac=True, method="L-BFGS-B") for start in starts]
        converged = [result for result in self.optimization_attempts
                     if result.success and np.isfinite(result.fun)]
        self.optimization = (min(converged, key=lambda result: result.fun)
                             if converged else min(self.optimization_attempts,
                                                   key=lambda result: result.fun if np.isfinite(result.fun) else np.inf))
        assign(self.optimization.x if converged else
               (best["parameters"] if best["parameters"] is not None else starts[0]))
        self.model.eval()
        return self

    def _inputs(self, basis, temperature_K, pair_descriptors):
        basis = np.asarray(basis, dtype=float).reshape(-1, 2)
        temperature_K = np.asarray(temperature_K, dtype=float).reshape(-1)
        chemistry = self.scaler.transform(np.asarray(pair_descriptors, dtype=float).reshape(-1, self.width))
        return np.column_stack((basis, T_REF_K / temperature_K - 1.0,
                                chemistry / np.sqrt(self.width)))

    def predict_ln_gamma(self, basis, temperature_K, pair_descriptors):
        x = torch.as_tensor(self._inputs(basis, temperature_K, pair_descriptors), dtype=torch.float64)
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(2048), gpytorch.settings.debug(False):
            return self.model(x).mean.numpy()

    def record(self):
        kernel = self.model.covar_module
        return {
            "optimizer_success": bool(self.optimization.success),
            "optimizer_message": str(self.optimization.message),
            "optimizer_attempts": len(self.optimization_attempts),
            "converged_attempts": sum(bool(result.success) for result in self.optimization_attempts),
            "likelihood_variance": float(self.model.likelihood.noise.detach()),
            "chemistry_variance": float(kernel.chemistry.outputscale.detach()),
            "chemistry_lengthscale": float(kernel.chemistry.base_kernel.lengthscale.detach()),
            "chemistry_alpha": float(kernel.chemistry.base_kernel.alpha.detach()),
            "temperature_scale": float(kernel.temperature_scale.detach()),
            "temperature_reference_K": T_REF_K,
        }
