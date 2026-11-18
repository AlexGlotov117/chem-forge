"""GPyTorch counterpart of ACAL mlAux.buildGP for experimental binary SLE.

Inputs and scaler are supplied by the original ACAL run. No chemical encoding.
Uses float64, zero mean, isotropic RQ + White, learned Gaussian noise, and
SciPy L-BFGS-B, matching the experimental upstream configuration.
"""
import numpy as np
import torch
import gpytorch
from scipy.optimize import minimize
from linear_operator.utils.errors import NotPSDError


class WhiteKernel(gpytorch.kernels.Kernel):
    """Independent latent white noise (distinct from observation noise)."""

    def __init__(self):
        super().__init__()
        self.register_parameter('raw_variance', torch.nn.Parameter(torch.zeros(())))
        self.register_constraint('raw_variance', gpytorch.constraints.Positive())

    @property
    def variance(self):
        return self.raw_variance_constraint.transform(self.raw_variance)

    def forward(self, x1, x2, diag=False, **kwargs):
        same = x1.shape == x2.shape and torch.equal(x1, x2)
        if diag:
            return self.variance * x1.new_full((x1.shape[-2],), float(same))
        if same:
            return self.variance * torch.eye(x1.shape[-2], dtype=x1.dtype, device=x1.device)
        return x1.new_zeros((x1.shape[-2], x2.shape[-2]))


class ExactSLEGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.rq = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel())
        self.white = WhiteKernel()

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.rq(x) + self.white(x)
        )


class AbranchesSLETorch:
    def fit(self, x, gamma, scaler):
        self.scaler = scaler
        x = torch.as_tensor(scaler.transform(x), dtype=torch.float64)
        y = torch.as_tensor(np.log(gamma).reshape(-1), dtype=torch.float64)
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(1e-6)
        ).double()
        self.model = ExactSLEGP(x, y, likelihood).double()
        self.model.rq.outputscale = 1.0
        self.model.rq.base_kernel.lengthscale = 1.0
        self.model.rq.base_kernel.alpha = 1.0
        self.model.white.initialize(raw_variance=self.model.white.raw_variance_constraint.inverse_transform(torch.tensor(1.0, dtype=torch.float64)))
        likelihood.noise = 1e-5
        self.model.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, self.model)
        parameters = list(self.model.parameters())
        self.rejected_steps = 0
        best = {'loss': np.inf, 'values': None}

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
                loss = -mll(self.model(x), y) * len(y)
                loss.backward()
            except NotPSDError:
                # Reject a numerically invalid line-search proposal without
                # changing the kernel, data, or adding parameter bounds.
                self.rejected_steps += 1
                return np.inf, np.zeros_like(values)
            gradient = np.concatenate([p.grad.detach().numpy().ravel() for p in parameters])
            value = float(loss.detach())
            if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
                self.rejected_steps += 1
                return np.inf, np.zeros_like(values)
            if value < best['loss']:
                best.update(loss=value, values=values.copy())
            return value, gradient

        initial = np.concatenate([p.detach().numpy().ravel() for p in parameters])
        self.optimization = minimize(objective, initial, jac=True, method='L-BFGS-B')
        self.used_best_finite_iterate = not self.optimization.success
        unpack(best['values'] if self.used_best_finite_iterate else self.optimization.x)
        self.fitted_loss = best['loss'] if self.used_best_finite_iterate else float(self.optimization.fun)
        self.model.eval()
        return self

    def predict(self, x):
        x = torch.as_tensor(self.scaler.transform(np.asarray(x).reshape(-1, 2)), dtype=torch.float64)
        # Latent posterior, as in GPflow predict_f: excludes likelihood noise,
        # includes the latent White kernel. No lognormal mean correction.
        with torch.no_grad():
            posterior = self.model(x)
            mean = np.exp(posterior.mean.numpy())
            std = mean * np.sqrt(posterior.variance.numpy())
        return mean, std

    def parameters_record(self):
        return {
            'rq_variance': self.model.rq.outputscale.item(),
            'lengthscale': self.model.rq.base_kernel.lengthscale.item(),
            'rq_alpha': self.model.rq.base_kernel.alpha.item(),
            'white_variance': self.model.white.variance.item(),
            'likelihood_variance': self.model.likelihood.noise.item(),
            'optimizer_success': bool(self.optimization.success),
            'optimizer_message': str(self.optimization.message),
            'negative_log_marginal_likelihood': self.fitted_loss,
            'rejected_nonfinite_or_nonpositive_definite_steps': self.rejected_steps,
            'used_best_finite_iterate_after_optimizer_failure': self.used_best_finite_iterate,
        }
