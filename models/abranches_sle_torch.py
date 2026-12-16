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


class ScaledSLEPriorMean(gpytorch.means.Mean):
    """Fixed training-estimated ln(gamma) mean in scaled x_i,T coordinates."""
    def __init__(self, inputs, targets, kind, angle_degrees=45.0, center=(1.0, 0.0)):
        super().__init__()
        if inputs.shape[-1] < 2:
            raise ValueError("SLE prior means require both composition and temperature.")
        if kind not in {"linear", "radial"}:
            raise ValueError("Prior mean must be linear or radial.")
        if not np.isfinite(angle_degrees) or np.asarray(center).shape != (2,) or not np.isfinite(center).all():
            raise ValueError("Prior direction and two-coordinate center must be finite.")
        self.kind = kind
        angle = np.deg2rad(angle_degrees)
        self.register_buffer("direction", torch.tensor([np.cos(angle), np.sin(angle)], dtype=torch.float64))
        self.register_buffer("center", torch.tensor(center, dtype=torch.float64))
        feature = self.feature(inputs).detach().numpy()
        coefficients = np.linalg.lstsq(np.column_stack((np.ones(len(feature)), feature)), targets, rcond=None)[0]
        self.register_buffer("coefficients", torch.tensor(coefficients, dtype=torch.float64))
        self.record = {"kind": kind, "angle_degrees": angle_degrees,
                       "center_scaled_xT": list(center), "coefficients": coefficients.tolist(),
                       "estimation": "least squares using training ln(gamma), including virtual anchors only"}

    def feature(self, x):
        z = x[..., :2]
        if self.kind == "linear":
            return z @ self.direction
        if self.kind == "radial":
            return torch.linalg.vector_norm(z - self.center, dim=-1)
        raise ValueError(self.kind)

    def forward(self, x):
        return self.coefficients[0] + self.coefficients[1] * self.feature(x)


class DirectionalRQKernel(gpytorch.kernels.RQKernel):
    """Two x,T scales plus the original shared chemistry-block scale."""
    def __init__(self, perpendicular_long_axis=False, cross_path_prior=False):
        super().__init__()
        self.perpendicular_long_axis = perpendicular_long_axis
        self.register_parameter('raw_xt_scales', torch.nn.Parameter(torch.zeros(2)))
        self.register_constraint('raw_xt_scales', gpytorch.constraints.Positive())
        initial = torch.tensor([1e-3, 1.0]) if perpendicular_long_axis else torch.ones(2)
        self.initialize(raw_xt_scales=self.raw_xt_scales_constraint.inverse_transform(initial))
        if cross_path_prior:
            self.register_prior('cross_path_log_ratio_prior',
                                gpytorch.priors.NormalPrior(float(np.log(3.0)), 1.0),
                                lambda module: torch.log(module.xt_scales[1] / module.xt_scales[0]))

    @property
    def xt_scales(self):
        scales = self.raw_xt_scales_constraint.transform(self.raw_xt_scales)
        if self.perpendicular_long_axis:
            # Primary input is perpendicular; keep the covariance long axis
            # perpendicular even when optimizing both positive scales.
            return torch.stack((scales[1] + scales[0], scales[1]))
        return scales

    def forward(self, x1, x2, **kwargs):
        def rescale(x):
            # RQKernel applies its original scalar lengthscale afterwards.
            return torch.cat((x[..., :2] * self.lengthscale / self.xt_scales,
                              x[..., 2:]), dim=-1)
        return super().forward(rescale(x1), rescale(x2), **kwargs)


class ExactSLEGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood, anisotropic_xt=False, perpendicular_long_axis=False,
                 cross_path_prior=False):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.rq = gpytorch.kernels.ScaleKernel(
            DirectionalRQKernel(perpendicular_long_axis, cross_path_prior) if anisotropic_xt else gpytorch.kernels.RQKernel())
        if anisotropic_xt and x.shape[-1] == 2:
            # No chemistry block uses the original scalar lengthscale here.
            self.rq.base_kernel.raw_lengthscale.requires_grad_(False)
        self.white = WhiteKernel()

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.rq(x) + self.white(x)
        )


class AbranchesSLETorch:
    def fit(self, x, gamma, scaler, lengthscale_starts=(), fixed_white_variance=None,
            max_cholesky_size=2048, prior_mean=None, anisotropic_xt=False,
            perpendicular_long_axis=False, cross_path_prior=False):
        self.scaler = scaler
        self.fixed_white_variance = fixed_white_variance
        self.max_cholesky_size = int(max_cholesky_size)
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] < 1:
            raise ValueError("GP inputs must be a 2D array with at least one feature column.")
        self.input_width = x.shape[1]
        x = torch.as_tensor(scaler.transform(x), dtype=torch.float64)
        y = torch.as_tensor(np.log(gamma).reshape(-1), dtype=torch.float64)
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(1e-6)
        ).double()
        if perpendicular_long_axis and not anisotropic_xt:
            raise ValueError('Perpendicular long-axis constraint requires anisotropic x,T scales.')
        self.model = ExactSLEGP(x, y, likelihood, anisotropic_xt, perpendicular_long_axis,
                               cross_path_prior).double()
        self.cross_path_prior = cross_path_prior
        self.prior_mean_record = {"kind": "zero"}
        if prior_mean is not None:
            self.model.mean_module = ScaledSLEPriorMean(x, y.numpy(), **prior_mean)
            self.prior_mean_record = self.model.mean_module.record
        self.model.rq.outputscale = 1.0
        self.model.rq.base_kernel.lengthscale = 1.0
        self.model.rq.base_kernel.alpha = 1.0
        self.model.white.initialize(raw_variance=self.model.white.raw_variance_constraint.inverse_transform(torch.tensor(1.0, dtype=torch.float64)))
        if fixed_white_variance is not None:
            if fixed_white_variance <= 0:
                raise ValueError("Fixed latent white variance must be positive.")
            self.model.white.initialize(raw_variance=self.model.white.raw_variance_constraint.inverse_transform(
                torch.tensor(float(fixed_white_variance), dtype=torch.float64)))
            self.model.white.raw_variance.requires_grad_(False)
        likelihood.noise = 1e-5
        self.model.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, self.model)
        parameters = [parameter for parameter in self.model.parameters()
                      if parameter.requires_grad]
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
                with gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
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

        starts = [np.concatenate([p.detach().numpy().ravel() for p in parameters])]
        for lengthscale in lengthscale_starts:
            self.model.rq.base_kernel.lengthscale = float(lengthscale)
            starts.append(np.concatenate([p.detach().numpy().ravel() for p in parameters]))
        self.optimization_attempts = [
            minimize(objective, start, jac=True, method='L-BFGS-B') for start in starts]
        converged = [result for result in self.optimization_attempts
                     if result.success and np.isfinite(result.fun)]
        self.optimization = (min(converged, key=lambda result: result.fun)
                             if converged else min(self.optimization_attempts,
                                                   key=lambda result: result.fun if np.isfinite(result.fun) else np.inf))
        self.used_best_finite_iterate = not self.optimization.success
        unpack(best['values'] if self.used_best_finite_iterate and best['values'] is not None
               else self.optimization.x)
        self.fitted_loss = best['loss'] if self.used_best_finite_iterate else float(self.optimization.fun)
        self.model.eval()
        return self

    def predict(self, x):
        x = torch.as_tensor(self.scaler.transform(np.asarray(x).reshape(-1, getattr(self, "input_width", 2))), dtype=torch.float64)
        # Latent posterior, as in GPflow predict_f: excludes likelihood noise,
        # includes the latent White kernel. No lognormal mean correction.
        with torch.no_grad():
            with gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
                posterior = self.model(x)
                mean = np.exp(posterior.mean.numpy())
                std = mean * np.sqrt(posterior.variance.numpy())
        return mean, std

    def predict_mean(self, x):
        """Latent posterior mean only, for dense phase-diagram queries."""
        x = torch.as_tensor(self.scaler.transform(np.asarray(x).reshape(-1, getattr(self, "input_width", 2))), dtype=torch.float64)
        with torch.no_grad():
            with gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
                return np.exp(self.model(x).mean.numpy())

    def predict_mean_fast(self, x):
        """Same exact posterior mean using the cached training solve directly."""
        x = torch.as_tensor(self.scaler.transform(np.asarray(x).reshape(-1, getattr(self, "input_width", 2))), dtype=torch.float64)
        with torch.no_grad():
            with gpytorch.settings.max_cholesky_size(2048):
                if self.model.prediction_strategy is None:
                    self.model(x[:1]).mean
                alpha = self.model.prediction_strategy.mean_cache
                train_x = self.model.train_inputs[0]
                mean_ln = (self.model.mean_module(x) +
                           self.model.rq(x, train_x).to_dense() @ alpha)
                return np.exp(mean_ln.numpy())

    def parameters_record(self):
        return {
            'xt_lengthscales': (self.model.rq.base_kernel.xt_scales.detach().tolist()
                               if isinstance(self.model.rq.base_kernel, DirectionalRQKernel) else None),
            'perpendicular_long_axis_constraint': getattr(self.model.rq.base_kernel, 'perpendicular_long_axis', False),
            'soft_cross_path_prior': getattr(self, 'cross_path_prior', False),
            'prior_mean': getattr(self, 'prior_mean_record', {'kind': 'zero'}),
            'rq_variance': self.model.rq.outputscale.item(),
            'lengthscale': self.model.rq.base_kernel.lengthscale.item(),
            'rq_alpha': self.model.rq.base_kernel.alpha.item(),
            'white_variance': self.model.white.variance.item(),
            'white_variance_fixed': self.fixed_white_variance is not None,
            'likelihood_variance': self.model.likelihood.noise.item(),
            'optimizer_success': bool(self.optimization.success),
            'optimizer_message': str(self.optimization.message),
            'optimizer_attempts': len(self.optimization_attempts),
            'converged_attempts': sum(bool(result.success) for result in self.optimization_attempts),
            'negative_log_marginal_likelihood': self.fitted_loss,
            'rejected_nonfinite_or_nonpositive_definite_steps': self.rejected_steps,
            'used_best_finite_iterate_after_optimizer_failure': self.used_best_finite_iterate,
            'max_cholesky_size': self.max_cholesky_size,
        }
