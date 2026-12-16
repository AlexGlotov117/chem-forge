"""Strict two-input, independent component GP representation of Code 11."""
import numpy as np
import torch
import gpytorch
from sklearn.preprocessing import MinMaxScaler
from models.abranches_sle_torch import ExactSLEGP


class Code11BranchGP:
    """One GP for a (mixture, solid-component) pair, with overall x1,T inputs."""
    uses_overall_x1 = True

    @classmethod
    def from_reference(cls, training, record):
        self = cls()
        self.scaler = MinMaxScaler(feature_range=(-1, 1)).fit(
            np.array([record['input_min'], record['input_max']], dtype=float))
        self.training = training.copy()
        x = torch.as_tensor(self.scaler.transform(training[['x1', 'T_K']].to_numpy(float)), dtype=torch.float64)
        y = torch.as_tensor(np.log(training.gamma.to_numpy(float)), dtype=torch.float64)
        # A zero floor permits exact transfer of GPflow's noise at its 1e-6 bound.
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.Positive()).double()
        self.model = ExactSLEGP(x, y, likelihood).double()
        parameters = record['kernel']
        value = lambda v: torch.tensor(v, dtype=torch.float64)
        self.model.rq.outputscale = value(parameters['.kernels[0].variance'])
        self.model.rq.base_kernel.lengthscale = value(parameters['.kernels[0].lengthscales'])
        self.model.rq.base_kernel.alpha = value(parameters['.kernels[0].alpha'])
        self.model.white.initialize(raw_variance=self.model.white.raw_variance_constraint.inverse_transform(
            value(parameters['.kernels[1].variance'])))
        likelihood.noise = value(record['likelihood_variance'])
        self.model.eval()
        self.reference_record = record
        return self

    def predict_ln(self, inputs, variance=True):
        query = torch.as_tensor(self.scaler.transform(np.asarray(inputs, dtype=float)), dtype=torch.float64)
        means, deviations = [], []
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(2048):
            if self.model.prediction_strategy is None:
                self.model(query[:1]).mean
            if not variance:
                weights = self.model.prediction_strategy.mean_cache
                for chunk in query.split(2048):
                    means.append((self.model.rq(chunk, self.model.train_inputs[0]).to_dense() @ weights).numpy())
                return np.concatenate(means), None
            for chunk in query.split(512):
                posterior = self.model(chunk)
                means.append(posterior.mean.numpy())
                deviations.append(np.sqrt(posterior.variance.numpy()))
        return np.concatenate(means), np.concatenate(deviations) if variance else None

    def predict(self, inputs):
        mean, _ = self.predict_ln(inputs, variance=False)
        return np.exp(mean), None

    @classmethod
    def fit_independent(cls, training, reference_record):
        """Fit the same local model from Code 11's default initialization, not its fitted solution."""
        from copy import deepcopy
        from scipy.optimize import minimize
        start_record = deepcopy(reference_record)
        start_record['kernel'] = {'.kernels[0].variance': 1.0, '.kernels[0].lengthscales': 1.0,
                                  '.kernels[0].alpha': 1.0, '.kernels[1].variance': 1.0}
        start_record['likelihood_variance'] = 1e-5
        self = cls.from_reference(training, start_record)
        constraint = gpytorch.constraints.GreaterThan(torch.tensor(1e-6, dtype=torch.float64))
        self.model.likelihood.noise_covar.register_constraint('raw_noise', constraint)
        self.model.likelihood.noise = torch.tensor(1e-5, dtype=torch.float64)
        self.model.train()
        x, y = self.model.train_inputs[0], self.model.train_targets
        base = self.model.rq.base_kernel
        parameters = [base.raw_alpha, base.raw_lengthscale, self.model.rq.raw_outputscale,
                      self.model.white.raw_variance, self.model.likelihood.noise_covar.raw_noise]
        initial = np.concatenate([p.detach().numpy().ravel() for p in parameters])
        best = {'loss': np.inf, 'values': initial.copy()}
        rejected = 0
        eye = torch.eye(len(y), dtype=torch.float64)

        def unpack(values):
            offset = 0
            with torch.no_grad():
                for parameter in parameters:
                    size = parameter.numel()
                    parameter.copy_(torch.tensor(values[offset:offset+size], dtype=torch.float64).reshape(parameter.shape))
                    offset += size

        def objective(values):
            nonlocal rejected
            unpack(values)
            self.model.zero_grad()
            try:
                covariance = self.model.rq(x).to_dense() + (self.model.white.variance+self.model.likelihood.noise)*eye
                factor = torch.linalg.cholesky(covariance)
                weights = torch.cholesky_solve(y[:, None], factor).squeeze(-1)
                loss = 0.5*(y@weights)+factor.diag().log().sum()+0.5*len(y)*np.log(2*np.pi)
                loss.backward()
                gradient = np.concatenate([p.grad.numpy().ravel() for p in parameters])
                value = float(loss.detach())
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    raise ValueError('Nonfinite objective')
                if value < best['loss']:
                    best.update(loss=value, values=values.copy())
                return value, gradient
            except (RuntimeError, ValueError):
                rejected += 1
                return np.inf, np.zeros_like(values)
        result = minimize(objective, initial, jac=True, method='L-BFGS-B')
        unpack(result.x if result.success and np.isfinite(result.fun) else best['values'])
        self.model.eval()
        self.optimization_record = {'mode': 'Independent marginal-likelihood fit from all-one kernel parameters and noise=1e-5',
            'optimizer_success': bool(result.success), 'optimizer_message': str(result.message),
            'n_iterations': int(result.nit), 'n_rejected_proposals': rejected,
            'negative_log_marginal_likelihood': float(result.fun) if result.success and np.isfinite(result.fun) else best['loss']}
        return self

    def parameter_record(self):
        base = self.model.rq.base_kernel
        return {'variance': self.model.rq.outputscale.item(), 'lengthscale': base.lengthscale.item(),
            'alpha': base.alpha.item(), 'white_variance': self.model.white.variance.item(),
            'likelihood_variance': self.model.likelihood.noise.item(),
            'input_min': self.scaler.data_min_.tolist(), 'input_max': self.scaler.data_max_.tolist(),
            'optimization': getattr(self, 'optimization_record', {'mode': 'Code 11 parameter transfer; no fitting'})}

    @classmethod
    def from_fitted_record(cls, training, fitted):
        record = {'input_min': fitted['input_min'], 'input_max': fitted['input_max'],
            'kernel': {'.kernels[0].variance': fitted['variance'], '.kernels[0].lengthscales': fitted['lengthscale'],
                       '.kernels[0].alpha': fitted['alpha'], '.kernels[1].variance': fitted['white_variance']},
            'likelihood_variance': fitted['likelihood_variance']}
        self = cls.from_reference(training, record)
        self.optimization_record = fitted['optimization']
        return self
