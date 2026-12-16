"""Recommendation 1: learn shared x,T geometry and regularize private kernels.

Keeps the original zero mean, partner encoding, anchors, noise and rho bounds.
"""
from copy import deepcopy
import json
import numpy as np
import torch
import gpytorch
from scipy.optimize import minimize
from models.partner_sharing_gp import PartnerSharingGP, PartnerKernel, PartnerExactGP, DTYPE

CONFIGS = {
    'shared_rho015': {'family': 'shared', 'rho_prior_sd': .15, 'private_log_sd': None},
    'shared_rho050': {'family': 'shared', 'rho_prior_sd': .5, 'private_log_sd': None},
    'joint_rho015': {'family': 'joint', 'rho_prior_sd': .15, 'private_log_sd': .5},
    'joint_rho050': {'family': 'joint', 'rho_prior_sd': .5, 'private_log_sd': .5},
}


def log_constraint():
    return gpytorch.constraints.Positive(transform=torch.exp, inv_transform=torch.log)


def set_log_constraints(kernel):
    values = [kernel.outputscale.detach().clone(), kernel.base_kernel.lengthscale.detach().clone(),
              kernel.base_kernel.alpha.detach().clone()]
    kernel.register_constraint('raw_outputscale', log_constraint())
    kernel.base_kernel.register_constraint('raw_lengthscale', log_constraint())
    kernel.base_kernel.register_constraint('raw_alpha', log_constraint())
    kernel.outputscale, kernel.base_kernel.lengthscale, kernel.base_kernel.alpha = values


class AdaptivePartnerKernel(PartnerKernel):
    def __init__(self, records, common_min, common_span, shared_scales, shared_alpha, descriptor_mode, config):
        super().__init__(records, common_min, common_span, shared_scales, shared_alpha, descriptor_mode)
        self.config = config
        for kernel in self.private:
            set_log_constraints(kernel)
            for parameter in kernel.parameters():
                parameter.requires_grad_(config['family'] == 'joint')
        self.shared.register_constraint('raw_lengthscale', log_constraint())
        self.shared.register_constraint('raw_alpha', log_constraint())
        self.shared.lengthscale = torch.tensor(np.clip(shared_scales, .02, 100.), dtype=DTYPE)
        self.shared.alpha = torch.tensor(np.clip(shared_alpha, .02, 1e6), dtype=DTYPE)
        for parameter in self.shared.parameters():
            parameter.requires_grad_(True)

    def live_variances(self):
        return torch.stack([kernel.outputscale for kernel in self.private])

    def forward(self, x1, x2, diag=False, **kwargs):
        variances = self.live_variances()
        ids1, ids2 = x1[:, 2].long(), x2[:, 2].long()
        if diag:
            return variances[ids1]
        result = x1.new_zeros((len(x1), len(x2)))
        for task in torch.unique(ids1).tolist():
            a, b = torch.where(ids1 == task)[0], torch.where(ids2 == task)[0]
            if not len(b):
                continue
            block = self.private[task](self.local(x1[a], task), self.local(x2[b], task)).to_dense()
            result[a[:, None], b[None, :]] = (1-self.rho)*block
        if float(self.rho.detach()) != 0 or self.rho.requires_grad:
            z1 = 2*(x1[:, :2]-self.common_min)/self.common_span-1
            z2 = 2*(x2[:, :2]-self.common_min)/self.common_span-1
            block = self.shared(z1, z2).to_dense()
            if self.descriptor_mode:
                distance = (x1[:, 3, None]-x2[:, 3][None, :])/self.log_descriptor_scale.exp()
                block = block*torch.exp(-.5*distance.square())
            amplitude = torch.sqrt(variances[ids1, None]*variances[ids2][None, :])
            result = result+self.rho*amplitude*block
        return result


class AdaptivePartnerGP(PartnerSharingGP):
    def __init__(self, frame, branch_records, descriptor_mode, config_name):
        super().__init__(frame, branch_records, descriptor_mode)
        self.config_name = config_name
        self.config = deepcopy(CONFIGS[config_name])
        self.initial_records = deepcopy(self.records)
        self.kernel = AdaptivePartnerKernel(self.records, self.common_min, self.common_span,
            self.shared_scales, self.shared_alpha, descriptor_mode, self.config)
        with gpytorch.settings.min_fixed_noise(double_value=0.):
            self.model = PartnerExactGP(self.x, self.y, self.kernel).double()
        self.cache = {}

    def private_parameters(self):
        result = []
        for kernel in self.kernel.private:
            result += [kernel.raw_outputscale, kernel.base_kernel.raw_lengthscale, kernel.base_kernel.raw_alpha]
        return result

    def synchronize_records(self):
        for index, kernel in enumerate(self.kernel.private[:len(self.tasks)]):
            self.records[index].update(variance=float(kernel.outputscale.detach()),
                lengthscale=float(kernel.base_kernel.lengthscale.detach()),
                alpha=float(kernel.base_kernel.alpha.detach()))
        self.kernel.variances = self.kernel.live_variances().detach()
        self.cache = {}

    def fit(self, maxiter=90):
        if len(self.tasks) == 1:
            # No cross-partner evidence: preserve the independent benchmark.
            self.fit_record = {'status': 'single_training_partner_no_sharing', 'rho': 0.,
                               'descriptor_lengthscale': 1., 'configuration': self.config_name}
            for parameter in self.kernel.parameters():
                parameter.requires_grad_(False)
            return self
        learn_descriptor = self.descriptor_mode and self.descriptor_span > 0
        parameters = [self.kernel.rho, self.kernel.shared.raw_lengthscale, self.kernel.shared.raw_alpha]
        if learn_descriptor:
            parameters.append(self.kernel.log_descriptor_scale)
        private = self.private_parameters()
        private_centers = [p.detach().clone() for p in private]
        if self.config['family'] == 'joint':
            parameters += private
        sizes = [parameter.numel() for parameter in parameters]
        initial = np.concatenate([p.detach().numpy().ravel() for p in parameters])
        bounds = [(0., .5)] + [(np.log(.02), np.log(100.))]*2 + [(np.log(.02), np.log(1e6))]
        if learn_descriptor:
            bounds += [(np.log(.1), np.log(4.))]
        if self.config['family'] == 'joint':
            for center in private_centers:
                bounds += [(float(value)-1.5, float(value)+1.5) for value in center.reshape(-1)]
        best = {'value': np.inf}
        rejected, attempts = 0, []

        def unpack(values):
            offset = 0
            with torch.no_grad():
                for parameter, size in zip(parameters, sizes):
                    parameter.copy_(torch.tensor(values[offset:offset+size], dtype=DTYPE).reshape(parameter.shape))
                    offset += size

        def pack():
            return np.concatenate([p.detach().numpy().ravel() for p in parameters])

        def penalty_terms():
            # Weak data-independent priors on shared geometry in [-1,1] coordinates.
            shared_penalty = .5*(self.kernel.shared.raw_lengthscale/2.).square().sum()
            shared_penalty = shared_penalty+.5*(self.kernel.shared.raw_alpha/3.).square().sum()
            sharing_penalty = .5*(self.kernel.rho/self.config['rho_prior_sd']).square()
            descriptor_penalty = .5*self.kernel.log_descriptor_scale.square() if learn_descriptor else self.kernel.rho.new_zeros(())
            private_penalty = self.kernel.rho.new_zeros(())
            if self.config['family'] == 'joint':
                for parameter, center in zip(private, private_centers):
                    private_penalty = private_penalty+.5*((parameter-center)/self.config['private_log_sd']).square().sum()
            return shared_penalty, sharing_penalty, descriptor_penalty, private_penalty

        def objective(values):
            nonlocal rejected
            unpack(values)
            self.kernel.zero_grad()
            try:
                factor, scale, jitter = self.factor(self.x)
                whitened_y = self.y/scale
                weights = torch.cholesky_solve(whitened_y[:, None], factor).squeeze(-1)
                nll = .5*(whitened_y@weights)+factor.diag().log().sum()+scale.log().sum()+.5*len(self.y)*np.log(2*np.pi)
                penalties = penalty_terms()
                loss = nll+sum(penalties)
                loss.backward()
                gradient = np.concatenate([p.grad.detach().numpy().ravel() if p.grad is not None else np.zeros(p.numel()) for p in parameters])
                value = float(loss.detach())
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    raise ValueError('Nonfinite adaptive marginal likelihood')
                if value < best['value']:
                    best.update(value=value, values=values.copy(), nll=float(nll.detach()),
                        penalties=[float(p.detach()) for p in penalties], jitter=jitter)
                return value, gradient
            except (RuntimeError, ValueError):
                rejected += 1
                return np.inf, np.zeros(len(values))

        # rho=0 with all private parameters at their benchmark values is an
        # explicit candidate. Shared prior modes make its objective comparable.
        baseline = initial.copy()
        baseline[:4] = 0.
        if learn_descriptor:
            baseline[4] = 0.
        baseline_value = objective(baseline)[0]
        starts = [('benchmark_geometry', .05, initial[1:3], initial[3]),
                  ('moderate_geometry', .2, np.log([.5, .5]), 0.)]
        for label, rho, geometry, alpha in starts:
            start = initial.copy()
            start[0], start[1:3], start[3] = rho, geometry, alpha
            result = minimize(objective, start, jac=True, method='L-BFGS-B', bounds=bounds,
                options={'maxiter': maxiter, 'ftol': 1e-9, 'gtol': 1e-5, 'maxls': 25})
            attempts.append({'start': label, 'success': bool(result.success), 'iterations': int(result.nit),
                'message': str(result.message), 'objective': float(result.fun) if np.isfinite(result.fun) else None})
        if 'values' not in best:
            raise RuntimeError('No finite adaptive fit, including the benchmark limit')
        unpack(best['values'])
        for parameter in self.kernel.parameters():
            parameter.requires_grad_(False)
        self.synchronize_records()
        changes = []
        for before, after in zip(self.initial_records, self.records):
            changes.append({name: float(np.log(after[name]/before[name])) for name in ['variance', 'lengthscale', 'alpha']})
        self.fit_record = {'status': 'completed', 'configuration': self.config_name,
            'rho': float(self.kernel.rho), 'descriptor_lengthscale': float(self.kernel.log_descriptor_scale.exp()),
            'shared_lengthscales': self.kernel.shared.lengthscale.detach().reshape(-1).tolist(),
            'shared_alpha': float(self.kernel.shared.alpha), 'baseline_objective': baseline_value,
            'objective': best['value'], 'negative_log_marginal_likelihood': best['nll'],
            'penalties': dict(zip(['shared_geometry', 'sharing_strength', 'descriptor_scale', 'private_movement'], best['penalties'])),
            'normalized_rescue_jitter': best['jitter'], 'n_rejected_proposals': rejected,
            'attempts': attempts, 'any_optimizer_success': any(a['success'] for a in attempts),
            'n_fitted_parameters': len(initial), 'private_log_changes': changes,
            'retention_policy': 'Best finite regularized-MLL iterate, including the exact independent statistical limit; all convergence flags retained'}
        return self

    def record(self):
        record = super().record()
        record.update(model='Adaptive shared/private 2D GPyTorch RQ kernels, float64 exact conditioning',
            configuration=self.config_name, configuration_settings=self.config,
            private_kernels='Learned under log-parameter priors centered on independent fits' if self.config['family']=='joint' else 'Frozen independent benchmark kernels',
            shared_geometry='Learned 2D ARD lengthscales and RQ alpha',
            shared_geometry_prior='log(lengthscale) Normal(0,2), log(alpha) Normal(0,3)',
            rho_prior='Half-normal scale '+str(self.config['rho_prior_sd'])+', rho bounds unchanged [0,0.5]',
            private_prior='Independent log-parameter Normal(log(benchmark),0.5), bounded to +/-1.5' if self.config['family']=='joint' else None,
            noise='White and Gaussian likelihood variances remain frozen at the benchmark values',
            initial_training_records={key: value for key, value in zip(self.tasks, self.initial_records)},
            fitted_shared_lengthscales=self.kernel.shared.lengthscale.detach().reshape(-1).tolist(),
            fitted_shared_alpha=float(self.kernel.shared.alpha))
        return record
