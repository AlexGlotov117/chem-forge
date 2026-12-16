"""Partially pooled 2D partner GPs with frozen independent branch kernels.

The zero-sharing limit is the independent benchmark, in exact arithmetic.
Only the sharing fraction and (in descriptor mode) descriptor length scale
are fitted. All targets enter Gaussian conditioning once.
"""
from copy import deepcopy
import numpy as np
import torch
import gpytorch
from scipy.optimize import minimize

DTYPE = torch.float64


class PartnerKernel(gpytorch.kernels.Kernel):
    def __init__(self, records, common_min, common_span, shared_scales, shared_alpha,
                 descriptor_mode=False):
        super().__init__()
        self.descriptor_mode = descriptor_mode
        self.register_parameter('rho', torch.nn.Parameter(torch.tensor(0., dtype=DTYPE)))
        self.register_parameter('log_descriptor_scale', torch.nn.Parameter(torch.tensor(0., dtype=DTYPE)))
        self.register_buffer('common_min', torch.tensor(common_min, dtype=DTYPE))
        self.register_buffer('common_span', torch.tensor(common_span, dtype=DTYPE))
        self.private = torch.nn.ModuleList()
        self.records = deepcopy(records)
        for record in records:
            kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel()).double()
            kernel.outputscale = torch.tensor(record['variance'], dtype=DTYPE)
            kernel.base_kernel.lengthscale = torch.tensor(record['lengthscale'], dtype=DTYPE)
            kernel.base_kernel.alpha = torch.tensor(record['alpha'], dtype=DTYPE)
            for parameter in kernel.parameters():
                parameter.requires_grad_(False)
            self.private.append(kernel)
        shared = gpytorch.kernels.RQKernel(ard_num_dims=2).double()
        shared.lengthscale = torch.tensor(shared_scales, dtype=DTYPE)
        shared.alpha = torch.tensor(shared_alpha, dtype=DTYPE)
        for parameter in shared.parameters():
            parameter.requires_grad_(False)
        self.shared = shared
        self.register_buffer('variances', torch.tensor([r['variance'] for r in records], dtype=DTYPE))
        self.register_buffer('whites', torch.tensor([r['white_variance'] for r in records], dtype=DTYPE))
        self.register_buffer('noises', torch.tensor([r['likelihood_variance'] for r in records], dtype=DTYPE))

    def local(self, values, task):
        record = self.records[task]
        lo = values.new_tensor([0., record['input_min'][1]])
        span = values.new_tensor([1., record['input_max'][1]-record['input_min'][1]])
        return 2*(values[:, :2]-lo)/span-1

    def forward(self, x1, x2, diag=False, **kwargs):
        if diag:
            # Sharing changes correlations, not the smooth marginal variance.
            return self.variances[x1[:, 2].long()]
        ids1, ids2 = x1[:, 2].long(), x2[:, 2].long()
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
            amplitudes = torch.sqrt(self.variances[ids1, None]*self.variances[ids2][None, :])
            result = result+self.rho*amplitudes*block
        return result


class PartnerExactGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, kernel):
        noise = kernel.noises[x[:, 2].long()]
        likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=noise).double()
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel

    def forward(self, x):
        covariance = self.covar_module(x).to_dense()
        covariance = covariance+torch.diag(self.covar_module.whites[x[:, 2].long()])
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), covariance)


class PartnerSharingGP:
    def __init__(self, frame, branch_records, descriptor_mode=False):
        self.frame = frame.copy()
        self.descriptor_mode = descriptor_mode
        self.tasks = sorted(branch_records)
        self.task_ids = {key: index for index, key in enumerate(self.tasks)}
        self.records = [deepcopy(branch_records[key]) for key in self.tasks]
        self.descriptor_min = float(frame.partner_descriptor.min())
        self.descriptor_span = float(frame.partner_descriptor.max()-self.descriptor_min)
        self.common_min = frame[['x_i', 'T_K']].min().to_numpy(float)
        self.common_span = frame[['x_i', 'T_K']].max().to_numpy(float)-self.common_min
        self.common_span[self.common_span == 0] = 1.
        # Geometry of the shared component uses frozen, numerically usable local
        # training fits only. The descriptor is not used to rotate x or T.
        usable = [r for r in self.records if r.get('independent_condition_number', np.inf) < 1e14]
        if not usable:
            scales, alpha = np.ones(2), 1.
        else:
            local_scales = [[r['lengthscale']/self.common_span[0],
                r['lengthscale']*(r['input_max'][1]-r['input_min'][1])/self.common_span[1]] for r in usable]
            scales = np.exp(np.median(np.log(np.maximum(local_scales, 1e-8)), axis=0))
            alpha = float(np.exp(np.median(np.log([r['alpha'] for r in usable]))))
        self.shared_scales, self.shared_alpha = scales, alpha
        self.x = torch.tensor(np.column_stack((
            frame[['x_i', 'T_K']].to_numpy(float),
            frame.partner_key.map(self.task_ids).to_numpy(int),
            self.scale_descriptor(frame.partner_descriptor.to_numpy(float)))), dtype=DTYPE)
        self.y = torch.tensor(np.log(frame.gamma.to_numpy(float)), dtype=DTYPE)
        self.kernel = PartnerKernel(self.records, self.common_min, self.common_span, scales, alpha, descriptor_mode)
        self.model = PartnerExactGP(self.x, self.y, self.kernel).double()
        self.fit_record = {}
        self.cache = {}

    def scale_descriptor(self, values):
        return (np.asarray(values)-self.descriptor_min)/(self.descriptor_span or 1.)

    def factor(self, x):
        ids = x[:, 2].long()
        covariance = self.kernel(x).to_dense()+torch.diag(self.kernel.whites[ids]+self.kernel.noises[ids])
        scale = covariance.diag().sqrt()
        normalized = covariance/scale[:, None]/scale[None, :]
        # Diagonal whitening preserves the statistical model; any rescue jitter
        # is separately recorded and is not described as measurement noise.
        for jitter in (0., 1e-12, 1e-10, 1e-8):
            factor, info = torch.linalg.cholesky_ex(normalized+jitter*torch.eye(len(x), dtype=DTYPE))
            if int(info.max()) == 0:
                return factor, scale, jitter
        raise RuntimeError('Shared covariance is not positive definite after recorded rescue jitter.')

    def fit(self):
        if len(self.tasks) == 1:
            self.fit_record = {'status': 'single_training_partner_no_sharing', 'rho': 0., 'descriptor_lengthscale': 1.}
            self.kernel.rho.requires_grad_(False)
            self.kernel.log_descriptor_scale.requires_grad_(False)
            return self
        learn_descriptor = self.descriptor_mode and self.descriptor_span > 0
        parameters = [self.kernel.rho]+([self.kernel.log_descriptor_scale] if learn_descriptor else [])
        attempts, best = [], {'value': np.inf}
        def unpack(values):
            with torch.no_grad():
                self.kernel.rho.fill_(float(values[0]))
                self.kernel.log_descriptor_scale.fill_(float(values[1]) if learn_descriptor else 0.)

        def objective(values):
            unpack(values)
            self.kernel.zero_grad()
            try:
                factor, scale, jitter = self.factor(self.x)
                whitened_y = self.y/scale
                weights = torch.cholesky_solve(whitened_y[:, None], factor).squeeze(-1)
                nll = .5*(whitened_y@weights)+factor.diag().log().sum()+scale.log().sum()+.5*len(self.y)*np.log(2*np.pi)
                # Half-normal shrinkage on correlation fraction; log-normal
                # regularization on normalized descriptor length scale.
                penalty = .5*(self.kernel.rho/.15).square()
                if learn_descriptor:
                    penalty = penalty+.5*self.kernel.log_descriptor_scale.square()
                loss = nll+penalty
                loss.backward()
                gradient = np.array([float(p.grad) for p in parameters])
                value = float(loss.detach())
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    raise ValueError('Nonfinite sharing objective')
                if value < best['value']:
                    best.update(value=value, values=np.asarray(values).copy(),
                                nll=float(nll.detach()), penalty=float(penalty.detach()), jitter=jitter)
                return value, gradient
            except (RuntimeError, ValueError):
                return np.inf, np.zeros(len(values))
        baseline = np.array([0., 0.] if learn_descriptor else [0.])
        baseline_value = objective(baseline)[0]
        for start in (0., .05, .2):
            initial = np.array([start, 0.] if learn_descriptor else [start])
            result = minimize(objective, initial, jac=True, method='L-BFGS-B',
                              bounds=[(0., .5)]+([(np.log(.1), np.log(4.))] if learn_descriptor else []),
                              options={'maxiter': 80, 'ftol': 1e-10, 'gtol': 1e-5})
            attempts.append({'start_rho': start, 'success': bool(result.success),
                             'message': str(result.message), 'iterations': int(result.nit),
                             'objective': float(result.fun) if np.isfinite(result.fun) else None})
        if 'values' not in best:
            raise RuntimeError('No finite sharing fit, including zero-sharing benchmark.')
        unpack(best['values'])
        self.kernel.rho.requires_grad_(False)
        self.kernel.log_descriptor_scale.requires_grad_(False)
        self.fit_record = {'status': 'completed', 'rho': float(self.kernel.rho),
            'descriptor_lengthscale': float(self.kernel.log_descriptor_scale.exp()),
            'learned_descriptor_scale': learn_descriptor, 'baseline_objective': baseline_value,
            'objective': best['value'], 'negative_log_marginal_likelihood': best['nll'],
            'regularization_penalty': best['penalty'], 'normalized_rescue_jitter': best['jitter'],
            'attempts': attempts, 'any_optimizer_success': any(a['success'] for a in attempts),
            'retention_policy': 'Lowest finite penalized MLL, including rho=0; best iterate retained and optimizer flags exposed'}
        return self

    def add_unseen_task(self, key, descriptor):
        if key in self.task_ids:
            return self.task_ids[key]
        # There are no observations of this task. Its independent correction has
        # zero posterior mean; a median training prior supplies its variance.
        record = {}
        for column in ('variance', 'lengthscale', 'alpha', 'white_variance', 'likelihood_variance'):
            record[column] = float(np.median([r[column] for r in self.records]))
        record['input_min'] = [0., float(self.common_min[1])]
        record['input_max'] = [1., float(self.common_min[1]+self.common_span[1])]
        self.task_ids[key] = len(self.records)
        self.records.append(record)
        kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel()).double()
        kernel.outputscale = torch.tensor(record['variance'], dtype=DTYPE)
        kernel.base_kernel.lengthscale = torch.tensor(record['lengthscale'], dtype=DTYPE)
        kernel.base_kernel.alpha = torch.tensor(record['alpha'], dtype=DTYPE)
        for parameter in kernel.parameters():
            parameter.requires_grad_(False)
        self.kernel.private.append(kernel)
        self.kernel.records.append(record)
        for name, column in [('variances', 'variance'), ('whites', 'white_variance'), ('noises', 'likelihood_variance')]:
            setattr(self.kernel, name, torch.cat((getattr(self.kernel, name), torch.tensor([record[column]], dtype=DTYPE))))
        return self.task_ids[key]

    def conditioning(self, mode):
        if mode not in self.cache:
            mask = np.ones(len(self.frame), dtype=bool) if mode == 'full' else self.frame.data_role.eq('virtual_pure_endpoint').to_numpy()
            x, y = self.x[mask], self.y[mask]
            factor, scale, jitter = self.factor(x)
            weights = torch.cholesky_solve((y/scale)[:, None], factor).squeeze(-1)/scale
            self.cache[mode] = x, factor, scale, weights, jitter
        return self.cache[mode]

    def predict_ln(self, values, partner_key, descriptor, variance=True, mode='full'):
        task = self.add_unseen_task(partner_key, descriptor)
        query = torch.tensor(np.column_stack((np.asarray(values, dtype=float),
             np.full(len(values), task), np.full(len(values), self.scale_descriptor(descriptor)))), dtype=DTYPE)
        means, deviations = [], []
        with torch.no_grad():
            if mode == 'prior':
                return np.zeros(len(query)), np.full(len(query), np.sqrt(self.records[task]['variance']+self.records[task]['white_variance'])) if variance else None
            x, factor, scale, weights, jitter = self.conditioning(mode)
            for chunk in query.split(1024 if variance else 4096):
                covariance = self.kernel(chunk, x).to_dense()
                means.append((covariance@weights).numpy())
                if variance:
                    solved = torch.linalg.solve_triangular(factor, (covariance/scale[None, :]).T, upper=False)
                    prior = self.kernel.variances[task]+self.kernel.whites[task]
                    posterior = prior-solved.square().sum(dim=0)
                    deviations.append(torch.sqrt(posterior.clamp_min(0.)).numpy())
        return np.concatenate(means), np.concatenate(deviations) if variance else None

    def record(self):
        return {'model': 'GPyTorch shared plus private 2D RQ covariance; exact Gaussian conditioning in float64',
            'kernel': '(1-rho) delta(j,k) K_private_j(xT,xTprime) + rho sqrt(v_j v_k) K_shared_xT K_partner',
            'partner_covariance': 'RBF of normalized calculated molar refractivity' if self.descriptor_mode else 'one common latent function, rank-one task sharing plus private tasks',
            'private_kernels': 'Frozen independently fitted benchmark parameters, not benchmark posterior predictions',
            'rho_bounds': [0., .5], 'rho_prior': 'Half-normal scale 0.15, truncated to bounds',
            'descriptor_scale_bounds': [.1, 4.], 'descriptor_scale_prior': 'log(lengthscale) Normal(0,1)',
            'common_min': self.common_min.tolist(), 'common_span': self.common_span.tolist(),
            'shared_scales': self.shared_scales.tolist(), 'shared_alpha': self.shared_alpha,
            'shared_geometry': 'Geometric median of usable independent training-kernel scales, converted to common training-only coordinates',
            'descriptor_min': self.descriptor_min, 'descriptor_span': self.descriptor_span,
            'training_tasks': self.tasks, 'fit': self.fit_record,
            'conditioning_jitter': {mode: value[-1] for mode, value in self.cache.items()},
            'training_records': {key: value for key, value in zip(self.tasks, self.records)},
            'unseen_task': 'No experimental or virtual training rows from the designated holdout; private mean is zero and private prior uses training medians'}
