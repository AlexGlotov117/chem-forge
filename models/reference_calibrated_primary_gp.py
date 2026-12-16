"""Bounded reference-contour hyperparameter calibration for a fixed sparse GP dataset."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch
import gpytorch
from scipy.optimize import minimize
from sklearn.preprocessing import MinMaxScaler
from models.abranches_sle_torch import ExactSLEGP
from models.primary_compound_sle_gp import PrimaryCompoundGP


def attach(model, scaler, config, parameters, use_descriptor):
    wrapper = PrimaryCompoundGP(use_descriptor)
    wrapper.config = config
    model.eval()
    wrapper.gp = SimpleNamespace(model=model, scaler=scaler,
                                parameters_record=lambda: deepcopy(parameters))
    return wrapper


def restore_primary(directory, record):
    saved = torch.load(directory / f'{record["config"]["name"]}.pt', weights_only=True)
    x, y = saved['train_x'], saved['train_y']
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(1e-6)).double()
    model = ExactSLEGP(x, y, likelihood,
                      anisotropic_xt=record['config']['anisotropic_xt']).double()
    model.load_state_dict(saved['state_dict'])
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(np.array([record['scaler_min'], record['scaler_max']]))
    return attach(model, scaler, record['config'], record['parameters'], x.shape[1] == 3)


def calibrate(original, query_opt, target_opt, query_select, target_select, maxiter=100):
    """Tune parameters to reference means; keep the original unless selection RMSE improves.

    GP conditioning targets never change. Kernel optimization is surrogate
    calibration, not marginal-likelihood fitting or independent validation.
    """
    baseline = original.predict_ln_mean(query_select)
    before = float(np.sqrt(np.mean((baseline-target_select)**2)))
    x = original.gp.model.train_inputs[0].detach()
    y = original.gp.model.train_targets.detach()
    query = torch.as_tensor(original.gp.scaler.transform(query_opt), dtype=torch.float64)
    target = torch.as_tensor(target_opt, dtype=torch.float64)
    dimension = x.shape[1]
    p = original.gp.parameters_record()
    if p['xt_lengthscales'] is None:
        lengths = [p['lengthscale']]*dimension
    else:
        lengths = p['xt_lengthscales'] + ([p['lengthscale']] if dimension == 3 else [])
    total_noise = p['white_variance'] + p['likelihood_variance']
    initial = np.log(np.r_[lengths, p['rq_variance'], p['rq_alpha'], total_noise])
    bounds = [(-7., 7.)]*dimension + [(-14., 9.), (-7., 9.), (np.log(1e-7), np.log(10.))]
    initial = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(initial, bounds)])
    # Fixed coordinate differences. Reuse the exact positive RQ covariance, not a new model family.
    train_distance = (x[:, None, :] - x[None, :, :]).square()
    cross_distance = (query[:, None, :] - x[None, :, :]).square()
    identity = torch.eye(len(x), dtype=torch.float64)
    rejected = 0
    trace = []

    def covariance(theta):
        values = theta.exp()
        scale = values[:dimension].square()
        amplitude, alpha, nugget = values[dimension:]
        train_kernel = amplitude * torch.exp(-alpha * torch.log1p((train_distance/scale).sum(-1)/(2*alpha)))
        cross_kernel = amplitude * torch.exp(-alpha * torch.log1p((cross_distance/scale).sum(-1)/(2*alpha)))
        return train_kernel + nugget*identity, cross_kernel

    def objective(values):
        nonlocal rejected
        theta = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        try:
            train_kernel, cross_kernel = covariance(theta)
            factor = torch.linalg.cholesky(train_kernel)
            weights = torch.cholesky_solve(y[:, None], factor).squeeze(-1)
            mean = cross_kernel @ weights
            loss = (mean-target).square().mean()
            loss.backward()
            gradient = theta.grad.numpy()
            if not np.isfinite(float(loss.detach())) or not np.isfinite(gradient).all():
                raise ValueError('Nonfinite calibration proposal')
            trace.append(float(loss.detach()))
            return float(loss.detach()), gradient
        except (RuntimeError, ValueError):
            rejected += 1
            return np.inf, np.zeros_like(values)

    def build(values, result):
        lengths, amplitude, alpha, nugget = np.exp(values[:dimension]), *np.exp(values[dimension:])
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(1e-8)).double()
        likelihood.noise = float(nugget-1e-10)
        model = ExactSLEGP(x, y, likelihood, anisotropic_xt=True).double()
        model.rq.outputscale = float(amplitude)
        kernel = model.rq.base_kernel
        kernel.alpha = float(alpha)
        kernel.lengthscale = float(lengths[2]) if dimension == 3 else 1.0
        kernel.initialize(raw_xt_scales=kernel.raw_xt_scales_constraint.inverse_transform(
            torch.tensor(lengths[:2], dtype=torch.float64)))
        model.white.initialize(raw_variance=model.white.raw_variance_constraint.inverse_transform(
            torch.tensor(1e-10, dtype=torch.float64)))
        with torch.no_grad():
            kt, _ = covariance(torch.tensor(values, dtype=torch.float64))
            factor = torch.linalg.cholesky(kt)
            weights = torch.cholesky_solve(y[:, None], factor).squeeze(-1)
            nll = float(0.5*(y@weights) + factor.diag().log().sum() + 0.5*len(y)*np.log(2*np.pi))
        parameters = {'xt_lengthscales': lengths[:2].tolist(), 'lengthscale': float(lengths[2]) if dimension == 3 else 1.0,
            'rq_variance': float(amplitude), 'rq_alpha': float(alpha), 'white_variance': 1e-10,
            'likelihood_variance': float(nugget-1e-10), 'white_variance_fixed': True,
            'optimizer_success': bool(result.success), 'optimizer_message': str(result.message),
            'negative_log_marginal_likelihood': nll, 'optimization_objective': 'Training-reference contour mean squared error',
            'n_iterations': int(result.nit), 'soft_cross_path_prior': False,
            'perpendicular_long_axis_constraint': False, 'prior_mean': {'kind': 'zero'}}
        config = {'name': 'reference_rmse_calibrated', 'anisotropic_xt': True, 'fixed_white_variance': 1e-10}
        return attach(model, original.gp.scaler, config, parameters, original.use_partner_descriptor)

    starts = [initial]
    alternative = np.log(np.r_[[1.0, 20.0] + ([0.15] if dimension == 3 else []), 1.0, 1.0, 1e-5])
    starts.append(alternative)
    attempts, candidates = [], []
    for start in starts:
        result = minimize(objective, start, jac=True, method='L-BFGS-B', bounds=bounds,
                          options={'maxiter': maxiter, 'ftol': 1e-8, 'gtol': 1e-5, 'maxls': 20})
        attempt = {'optimizer_success': bool(result.success), 'message': str(result.message),
                   'n_iterations': int(result.nit), 'optimization_RMSE': float(np.sqrt(result.fun)) if np.isfinite(result.fun) else None}
        if result.success and np.isfinite(result.fun):
            try:
                calibrated = build(result.x, result)
                mean = calibrated.predict_ln_mean(query_select)
                score = float(np.sqrt(np.mean((mean-target_select)**2)))
                attempt['selection_RMSE'] = score
                if np.isfinite(score):
                    candidates.append((score, calibrated))
            except Exception as error:
                attempt['posterior_rejected'] = f'{type(error).__name__}: {error}'
        attempts.append(attempt)
    candidates.sort(key=lambda item: item[0])
    accepted = bool(candidates and candidates[0][0] < before)
    winner = candidates[0][1] if accepted else original
    after = candidates[0][0] if accepted else before
    return winner, {'accepted': accepted, 'initial_selection_RMSE': before, 'final_selection_RMSE': after,
                    'attempts': attempts, 'n_rejected_proposals': rejected, 'objective_trace_MSE': trace,
                    'noise_note': 'For accepted calibration, original White+likelihood total nugget is optimized as likelihood noise with White fixed to 1e-10. Mean matching does not identify noise decomposition.'}


