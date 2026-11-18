"""Compare GP backends at shared parameters, without refitting observations.

This isolates posterior arithmetic from differences in optimizer outcomes.
Uses the saved GPyTorch parameters for both backends; displayed independent-fit
phase diagrams remain untouched. Zero White variances are floored at 1e-30 in
both backends solely to represent them through GPflow's positive transform.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gpytorch
import gpflow
from sklearn.preprocessing import MinMaxScaler
from models.abranches_sle_torch import ExactSLEGP


def compare(run_dir):
    torch.set_num_threads(1)
    run_dir = Path(run_dir)
    rows = []
    manifest = json.loads((run_dir / 'run_manifest.json').read_text())
    for system in manifest['systems']:
        folder = run_dir / '_'.join(system['components'])
        scaler = MinMaxScaler((-1, 1)).fit(np.array([system['scaler_min'], system['scaler_max']]))
        curves = pd.read_csv(folder / 'phase_diagram.csv')
        query = scaler.transform(curves[['x1', 'Our_GPyTorch_T_K']].to_numpy())
        parameters = json.loads((folder / 'gpytorch_parameters.json').read_text())
        for component, p in enumerate(parameters, 1):
            training = pd.read_csv(sorted(folder.glob(f'training_iteration_*_component_{component}.csv'))[-1])
            x = scaler.transform(training[['x1', 'T_K']].to_numpy())
            y = np.log(training.gamma.to_numpy())
            variance = max(p['white_variance'], 1e-30)
            likelihood = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=gpytorch.constraints.Positive()).double()
            likelihood.noise = torch.tensor(p['likelihood_variance'], dtype=torch.float64)
            model = ExactSLEGP(torch.from_numpy(x), torch.from_numpy(y), likelihood).double()
            model.rq.outputscale = torch.tensor(p['rq_variance'], dtype=torch.float64)
            model.rq.base_kernel.lengthscale = torch.tensor(p['lengthscale'], dtype=torch.float64)
            model.rq.base_kernel.alpha = torch.tensor(p['rq_alpha'], dtype=torch.float64)
            model.white.initialize(raw_variance=model.white.raw_variance_constraint.inverse_transform(torch.tensor(variance, dtype=torch.float64)))
            model.eval()
            kernel = gpflow.kernels.RationalQuadratic(variance=p['rq_variance'], lengthscales=p['lengthscale'], alpha=p['rq_alpha']) + gpflow.kernels.White(variance=variance)
            # Override the constructor floor only through the supplied valid
            # variance above its default minimum; match the value in Torch.
            noise = max(p['likelihood_variance'], 1.000001e-6)
            likelihood.noise = torch.tensor(noise, dtype=torch.float64)
            reference = gpflow.models.GPR((x, y[:, None]), kernel, noise_variance=noise)
            mean, var = reference.predict_f(query)
            with torch.no_grad():
                prediction = model(torch.from_numpy(query))
                torch_cov = (model.rq(torch.from_numpy(x)) + model.white(torch.from_numpy(x))).to_dense().numpy()
            rows.append({'system': '/'.join(system['components']), 'component': component,
                         'max_abs_training_kernel_difference': float(np.max(np.abs(torch_cov - kernel(x).numpy()))),
                         'max_abs_ln_gamma_mean_difference': float(np.max(np.abs(prediction.mean.numpy() - mean.numpy()[:, 0]))),
                         'max_abs_ln_gamma_variance_difference': float(np.max(np.abs(prediction.variance.numpy() - var.numpy()[:, 0]))),
                         'shared_parameters_from': 'saved independent GPyTorch fit; no refitting',
                         'shared_white_variance': variance, 'shared_likelihood_variance': noise})
    result = pd.DataFrame(rows)
    result.to_csv(run_dir / 'shared_parameter_backend_diagnostics.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    compare(parser.parse_args().run_dir)
