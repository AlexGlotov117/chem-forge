"""Stage contours for the descriptor-free path GP: prior, anchors, full fit."""
import argparse
import json
import sys
import warnings
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import gpytorch
from sklearn.preprocessing import FunctionTransformer
from encoders.sle_path_coordinates import SLEPathCoordinates
from data_processing.sle_boundary_anchors import temperature_spanning_anchors
from models.abranches_sle_torch import AbranchesSLETorch, ExactSLEGP


def run(source, split, systems, grid_size, anchor_policy, points_per_branch=None):
    torch.set_num_threads(1)
    training = pd.read_csv(source / f'{split}_model_training_data.csv')
    observations = pd.read_csv(source / 'inferred_activity_coefficients.csv')
    selection_record = {'policy': 'source training rows unchanged'}
    if points_per_branch is not None:
        selections = pd.read_csv(source / 'representative_point_selections.csv')
        ranked = selections[selections['mode'].eq(split)].copy()
        ranked = ranked.sort_values(['system', 'component_index', 'representative_rank'])
        chosen = ranked.groupby(['system', 'component_index'], sort=False).head(points_per_branch)
        keys = set(zip(chosen.system, chosen.component_index.astype(int), chosen['Source Row'].astype(int)))
        experimental = training[training.component_index.isin((0, 1))]
        mask = [(s, int(c), int(r)) in keys for s, c, r in
                zip(experimental.system, experimental.component_index, experimental['Source Row'])]
        experimental = experimental.loc[mask]
        counts = experimental.groupby(['system', 'component_index']).size()
        if len(experimental) != len(chosen) or not counts.eq(points_per_branch).all():
            raise ValueError('Source does not contain the requested representative points per branch.')
        training = pd.concat([experimental, training[training.data_role.eq('virtual_pure_endpoint')]], ignore_index=True)
        selection_record = {'points_per_branch': points_per_branch,
            'policy': 'First N original representative ranks within the original split; no new point selection or holdout use.'}
    anchor_record = {'policy': 'source'} 
    if anchor_policy == 'reference-span':
        training, anchor_record = temperature_spanning_anchors(training, pd.read_csv(source / 'selected_pure_properties.csv'))
    selected = training[training.component_index.isin((0, 1))]
    anchors = training[training.data_role.eq('virtual_pure_endpoint')]
    if anchors.empty or not np.allclose(anchors.gamma, 1):
        raise ValueError('Expected recorded virtual gamma=1 anchors.')
    if split == 'heldout_evaluation':
        heldout = json.loads((source / 'run_manifest.json').read_text())['heldout_system']
        if training.system.eq(heldout).any():
            raise ValueError('Held-out system occurs in training.')
        systems = systems or [heldout]
    else:
        systems = systems or sorted(selected.system.unique())
    coords = SLEPathCoordinates().fit(training)
    # Same initial hyperparameters as the existing fit; no target conditioning.
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(1e-6)).double()
    likelihood.noise = 1e-5
    prior = ExactSLEGP(torch.empty((0, 2), dtype=torch.float64),
        torch.empty(0, dtype=torch.float64), likelihood,
        anisotropic_xt=True, cross_path_prior=True).double()
    prior.rq.outputscale = 1.0
    prior.rq.base_kernel.lengthscale = 1.0
    prior.rq.base_kernel.alpha = 1.0
    prior.white.initialize(raw_variance=prior.white.raw_variance_constraint.inverse_transform(
        torch.tensor(1.0, dtype=torch.float64)))
    stages = [('prior', 'Prior: no targets', prior)]
    records = {'prior': {'s_n_lengthscales': prior.rq.base_kernel.xt_scales.detach().tolist(),
        'rq_variance': 1.0, 'rq_alpha': 1.0, 'white_variance': 1.0,
        'likelihood_variance': 1e-5, 'optimization': 'none'}}
    for name, title, frame in [('anchors', 'Fit: gamma=1 anchors', anchors),
                                ('full', 'Fit: anchors + experimental training', training)]:
        print(f'Fitting {split}: {name}', flush=True)
        fitted = AbranchesSLETorch().fit(coords.encode_training(frame),
            frame.gamma.to_numpy(float), FunctionTransformer(),
            anisotropic_xt=True, cross_path_prior=True)
        stages.append((name, title, fitted.model))
        records[name] = fitted.parameters_record()
    output = ROOT / 'data/output' / datetime.now(ZoneInfo('America/New_York')).strftime(
        '%Y%m%d/sle_gp_stages_%H%M%S_%f')
    output.mkdir(parents=True)
    (output / 'coordinates.json').write_text(json.dumps(coords.record, indent=2))
    training.to_csv(output / 'training_data.csv', index=False)
    (output / 'model_parameters.json').write_text(json.dumps(records, indent=2))
    for system in systems:
        observed = observations[observations.system.eq(system)]
        if observed.empty:
            raise ValueError(f'Unknown observation system: {system}')
        xx, tt = np.meshgrid(np.linspace(0.01, 1, grid_size),
            np.linspace(observed.T_K.min()-5, observed.T_K.max()+5, grid_size))
        for component in (0, 1):
            query = torch.as_tensor(coords.transform(np.column_stack((xx.ravel(), tt.ravel())),
                system, component), dtype=torch.float64)
            surfaces = []
            stem = system.replace(' ', '_') + f'_component{component}'
            for name, title, model in stages:
                with torch.no_grad():
                    if name == 'prior':
                        mean = model.mean_module(query).numpy()
                        variance = (model.rq(query, diag=True) + model.white.variance).numpy()
                    else:
                        chunks = [model(chunk) for chunk in query.split(128)]
                        mean = torch.cat([p.mean for p in chunks]).numpy()
                        variance = torch.cat([p.variance for p in chunks]).numpy()
                sd = np.sqrt(np.maximum(variance, 0))
                surfaces.append((mean.reshape(xx.shape), sd.reshape(xx.shape)))
                pd.DataFrame({'x_i': xx.ravel(), 'T_K': tt.ravel(), 'ln_gamma_mean': mean,
                    'ln_gamma_latent_sd': sd}).to_csv(output / f'{stem}_{name}.csv', index=False)
            limit = max(0.1, max(np.max(np.abs(m)) for m, sd in surfaces))
            sdmax = max(0.1, max(np.max(sd) for m, sd in surfaces))
            fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True,
                constrained_layout=True)
            branch_train = selected[selected.system.eq(system) & selected.component_index.eq(component)]
            branch_obs = observed[observed.component_index.eq(component)]
            for col, ((name, title, model), (mean, sd)) in enumerate(zip(stages, surfaces)):
                for row, surface, levels, cmap in [
                    (0, mean, np.linspace(-limit, limit, 31), 'coolwarm'),
                    (1, sd, np.linspace(0, sdmax, 31), 'viridis')]:
                    ax = axes[row, col]
                    contour = ax.contourf(xx, tt, surface, levels=levels, cmap=cmap)
                    fig.colorbar(contour, ax=ax, label='Mean ln(gamma)' if row == 0 else 'Latent SD ln(gamma)')
                    if col >= 1:
                        visible = anchors[anchors.T_K.between(tt.min(), tt.max())]
                        ax.scatter(visible.x_i, visible.T_K, marker='s', s=10, clip_on=False,
                            facecolors='none', edgecolors='black', label='Virtual anchors')
                    if col == 2 and len(branch_train):
                        ax.scatter(branch_train.x_i, branch_train.T_K, marker='o', s=40,
                            c='lime', edgecolors='black', label='Conditioned training points')
                    ax.set(xlim=(0.01, 1), ylim=(tt.min(), tt.max()))
                    if row == 1:
                        ax.set_xlabel('Component mole fraction x_i')
                    if col == 0:
                        ax.set_ylabel('Temperature / K')
                axes[0, col].set_title(title)
            solid = branch_obs.solid_name.iloc[0] if len(branch_obs) else str(component)
            axes[0, 2].legend(fontsize=8, loc='best')
            fig.suptitle(f'{system}: solid {solid}\n{split}; common training-derived coordinate map and color scales')
            fig.savefig(output / f'{stem}_stages.png', dpi=170)
            plt.close(fig)
    (output / 'run_manifest.json').write_text(json.dumps({
        'source_run': str(source), 'split': split, 'systems': systems, 'grid_size': grid_size,
        'model': 'Descriptor-free path GP(s,n), RQ+White, zero ln(gamma) mean',
        'stages': 'Prior at default hyperparameters; separately optimized anchor-only and full fits.',
        'coordinates': 'Map estimated from experimental training inputs, plus anchors for scaling; reused at all stages. Prior precedes target conditioning, not coordinate estimation. Unseen branches use pooled training direction.',
        'prior': 'Conditional on default hyperparameters, not integrated over hyperpriors. Soft log(l_n/l_s) Normal(log(3),1); initial scales both 1 as in existing fits.',
        'uncertainty': 'Latent ln(gamma) SD includes White kernel, excludes likelihood noise. No measurement or property uncertainty propagated.',
        'interpretation': 'Zero mean and zero anchor targets imply flat ln(gamma)=0 mean before experimental conditioning. Anchor-only optimization can collapse variance; consult saved parameters. Plot stages include hyperparameter refitting as well as conditioning.',
        'evaluation': 'No held-out targets used in fitting. Observed temperatures set display bounds only. No evaluation design or liquidus metrics changed.',
        'constraints': anchor_record,
        'experimental_selection': selection_record,
    }, indent=2))
    print(output, flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--split', choices=['heldout_evaluation', 'all_systems_sparse_fit'], default='heldout_evaluation')
    parser.add_argument('--system', action='append', dest='systems')
    parser.add_argument('--anchor-policy', choices=['source', 'reference-span'], default='reference-span')
    parser.add_argument('--points-per-branch', type=int, choices=[1, 2])
    parser.add_argument('--grid-size', type=int, default=61)
    args = parser.parse_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        output = run(args.source_run, args.split, args.systems, args.grid_size, args.anchor_policy, args.points_per_branch)
    (output / 'numerical_warnings.json').write_text(json.dumps([
        {'category': w.category.__name__, 'message': str(w.message)} for w in caught], indent=2))
    for message in sorted({str(w.message) for w in caught}):
        print(message, file=sys.stderr)




