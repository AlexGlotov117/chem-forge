"""Add corresponding SLE diagrams to a saved three-stage contour run."""
import argparse
import json
import sys
import warnings
from pathlib import Path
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
from models.abranches_sle_torch import AbranchesSLETorch, ExactSLEGP
from data_processing.compare_sle_path_gp import PathAdapter
from data_processing.run_expanded_shared_identity_sle import _plot_phase_diagram, _slug


def restore(frame, coordinates, record):
    """Rebuild the saved exact posterior; no optimization or target changes."""
    inputs = torch.as_tensor(coordinates.encode_training(frame), dtype=torch.float64)
    targets = torch.as_tensor(np.log(frame.gamma.to_numpy(float)), dtype=torch.float64)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(1e-6)).double()
    likelihood.noise = record['likelihood_variance']
    model = ExactSLEGP(inputs, targets, likelihood, anisotropic_xt=True,
                       cross_path_prior=True).double()
    kernel = model.rq.base_kernel
    model.rq.outputscale = record['rq_variance']
    kernel.lengthscale = record['lengthscale']
    kernel.alpha = record['rq_alpha']
    kernel.initialize(raw_xt_scales=kernel.raw_xt_scales_constraint.inverse_transform(
        torch.tensor(record['xt_lengthscales'], dtype=torch.float64)))
    model.white.initialize(raw_variance=model.white.raw_variance_constraint.inverse_transform(
        torch.tensor(record['white_variance'], dtype=torch.float64)))
    model.eval()
    wrapper = AbranchesSLETorch()
    wrapper.model = model
    wrapper.scaler = FunctionTransformer()
    wrapper.input_width = 2
    return wrapper


class PriorAdapter:
    def predict(self, inputs):
        # Zero ln(gamma) mean implies gamma=1 with the established exp(mean) convention.
        return np.ones(len(inputs)), None


def run(folder):
    torch.set_num_threads(1)
    manifest = json.loads((folder / 'run_manifest.json').read_text())
    source = Path(manifest['source_run'])
    training = pd.read_csv(folder / 'training_data.csv')
    coordinates = SLEPathCoordinates().fit(training)
    saved_coordinates = json.loads((folder / 'coordinates.json').read_text())
    if coordinates.record != saved_coordinates:
        raise ValueError('Reconstructed coordinate map differs from saved contour map.')
    records = json.loads((folder / 'model_parameters.json').read_text())
    observations = pd.read_csv(source / 'inferred_activity_coefficients.csv')
    props = pd.read_csv(source / 'selected_pure_properties.csv')
    properties = {s: {int(r.component_index): r._asdict() for r in g.itertuples(index=False)}
                  for s, g in props.groupby('system')}
    assignments = pd.read_csv(source / 'liquidus_branch_assignments.csv')
    points = {s: g[['x1', 'T_K', 'Source Row']].to_dict('records')
              for s, g in assignments.groupby('mixture')}
    anchors = training[training.data_role.eq('virtual_pure_endpoint')]
    models = {'anchors': restore(anchors, coordinates, records['anchors']),
              'full': restore(training, coordinates, records['full'])}
    titles = {'prior': 'Prior: no target conditioning', 'anchors': 'Anchor-only fit',
              'full': 'Anchors + experimental training'}
    coverage = []
    files = []
    for system in manifest['systems']:
        observed = observations[observations.system.eq(system)]
        selected = training[training.system.eq(system) & training.component_index.isin((0, 1))]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharex=True, sharey=True,
                                 constrained_layout=True)
        for stage, ax in zip(('prior', 'anchors', 'full'), axes):
            print(f'Solving {system}: {stage}', flush=True)
            label = f'stages_{stage}'
            if stage == 'prior':
                adapters = {c: PriorAdapter() for c in (0, 1)}
            else:
                adapters = {c: PathAdapter(models[stage], coordinates, system, c, True)
                            for c in (0, 1)}
            curve_path = folder / f'{_slug(system)}_{label}_phase_curve.csv'
            diagram_path = folder / f'{_slug(system)}_{label}_phase_diagram.png'
            if curve_path.exists() or diagram_path.exists():
                raise FileExistsError(f'Existing phase output: {curve_path}; use a fresh run folder.')
            _plot_phase_diagram(system, label, observed, points, properties, adapters, {},
                selected if stage == 'full' else selected.iloc[:0], folder, folder,
                model_label=titles[stage])
            files.extend([curve_path.name, diagram_path.name])
            curve = pd.read_csv(curve_path)
            branch_columns = [c for c in curve if c.endswith('_solid_branch_SLE_K')]
            for component, column in enumerate(branch_columns):
                ax.plot(curve.x1, curve[column], '--', color=('tab:blue', 'tab:orange')[component],
                        linewidth=1, label=f'Solid branch {component+1}')
            stable = curve.smiles_GP_stable_liquidus_K
            ax.plot(curve.x1, stable, 'k-', linewidth=2, label='Stable liquidus')
            raw = pd.DataFrame(points[system])
            ax.scatter(raw.x1, raw.T_K, c='gray', s=22, label='Experimental SLE', zorder=4)
            if stage == 'full':
                ax.scatter(selected.x1, selected.T_K, marker='*', s=100, c='lime',
                           edgecolors='black', label='Selected training points', zorder=5)
            ax.set(title=titles[stage], xlabel='Component 1 mole fraction x1', xlim=(0, 1))
            ax.grid(alpha=0.2)
            coverage.append({'system': system, 'stage': stage, 'n_compositions': len(curve),
                             'n_finite_stable_liquidus': int(np.isfinite(stable).sum())})
        axes[0].set_ylabel('SLE temperature / K')
        axes[2].legend(fontsize=8, loc='best')
        fig.suptitle(f'{system}\nSame fitted stages as the contour plots; mean-derived SLE curves')
        filename = f'{_slug(system)}_sle_stages.png'
        fig.savefig(folder / filename, dpi=180)
        files.append(filename)
        plt.close(fig)
    pd.DataFrame(coverage).to_csv(folder / 'sle_stages_coverage.csv', index=False)
    (folder / 'sle_stages_manifest.json').write_text(json.dumps({
        'contour_run': str(folder), 'source_run': str(source), 'files': files,
        'reconstruction': 'Saved stage parameters and training rows; no retraining. Coordinate map matches saved contour run.',
        'solver': 'Existing _plot_phase_diagram implicit SLE solver: 101 x1 points, 501 temperatures, continuation from pure melting point; stable curve is higher finite branch.',
        'thermodynamics': 'Source selected Tm/Hfus; pure-component solid equilibrium, constant Hfus, no Cp correction. Exp of latent ln(gamma) mean, no lognormal correction.',
        'uncertainty': 'Mean-derived curves only, no SLE uncertainty bands or property uncertainty propagation.',
        'limitations': 'Inherits contour run pooled-anchor/local-branch coordinate mismatch. Prior and anchor-only mean curves coincide with ideal-mixture SLE. Pure endpoints use selected Tm analytically.',
    }, indent=2))
    print(folder, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-run', type=Path, required=True)
    args = parser.parse_args()
    warning_path = args.stage_run / 'sle_stages_warnings.json'
    if warning_path.exists():
        raise FileExistsError(warning_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        run(args.stage_run)
    warning_path.write_text(json.dumps([{'category': w.category.__name__,
        'message': str(w.message)} for w in caught], indent=2))
