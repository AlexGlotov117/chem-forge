"""Compare original Code 11 component GPs with saved shared path-GP stage fits."""
import argparse
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
import json
import sys
import warnings
import html
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'reference/ACAL/cbb5a5f/Code'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import gpflow
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from lib import mlAux as ml
from data_processing.run_expanded_shared_identity_sle import (
    ABRANCHES_GP_CONFIG, AbranchesGPflowAdapter, _sle_temperature_from_gamma,
    _plot_phase_diagram, _slug)


def fit_code11(system, selected, properties):
    x1 = np.linspace(0, 1, 101)
    ideal = []
    for c in (0, 1):
        p = properties[system][c]
        ideal.append(_sle_temperature_from_gamma(x1 if c == 0 else 1-x1,
            np.ones(101), float(p['Tm_K']), float(p['Hfus_J_per_mol'])))
    stable = np.fmax(*ideal)
    finite = np.isfinite(stable)
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(np.column_stack((x1[finite], stable[finite])))
    lo, hi = float(stable[finite].min()), float(stable[finite].max())
    models, adapters, parameters, training_rows = {}, {}, {}, []
    for c in (0, 1):
        observed = selected[selected.component_index.eq(c)]
        anchors = np.column_stack((np.full(100, 1.0 if c == 0 else 0.0), np.linspace(lo, hi, 100)))
        inputs = np.vstack((anchors, observed[['x1', 'T_K']].to_numpy(float)))
        targets = np.r_[np.ones(100), observed.gamma.to_numpy(float)][:, None]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = ml.buildGP(inputs, targets, X_Scaler=scaler, gpConfig=ABRANCHES_GP_CONFIG)
        posterior = model.posterior()
        posterior.predict_f = tf.function(posterior.predict_f,
            input_signature=[tf.TensorSpec([None, 2], tf.float64)])
        models[c] = posterior
        adapters[c] = AbranchesGPflowAdapter(posterior, scaler, ml, ABRANCHES_GP_CONFIG, True)
        parameters[str(c)] = {
            'kernel': {str(k): np.asarray(v).tolist() for k, v in gpflow.utilities.parameter_dict(model.kernel).items()},
            'likelihood_variance': float(model.likelihood.variance.numpy()),
            'n_selected_experimental': len(observed), 'n_virtual_anchors': 100,
            'ideal_T_range_K': [lo, hi], 'input_min': scaler.data_min_.tolist(),
            'input_max': scaler.data_max_.tolist(),
            'optimizer_warnings': [str(w.message) for w in caught],
            'optimizer_status': 'buildGP warns on unsuccessful optimization; exact OptimizeResult is not returned by upstream.'}
        frame = pd.DataFrame({'system': system, 'component_index': c,
            'x1': inputs[:, 0], 'T_K': inputs[:, 1], 'gamma': targets[:, 0],
            'data_role': ['virtual_pure_endpoint']*100 + ['selected_experimental']*len(observed),
            'Source Row': [np.nan]*100 + observed['Source Row'].tolist()})
        training_rows.append(frame)
    return models, adapters, scaler, parameters, pd.concat(training_rows, ignore_index=True)


def run(stage_folder):
    torch.set_num_threads(1)
    manifest = json.loads((stage_folder / 'run_manifest.json').read_text())
    source = Path(manifest['source_run'])
    training = pd.read_csv(stage_folder / 'training_data.csv')
    selected = training[training.component_index.isin((0, 1))]
    props = pd.read_csv(source / 'selected_pure_properties.csv')
    properties = {s: {int(r.component_index): r._asdict() for r in g.itertuples(index=False)}
                  for s, g in props.groupby('system')}
    observations = pd.read_csv(source / 'inferred_activity_coefficients.csv')
    assignments = pd.read_csv(source / 'liquidus_branch_assignments.csv')
    points = {s: g[['x1', 'T_K', 'Source Row']].to_dict('records') for s, g in assignments.groupby('mixture')}
    output = stage_folder / 'code11_vs_gpytorch'
    output.mkdir(exist_ok=False)
    records, fit_rows, prediction_rows, links, coverage = {}, [], [], [], []
    for system in manifest['systems']:
        print(f'Code 11 fitting: {system}', flush=True)
        chosen = selected[selected.system.eq(system)]
        observed = observations[observations.system.eq(system)]
        models, adapters, scaler, parameters, fitted_rows = fit_code11(system, chosen, properties)
        records[system] = parameters
        fit_rows.append(fitted_rows)
        slug = _slug(system)
        paths = []
        for c in (0, 1):
            saved = pd.read_csv(stage_folder / f'{system.replace(" ", "_")}_component{c}_full.csv')
            xi, temp = saved.x_i.to_numpy(), saved.T_K.to_numpy()
            query = np.column_stack((xi if c == 0 else 1-xi, temp))
            scaled = scaler.transform(query)
            mean, sd = [], []
            for offset in range(0, len(scaled), 2048):
                m, v = models[c].predict_f(scaled[offset:offset+2048])
                mean.extend(m.numpy().ravel())
                sd.extend(np.sqrt(np.maximum(v.numpy().ravel(), 0)))
            mean, sd = np.asarray(mean), np.asarray(sd)
            result = pd.DataFrame({'x_i': xi, 'T_K': temp, 'code11_ln_gamma_mean': mean,
                'code11_ln_gamma_sd': sd, 'gpytorch_ln_gamma_mean': saved.ln_gamma_mean,
                'gpytorch_ln_gamma_sd': saved.ln_gamma_latent_sd})
            result.to_csv(output / f'{slug}_component{c}_contours.csv', index=False)
            nx, nt = len(np.unique(xi)), len(np.unique(temp))
            xx, tt = xi.reshape(nt, nx), temp.reshape(nt, nx)
            surfaces = [(mean, sd), (saved.ln_gamma_mean.to_numpy(), saved.ln_gamma_latent_sd.to_numpy())]
            limit = max(0.1, max(np.max(np.abs(m)) for m, s in surfaces))
            sdmax = max(0.1, max(np.max(s) for m, s in surfaces))
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True, constrained_layout=True)
            branch = observed[observed.component_index.eq(c)]
            branch_selected = chosen[chosen.component_index.eq(c)]
            for col, (m, s) in enumerate(surfaces):
                for row, values, levels, cmap in [(0, m, np.linspace(-limit, limit, 31), 'coolwarm'),
                                                (1, s, np.linspace(0, sdmax, 31), 'viridis')]:
                    ax = axes[row, col]
                    contour = ax.contourf(xx, tt, values.reshape(nt, nx), levels=levels, cmap=cmap)
                    fig.colorbar(contour, ax=ax, label='Mean ln(gamma)' if row == 0 else 'Latent SD ln(gamma)')
                    if row == 0:
                        ax.scatter(branch.x_i, branch.T_K, c=branch.ln_gamma, cmap=cmap,
                                   norm=contour.norm, edgecolors='black', s=22, label='Inferred experimental ln(gamma)')
                    ax.scatter(branch_selected.x_i, branch_selected.T_K, marker='*', s=130,
                               facecolors='none', edgecolors='lime', linewidths=1.7, label='Selected training points')
                    ax.set(xlim=(0.01, 1), ylim=(temp.min(), temp.max()))
                    if row == 1:
                        ax.set_xlabel('Component mole fraction x_i')
                    if col == 0:
                        ax.set_ylabel('Temperature / K')
                axes[0, col].set_title(('Code 11: independent component GP', 'GPyTorch: shared path GP')[col])
            axes[0, 1].legend(fontsize=7)
            fig.suptitle(f'{system}: solid {properties[system][c]["component_name"]}\nSame selected experimental rows and pure properties; different model structures')
            filename = f'{slug}_component{c}_code11_vs_gpytorch.png'
            fig.savefig(output / filename, dpi=170)
            plt.close(fig)
            paths.append(filename)
            predicted = adapters[c].predict(branch_selected[['x1', 'T_K']].to_numpy(float))[0]
            for (_, r), value in zip(branch_selected.iterrows(), predicted):
                prediction_rows.append({'system': system, 'component_index': c, 'Source Row': r['Source Row'],
                    'gamma_inferred': r.gamma, 'code11_gamma_predicted': value,
                    'code11_ln_gamma_residual': np.log(value)-np.log(r.gamma)})
        print(f'Code 11 SLE: {system}', flush=True)
        _plot_phase_diagram(system, 'code11', observed, points, properties, adapters, {}, chosen,
                            output, output, model_label='Code 11 GPflow')
        code_curve = pd.read_csv(output / f'{slug}_code11_phase_curve.csv')
        torch_curve = pd.read_csv(stage_folder / f'{slug}_stages_full_phase_curve.csv')
        combined = pd.DataFrame({'x1': code_curve.x1,
            'code11_stable_liquidus_K': code_curve.smiles_GP_stable_liquidus_K,
            'gpytorch_stable_liquidus_K': torch_curve.smiles_GP_stable_liquidus_K})
        combined.to_csv(output / f'{slug}_liquidus_comparison.csv', index=False)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True, constrained_layout=True)
        for ax, curve, title in zip(axes, (code_curve, torch_curve), ('Code 11 component branches', 'GPyTorch shared-path branches')):
            for c, column in enumerate([k for k in curve if k.endswith('_solid_branch_SLE_K')]):
                ax.plot(curve.x1, curve[column], '--', color=('tab:blue', 'tab:orange')[c], linewidth=1, label=f'Solid branch {c+1}')
            ax.plot(combined.x1, combined.code11_stable_liquidus_K, color='tab:green', linewidth=2, label='Code 11 stable liquidus')
            ax.plot(combined.x1, combined.gpytorch_stable_liquidus_K, color='tab:purple', linewidth=2, label='GPyTorch stable liquidus')
            raw = pd.DataFrame(points[system])
            ax.scatter(raw.x1, raw.T_K, c='gray', s=25, label='Experimental SLE', zorder=4)
            ax.scatter(chosen.x1, chosen.T_K, marker='*', s=110, facecolors='none', edgecolors='black', label='Selected training points', zorder=5)
            ax.set(title=title, xlabel='Component 1 mole fraction x1', xlim=(0, 1))
            ax.grid(alpha=0.2)
        axes[0].set_ylabel('SLE temperature / K')
        axes[1].legend(fontsize=8)
        fig.suptitle(f'{system}\nSame selected targets and pure properties; model comparison, not isolated backend comparison')
        filename = f'{slug}_sle_code11_vs_gpytorch.png'
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
        paths.append(filename)
        links.append((system, paths))
        for model_name, curve in [('code11', code_curve), ('gpytorch', torch_curve)]:
            values = curve.smiles_GP_stable_liquidus_K
            coverage.append({'system': system, 'model': model_name, 'n_total': len(values), 'n_finite': int(np.isfinite(values).sum())})
        (output / 'code11_parameters.json').write_text(json.dumps(records, indent=2))
    pd.concat(fit_rows, ignore_index=True).to_csv(output / 'code11_training_data.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'code11_selected_point_predictions.csv', index=False)
    pd.DataFrame(coverage).to_csv(output / 'liquidus_coverage.csv', index=False)
    (output / 'run_manifest.json').write_text(json.dumps({'stage_run': str(stage_folder), 'source_run': str(source),
        'systems': manifest['systems'], 'gpflow_version': gpflow.__version__, 'tensorflow_version': tf.__version__,
        'reference': 'reference/ACAL/cbb5a5f/Code/lib/mlAux.py buildGP/gpPredict; Code 11 GP configuration and per-component fit/anchor construction',
        'code11_config': ABRANCHES_GP_CONFIG,
        'scope': 'Fixed original 1/2-point selections; Code 11 active learning and original experimental datasets are not rerun.',
        'gpytorch': 'Saved shared anisotropic path-GP fit, predictions and SLE curves reused without refitting. Both s,n retained. No descriptors.',
        'comparison': 'Same selected experimental rows and pure properties. Code 11: independent component GPs, overall x1,T, per-mixture ideal-range scaling and 100 anchors per GP. GPyTorch: shared pooled GP, branch-local s,n and existing shared-anchor scheme. Differences cannot be attributed solely to backend.',
        'uncertainty': 'Latent ln(gamma) SD includes White, excludes likelihood; no propagated measurement/property uncertainty or SLE bands.',
        'limitations': 'Existing shared-path pooled-anchor/local-branch coordinate mismatch retained. Code 11 still learns noise and need not interpolate exactly. Failed-optimizer warnings are saved in parameters.',
        'phase_solver': 'Same existing implicit SLE solver and source Tm/Hfus used for both; pure-solid equilibrium, constant Hfus, no Cp correction; exp(mean ln gamma).'}, indent=2))
    rows = ''.join('<tr><td>'+html.escape(system)+'</td>'+''.join('<td><a href="'+html.escape(p, quote=True)+'">'+label+'</a></td>'
        for p, label in zip(paths, ('Component 1 contours', 'Component 2 contours', 'SLE comparison')))+'</tr>' for system, paths in links)
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Code 11 and GPyTorch</title>'
        '<style>body{font:16px system-ui;margin:32px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse}</style>'
        '<h1>Code 11 vs saved GPyTorch results</h1><p>Same selected experimental targets and pure properties. '
        'Code 11 fits independent component GPs; GPyTorch is the current shared path GP. This is not an isolated backend comparison. '
        'Contour means and latent SD use common scales within each figure. Numerical surfaces, curves, training rows and warnings are retained.</p>'
        '<table><tr><th>Mixture</th><th colspan="2">Contours</th><th>SLE</th></tr>'+rows+'</table>')
    from data_processing.code11_plot_status import annotate_fit_status
    annotate_fit_status(output)
    print(f'COMPLETED: {output}', flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-run', type=Path, required=True)
    args = parser.parse_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        output = run(args.stage_run)
    (output / 'numerical_warnings.json').write_text(json.dumps([
        {'category': w.category.__name__, 'message': str(w.message)} for w in caught], indent=2))

