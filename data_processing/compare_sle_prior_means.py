"""Exploratory 2D ln(gamma) prior means with the recorded sparse split.

The residual remains the existing shared chemistry-conditioned RQ + White GP.
Only its prior mean changes; chemistry encoding, targets and split are retained.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from data_processing.run_expanded_shared_identity_sle import (
    _fit_shared, _plot_system, HOLDOUT, _slug,
)


def plot_heldout_comparison(output, points):
    fig, ax = plt.subplots(figsize=(8, 5))
    raw = pd.DataFrame(points[HOLDOUT])
    ax.scatter(raw.x1, raw.T_K, color='black', label='Held-out experimental SLE', zorder=5)
    for variant, label in [('baseline', 'Baseline: zero mean'),
                           ('linear', 'Linear prior mean'), ('radial', 'Radial prior mean')]:
        curve = pd.read_csv(output / f'{_slug(HOLDOUT)}_heldout_evaluation_{variant}_phase_curve.csv')
        ax.plot(curve.x1, curve.smiles_GP_stable_liquidus_K, label=label)
    ax.set(xlabel='TMACl mole fraction x1', ylabel='SLE temperature / K',
           title=f'{HOLDOUT}\nStrict chemical-system holdout: implicit liquidus predictions')
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'figures/heldout_prior_mean_comparison.png', dpi=200)
    plt.close(fig)


def run(source, angle=45.0, center=(1.0, 0.0)):
    torch.set_num_threads(1)
    observations = pd.read_csv(source / 'inferred_activity_coefficients.csv')
    eligibility = pd.read_csv(source / 'system_eligibility.csv')
    observations = observations[observations.system.isin(
        eligibility.loc[eligibility.phase_eligible, 'system'])].copy()
    properties_table = pd.read_csv(source / 'selected_pure_properties.csv')
    properties = {system: {int(r.component_index): r._asdict() for r in g.itertuples(index=False)}
                  for system, g in properties_table.groupby('system')}
    assignments = pd.read_csv(source / 'liquidus_branch_assignments.csv')
    points = {system: g[['x1', 'T_K', 'Source Row']].to_dict('records')
              for system, g in assignments.groupby('mixture')}
    selected = pd.read_csv(source / 'representative_point_selections.csv')
    counts = selected.groupby(['mode', 'system', 'component_index']).size()
    nrep = int(counts.max())
    output = ROOT / 'data/output' / datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d/sle_prior_means_%H%M%S_%f')
    figures = output / 'figures'
    figures.mkdir(parents=True)
    variants = {'baseline': None,
                'linear': {'kind': 'linear', 'angle_degrees': angle},
                'radial': {'kind': 'radial', 'center': center}}
    records, metrics, predictions, solved_records = {}, [], [], []
    for mode in ('heldout_evaluation', 'all_systems_sparse_fit'):
        source_rows = (observations[~observations.system.eq(HOLDOUT)]
                       if mode == 'heldout_evaluation' else observations)
        for variant, prior in variants.items():
            print(f'Fitting {mode}: {variant}', flush=True)
            model, descriptors, chosen, selection, training, trange, representatives = _fit_shared(source_rows, nrep, prior)
            expected = selected[selected['mode'].eq(mode)]
            keys = lambda f: set(zip(f['system'], f['component_index'].astype(int), f['Source Row'].astype(int)))
            if keys(expected) != keys(representatives):
                raise ValueError('Training selection differs from recorded source split.')
            label = f'{mode}_{variant}'
            training.to_csv(output / f'{label}_training.csv', index=False)
            records[label] = {'model': model.parameters_record(), 'selection': selection,
                              'feature_indices': chosen.tolist(), 'temperature_anchor_range_K': trange}
            systems = [HOLDOUT] if mode == 'heldout_evaluation' else sorted(source_rows.system.unique())
            for system in systems:
                reps = representatives[representatives.system.eq(system)]
                gamma_rows, phase_rows = _plot_system(system, label, observations, points, properties,
                    model, descriptors, chosen, {}, reps, output, figures)
                for row in gamma_rows + phase_rows:
                    row.update(variant=variant, split=mode)
                predictions.extend(phase_rows)
                for metric_name, rows, field in [('gamma', gamma_rows, 'gamma_residual'),
                                                  ('liquidus_measured_xT', phase_rows, 'liquidus_residual_K')]:
                    residual = np.array([r[field] for r in rows])
                    valid = np.isfinite(residual)
                    metrics.append({'split': mode, 'variant': variant, 'system': system,
                                    'metric': metric_name, 'n_total': len(rows), 'n_finite': int(valid.sum()),
                                    'RMSE': float(np.sqrt(np.mean(residual[valid]**2))) if valid.any() else None})
                curve = pd.read_csv(output / f'{_slug(system)}_{label}_phase_curve.csv')
                raw = pd.DataFrame(points[system])
                interpolated = np.interp(raw.x1, curve.x1, curve.smiles_GP_stable_liquidus_K)
                for (_, r), predicted in zip(raw.iterrows(), interpolated):
                    solved_records.append({'split': mode, 'variant': variant, 'system': system,
                        'Source Row': r['Source Row'], 'T_measured_K': r.T_K, 'T_implicit_liquidus_K': predicted})
                if mode == 'heldout_evaluation':
                    mean_fig, axes = plt.subplots(1, 2, figsize=(11, 4))
                    xx, tt = np.meshgrid(np.linspace(0, 1, 101), np.linspace(*trange, 101))
                    z = model.scaler.base.transform(np.column_stack((xx.ravel(), tt.ravel())))
                    query = torch.tensor(np.column_stack((z, np.zeros((len(z), model.input_width-2)))), dtype=torch.float64)
                    with torch.no_grad():
                        mean = model.model.mean_module(query).numpy().reshape(xx.shape)
                    for comp, ax in enumerate(axes):
                        c = ax.contourf(xx, tt, mean, levels=24)
                        branch = observations[observations.system.eq(system) & observations.component_index.eq(comp)]
                        ax.scatter(branch.x_i, branch.T_K, c='white', edgecolors='black', s=18)
                        ax.set(xlabel='Component mole fraction x_i', ylabel='T / K', title=f'Component {comp+1}: prior mean ln(gamma)')
                        mean_fig.colorbar(c, ax=ax)
                        if prior and prior['kind'] == 'radial':
                            physical_center = model.scaler.base.inverse_transform(np.array([center]))[0]
                            ax.plot(*physical_center, 'rx', label='Assumed radial center')
                            ax.legend()
                    mean_fig.suptitle(f'{variant}: prior mean only; held-out points shown for evaluation')
                    mean_fig.tight_layout()
                    mean_fig.savefig(figures / f'{label}_prior_mean.png', dpi=160)
                    plt.close(mean_fig)
    plot_heldout_comparison(output, points)
    pd.DataFrame(metrics).to_csv(output / 'fit_metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(output / 'phase_predictions_measured_xT.csv', index=False)
    solved = pd.DataFrame(solved_records)
    solved.to_csv(output / 'implicit_liquidus_predictions.csv', index=False)
    solved['squared_error'] = (solved.T_implicit_liquidus_K - solved.T_measured_K)**2
    solved.groupby(['split','variant']).agg(n_total=('squared_error','size'), n_finite=('squared_error','count'),
        MSE_K2=('squared_error','mean')).assign(RMSE_K=lambda d: np.sqrt(d.MSE_K2)).to_csv(output / 'implicit_liquidus_metrics.csv')
    (output / 'models.json').write_text(json.dumps(records, indent=2))
    manifest = {'source_run': str(source), 'representative_points_per_branch': nrep,
       'heldout_system': HOLDOUT, 'linear_angle_degrees': angle, 'radial_center_scaled_xT': center,
       'radial_assumptions': 'Euclidean radius in training-scaled x_i,T, mean a+b*r. Center and concentric circular prior contours are modeling assumptions, not a thermodynamic result. Posterior contours need not remain circular.',
       'scaling': 'Existing training-only MinMaxScaler for x_i,T to [-1,1]. Radial center is specified in these scaled coordinates.',
       'mean_parameters': 'Intercept and slope estimated once by least squares of training ln(gamma), including virtual pure anchors. Angle and center specified before evaluation; no holdout tuning.',
       'residual': 'Existing shared chemistry-conditioned exact RQ+White GP, same optimizer, initialization, noise constraints, descriptors, branch-role encoding and targets. Residual hyperparameters refit per variant as in baseline.',
       'branch_limitation': 'Branches retain their component roles. No directional derivative data are used. Neither branch geometry nor these assumed means identifies perpendicular gradients; off-path behavior remains prior/kernel driven.',
       'evaluation': 'Existing measured-(x,T) gamma-to-liquidus metric preserved. Also report temperature obtained from the existing implicit branch solver interpolated at measured x. Missing predictions counted explicitly; source all-systems mode remains an in-sample system diagnostic.',
       'uncertainty': 'Source point-estimate thermodynamic assumptions preserved. No new measurement/property uncertainty inferred.',
       'pca': 'Retired from the active workflow. Historical PC1 outputs retained.'}
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(output, flush=True)
    print(pd.DataFrame(metrics).query("split == 'heldout_evaluation'").to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--linear-angle-degrees', type=float, default=45.0)
    parser.add_argument('--radial-center', type=float, nargs=2, default=(1.0, 0.0), metavar=('X_SCALED','T_SCALED'))
    args = parser.parse_args()
    run(args.source_run, args.linear_angle_degrees, tuple(args.radial_center))
