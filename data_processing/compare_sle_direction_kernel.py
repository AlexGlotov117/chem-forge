"""Exploratory full-rank x,T rotation with anisotropic RQ correlation.

The residual remains the existing shared chemistry-conditioned RQ + White GP.
The zero mean, chemistry encoding, targets and split are retained.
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
    for variant, label in [('baseline', 'Current isotropic GP'),
                           ('axis_aligned', 'Axis-aligned anisotropic GP'),
                           ('rotated', 'Perpendicular long-axis GP')]:
        curve = pd.read_csv(output / f'{_slug(HOLDOUT)}_heldout_evaluation_{variant}_phase_curve.csv')
        ax.plot(curve.x1, curve.smiles_GP_stable_liquidus_K, label=label)
    ax.set(xlabel='TMACl mole fraction x1', ylabel='SLE temperature / K',
           title=f'{HOLDOUT}\nStrict chemical-system holdout: implicit liquidus predictions')
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'figures/heldout_direction_comparison.png', dpi=200)
    plt.close(fig)


def plot_training_rotation(output):
    records = json.loads((output / 'models.json').read_text())
    for mode in ('heldout_evaluation', 'all_systems_sparse_fit'):
        rec = records[f'{mode}_rotated']['rotation']
        training = pd.read_csv(output / f'{mode}_rotated_training.csv')
        training = training[training.component_index.isin((0, 1))]
        low, high = np.array(rec['input_min']), np.array(rec['input_max'])
        z = 2 * (training[['x_i', 'T_K']].to_numpy() - low) / (high - low) - 1
        center = np.array(rec['scaled_xT_mean'])
        rotation = np.array(rec['rotation_columns_perpendicular_parallel'])
        rotated = (z - center) @ rotation
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].scatter(z[:, 0], z[:, 1], s=18)
        for i, (name, color) in enumerate([('Perpendicular', 'tab:red'), ('Parallel', 'tab:green')]):
            arrow = rotation[:, i] * 0.6
            axes[0].arrow(*center, *arrow, width=0.008, color=color, length_includes_head=True)
            axes[0].text(*(center + arrow), name, color=color)
        axes[0].set(xlabel='Scaled composition x_i', ylabel='Scaled T', title='Training inputs and fitted rotation')
        axes[1].scatter(rotated[:, 0], rotated[:, 1], s=18)
        axes[1].set(xlabel='Perpendicular coordinate', ylabel='Parallel coordinate', title='Both coordinates retained')
        for ax in axes:
            ax.set_aspect('equal', adjustable='datalim')
            ax.grid(alpha=0.2)
        fig.suptitle(f'{mode}: input correlation only; no gradient inference')
        fig.tight_layout()
        fig.savefig(output / f'figures/{mode}_training_rotation.png', dpi=180)
        plt.close(fig)
        params = records[f'{mode}_rotated']['model']
        scales = np.array(params['xt_lengthscales'])
        offsets = np.linspace(-2.0, 2.0, 201)
        dx, dt = np.meshgrid(offsets, offsets)
        rotated_offsets = np.column_stack((dx.ravel(), dt.ravel())) @ rotation
        distance = ((rotated_offsets / scales) ** 2).sum(axis=1)
        alpha = params['rq_alpha']
        correlation = (1 + distance / (2 * alpha)) ** (-alpha)
        fig, ax = plt.subplots(figsize=(6, 5))
        c = ax.contourf(dx, dt, correlation.reshape(dx.shape), levels=np.linspace(0, 1, 21))
        for i, (name, color) in enumerate([('Perpendicular', 'red'), ('Parallel', 'orange')]):
            vector = rotation[:, i] * 0.8
            ax.arrow(0, 0, *vector, width=0.012, color=color, length_includes_head=True)
            ax.text(*vector, name, color=color)
        ax.set(xlabel='Scaled composition offset', ylabel='Scaled T offset',
               title=f'{mode}: fitted kernel correlation\n'
                     f'l_perpendicular={scales[0]:.3g}, l_parallel={scales[1]:.3g}')
        ax.set_aspect('equal')
        fig.colorbar(c, ax=ax, label='RQ correlation at fixed chemical descriptors')
        fig.tight_layout()
        fig.savefig(output / f'figures/{mode}_perpendicular_kernel_correlation.png', dpi=180)
        plt.close(fig)


def run(source):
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
    output = ROOT / 'data/output' / datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d/sle_perpendicular_long_axis_%H%M%S_%f')
    figures = output / 'figures'
    figures.mkdir(parents=True)
    variants = {'baseline': (False, False), 'axis_aligned': (True, False), 'rotated': (True, True)}
    records, metrics, predictions, solved_records = {}, [], [], []
    for mode in ('heldout_evaluation', 'all_systems_sparse_fit'):
        source_rows = (observations[~observations.system.eq(HOLDOUT)]
                       if mode == 'heldout_evaluation' else observations)
        for variant, (anisotropic, rotate) in variants.items():
            print(f'Fitting {mode}: {variant}', flush=True)
            model, descriptors, chosen, selection, training, trange, representatives = _fit_shared(source_rows, nrep, anisotropic_xt=anisotropic, rotate_xt=rotate, perpendicular_long_axis=rotate)
            expected = selected[selected['mode'].eq(mode)]
            keys = lambda f: set(zip(f['system'], f['component_index'].astype(int), f['Source Row'].astype(int)))
            if keys(expected) != keys(representatives):
                raise ValueError('Training selection differs from recorded source split.')
            label = f'{mode}_{variant}'
            training.to_csv(output / f'{label}_training.csv', index=False)
            records[label] = {'model': model.parameters_record(), 'selection': selection,
                              'feature_indices': chosen.tolist(), 'temperature_anchor_range_K': trange,
                              'rotation': getattr(model.scaler, 'record', None)}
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
    plot_heldout_comparison(output, points)
    pd.DataFrame(metrics).to_csv(output / 'fit_metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(output / 'phase_predictions_measured_xT.csv', index=False)
    solved = pd.DataFrame(solved_records)
    solved.to_csv(output / 'implicit_liquidus_predictions.csv', index=False)
    solved['squared_error'] = (solved.T_implicit_liquidus_K - solved.T_measured_K)**2
    solved.groupby(['split','variant']).agg(n_total=('squared_error','size'), n_finite=('squared_error','count'),
        MSE_K2=('squared_error','mean')).assign(RMSE_K=lambda d: np.sqrt(d.MSE_K2)).to_csv(output / 'implicit_liquidus_metrics.csv')
    (output / 'models.json').write_text(json.dumps(records, indent=2))
    plot_training_rotation(output)
    manifest = {'source_run': str(source), 'representative_points_per_branch': nrep,
       'heldout_system': HOLDOUT,
       'rotation': 'Primary axis is rotated 90 degrees from the training-only dominant covariance eigenvector of scaled representative experimental x_i,T inputs. Secondary axis is parallel to that trend. Keep both orthonormal coordinates; no truncation or whitening. Virtual pure anchors excluded from rotation estimation.',
       'scaling': 'Existing training-only x_i,T MinMax scaling to [-1,1], including existing pure anchors in scaler fit. Chemistry encoding unchanged.',
       'kernel': 'RQ + White with zero mean. Baseline original isotropic scale; both anisotropic variants use two independent x,T (or perpendicular,parallel) scales plus the original shared chemistry-block scale. All other kernel, noise and optimizer settings unchanged. Rotation fixed before marginal likelihood fitting.',
       'orientation_constraint': 'For the perpendicular variant, l_perpendicular = l_parallel + positive gap. This explicitly places the covariance long axis perpendicular to the input trend. This is a modeling assumption and changes the covariance family relative to an unconstrained axis swap. Both scales remain learned; neither input is dropped. Initial scales are 1.001 perpendicular and 1 parallel.',
       'prior_interpretation': 'Input-correlation prior. Dominant input direction does not imply that the ln(gamma) gradient points along that direction. Perpendicular behavior and learned cross scale are weakly constrained by sparse data.',
       'evaluation': 'Recorded representative rows checked exactly for both modes. Strict chemical holdout retained. All-systems mode is an in-sample-system diagnostic. Original measured-xT and implicit phase solver metrics retained, with missing-prediction counts.',
       'uncertainty': 'Existing point-estimate pure properties and targets retained. No new measurement/property uncertainty assumptions.'}
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(output, flush=True)
    print(pd.DataFrame(metrics).query("split == 'heldout_evaluation'").to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    args = parser.parse_args()
    run(args.source_run)
