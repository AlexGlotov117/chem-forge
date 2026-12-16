"""Refine the saved per-primary experiments using the requested contour RMSE objective."""
import argparse
import json
import sys
import warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from models.reference_calibrated_primary_gp import restore_primary, calibrate
from data_processing.tune_primary_gp_code11 import report_variant, dump, finite_number, inputs_for_grid
from data_processing.run_expanded_shared_identity_sle import HOLDOUT, _slug


def run(parent, resume=None):
    torch.set_num_threads(1)
    manifest = json.loads((parent / 'run_manifest.json').read_text())
    source = Path(manifest['source_run'])
    stage = Path(manifest['source_stage_run'])
    reference_dir = stage / 'code11_vs_gpytorch'
    selected = pd.read_csv(parent / 'source_selected_rows_including_holdout.csv')
    training = pd.read_csv(parent / 'training_data.csv')
    observed = pd.read_csv(source / 'inferred_activity_coefficients.csv')
    props = pd.read_csv(source / 'selected_pure_properties.csv')
    properties = {s: {int(r.component_index): r._asdict() for r in g.itertuples(index=False)} for s, g in props.groupby('system')}
    assignments = pd.read_csv(source / 'liquidus_branch_assignments.csv')
    points = {s: g[['x1', 'T_K', 'Source Row']].to_dict('records') for s, g in assignments.groupby('mixture')}
    statuses = pd.read_csv(reference_dir / 'code11_fit_status.csv')
    status = {(r.system, int(r.component_index)): bool(r.optimizer_failure_warning) for r in statuses.itertuples(index=False)}
    metadata, references = {}, {}
    for (system, c), frame in selected.groupby(['system', 'component_index']):
        key = (system, int(c))
        metadata[key] = frame.iloc[0].to_dict()
        references[key] = pd.read_csv(reference_dir / f'{_slug(system)}_component{int(c)}_contours.csv')
    output = Path(resume) if resume else ROOT / 'data/output' / datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d/primary_gp_reference_refinement_%H%M%S_%f')
    if resume:
        previous = json.loads((output / 'run_manifest.json').read_text())
        if Path(previous['parent_experiment']).resolve() != parent.resolve():
            raise ValueError('Resume parent does not match the saved experiment.')
    else:
        output.mkdir()
    manifest.update({'parent_experiment': str(parent),
        'tuning': 'Bounded L-BFGS-B hyperparameter optimization of branch-balanced Code 11 contour MSE, stride 12. Two starts: selected MLL model and a smooth-T/short-partner-scale start. Accept only converged refinements that lower contour RMSE on stride-4 training-reference grid. No heldout or failed-Code11-reference surfaces are used.',
        'noise_calibration': 'For accepted refinement: White fixed to 1e-10, total training nugget optimized as likelihood variance. This decomposition is not identifiable from mean contour matching and is not measured instrument uncertainty.',
        'calibration_bounds': {'log_lengthscales': [-7, 7], 'log_variance': [-14, 9], 'log_RQ_alpha': [-7, 9], 'total_nugget': [1e-7, 10]},
        'prior_inspection_note': 'The designated holdout has been plotted in earlier exploratory work; it is excluded from this optimization and is not a newly untouched confirmatory holdout.',
        'targets': 'Same sparse inferred experimental log-gamma conditioning targets and virtual anchors. Dense Code 11 means calibrate hyperparameters only; they are not added as measured observations.'})
    dump(output / 'run_manifest.json', manifest)
    training.to_csv(output / 'training_data.csv', index=False)
    selected.to_csv(output / 'source_selected_rows_including_holdout.csv', index=False)
    pd.read_csv(parent / 'partner_descriptor_values.csv').to_csv(output / 'partner_descriptor_values.csv', index=False)
    summaries, physical_summaries = [], []
    for variant in ('xT', 'xT_partner_MW'):
        directory = output / variant
        (directory / 'models').mkdir(parents=True, exist_ok=bool(resume))
        original_records = json.loads((parent / variant / 'model_records.json').read_text())
        saved_records = json.loads((directory / 'model_records.json').read_text()) if resume and (directory / 'model_records.json').exists() else {}
        records, winners, calibration_rows, scores = {}, {}, [], []
        for primary, group in original_records.items():
            name = group['primary_name']
            candidate = group['selected_candidate']
            original_record = group['candidates'][candidate]
            old_model = restore_primary(parent / variant / 'models' / _slug(name), original_record)
            trusted = [key for key, meta in metadata.items() if meta['primary_key'] == primary
                       and key[0] != HOLDOUT and not status[key]]
            print(f'Refining {variant}: {name}; {len(trusted)} trusted branches', flush=True)
            if primary in saved_records:
                prior_saved = saved_records[primary]
                original_record = prior_saved['candidates'][prior_saved['selected_candidate']]
                winner = restore_primary(directory / 'models' / _slug(name), original_record)
                calibration = prior_saved['reference_calibration']
            elif trusted:
                def grid(stride):
                    frames = [references[key].iloc[::stride] for key in trusted]
                    inputs = np.vstack([inputs_for_grid(old_model, f, metadata[key]['partner_molar_mass_g_mol'])
                                        for key, f in zip(trusted, frames)])
                    target = np.concatenate([f.code11_ln_gamma_mean.to_numpy() for f in frames])
                    return inputs, target
                q_opt, t_opt = grid(12)
                q_select, t_select = grid(4)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    winner, calibration = calibrate(old_model, q_opt, t_opt, q_select, t_select)
                calibration['warnings'] = [str(w.message) for w in caught]
            else:
                winner, calibration = old_model, {'accepted': False, 'reason': 'No trusted non-holdout reference branch'}
            winners[primary] = winner
            records[primary] = deepcopy(saved_records[primary] if primary in saved_records else group)
            if calibration['accepted']:
                candidate = 'reference_rmse_calibrated'
                records[primary]['candidates'][candidate] = winner.record()
                records[primary]['selected_candidate'] = candidate
                records[primary]['selection_basis'] = 'Lower training-reference contour RMSE after bounded hyperparameter calibration'
            records[primary]['reference_calibration'] = calibration
            model_dir = directory / 'models' / _slug(name)
            model_dir.mkdir(exist_ok=bool(resume))
            primary_training = training[training.primary_key.eq(primary)]
            primary_training.to_csv(model_dir / 'training_data.csv', index=False)
            dump(model_dir / f'{candidate}.json', winner.record())
            torch.save({'state_dict': winner.gp.model.state_dict(), 'train_x': winner.gp.model.train_inputs[0],
                        'train_y': winner.gp.model.train_targets}, model_dir / f'{candidate}.pt')
            calibration_rows.append({'primary_name': name, 'primary_key': primary, 'variant': variant,
                'n_trusted_reference_branches': len(trusted), 'accepted': calibration['accepted'],
                'initial_RMSE': calibration.get('initial_selection_RMSE'), 'refined_RMSE': calibration.get('final_selection_RMSE')})
            scores.append({'primary_name': name, 'primary_key': primary, 'variant': variant,
                'candidate': candidate, 'n_trusted_reference_branches': len(trusted),
                'optimizer_success': winner.gp.parameters_record()['optimizer_success'],
                'tuning_ln_gamma_RMSE': calibration.get('final_selection_RMSE'), 'fit_exception': None})
            dump(directory / 'model_records.json', records)
            pd.DataFrame(calibration_rows).to_csv(directory / 'reference_calibration.csv', index=False)
            pd.DataFrame(scores).to_csv(directory / 'candidate_scores.csv', index=False)
            pd.DataFrame([{'primary_name': r['primary_name'], 'primary_key': k, 'candidate': r['selected_candidate'],
                'selection_basis': r['selection_basis']} for k, r in records.items()]).to_csv(directory / 'selected_configurations.csv', index=False)
        if resume and (directory / 'index.html').exists() and (directory / 'experimental_liquidus_predictions.csv').exists():
            contours = pd.read_csv(directory / 'contour_metrics.csv')
            phases = pd.read_csv(directory / 'experimental_liquidus_predictions.csv')
        else:
            contours, phases = report_variant(variant, winners, directory, stage, metadata, references, status,
                                              observed, selected, points, properties, reference_dir)
        for heldout in (False, True):
            for warned in (False, True):
                group = contours[contours.heldout_system.eq(heldout) & contours.code11_optimizer_warning.eq(warned)]
                if len(group):
                    summaries.append({'variant': variant, 'heldout_system': heldout, 'code11_optimizer_warning': warned,
                        'n_branches': len(group), 'ln_gamma_RMSE': finite_number(np.sqrt(np.mean(group.ln_gamma_RMSE**2))),
                        'old_shared_path_ln_gamma_RMSE': finite_number(np.sqrt(np.mean(group.old_shared_path_ln_gamma_RMSE**2)))})
            for used in (False, True):
                group = phases[phases.heldout_system.eq(heldout) & phases.used_for_fitting.eq(used)]
                if len(group):
                    physical_summaries.append({'variant': variant, 'heldout_system': heldout, 'used_for_fitting': used,
                        'n_total': len(group), 'n_finite': int(np.isfinite(group.residual_K).sum()),
                        'liquidus_RMSE_K': finite_number(np.sqrt(np.mean(group.residual_K.to_numpy()**2))),
                        'code11_liquidus_RMSE_K': finite_number(np.sqrt(np.mean(group.code11_residual_K.to_numpy()**2)))})
        pd.DataFrame(summaries).to_csv(output / 'contour_summary.csv', index=False)
        pd.DataFrame(physical_summaries).to_csv(output / 'liquidus_summary.csv', index=False)
        print(f'VARIANT COMPLETED: {directory}', flush=True)
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Refined primary GP comparisons</title>'
        '<style>body{font:18px system-ui;margin:32px}li{margin:16px}</style><h1>Contour-RMSE-calibrated per-primary GPs</h1>'
        '<p>Same sparse conditioning observations. Hyperparameters calibrated to usable Code 11 training-system contours; this is surrogate matching, not independent validation. '
        'The designated holdout is excluded from fitting and calibration. Every accepted refinement improves its primary-specific selection-grid RMSE.</p>'
        '<ol><li><a href="xT/index.html">GP(x_i,T): contours and SLE</a></li>'
        '<li><a href="xT_partner_MW/index.html">GP(x_i,T,partner molar mass): contours and SLE</a></li></ol>'
        '<p><a href="contour_summary.csv">Contour RMSE</a> | <a href="liquidus_summary.csv">Experimental liquidus RMSE</a> | <a href="run_manifest.json">Assumptions</a></p>')
    # Add calibration provenance to generic report pages reused from the MLL experiment.
    for variant in ('xT', 'xT_partner_MW'):
        index = output / variant / 'index.html'
        page = index.read_text().replace('Configurations selected using converged Code 11', 'Hyperparameters calibrated and configurations selected using converged Code 11')
        page = page.replace('<table>', '<p><a href="reference_calibration.csv">Before/after calibration scores</a></p><table>')
        index.write_text(page)
    print(f'COMPLETED: {output}', flush=True)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-experiment', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        output = run(args.parent_experiment, args.resume)
    dump(output / 'numerical_warnings.json', [{'category': w.category.__name__, 'message': str(w.message)} for w in caught])


