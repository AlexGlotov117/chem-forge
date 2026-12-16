"""Aggregate root topology and optimizer diagnostics for adaptive GP reports."""
import argparse
import sys
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))



def fit_quality(root):
    import torch
    from data_processing.run_partner_sharing_study import context, Predictor, slug, HOLDOUT
    from data_processing.iterate_partner_kernel_learning import spec_for, load_model
    torch.set_num_threads(1)
    choices = json.loads((root/'selection_locked_before_final_evaluation.json').read_text())['choices']
    budget = json.loads((root/'run_manifest.json').read_text())['maxiter_per_start']
    rows = []
    for points in (1, 2):
        ctx = context(points)
        selected = ctx['chosen'][ctx['chosen'].system.ne(HOLDOUT)]
        for stage, family in [('02_learned_shared_kernel', 'shared'), ('03_regularized_joint_kernels', 'joint')]:
            for mode in ['identity', 'descriptor']:
                directory = root/stage/('points_'+str(points))/mode
                config = choices[str(points)+'_'+mode][family]
                models = {}
                for primary, frame in ctx['training'].groupby('primary_key'):
                    spec = spec_for(ctx, primary, frame, mode, config,
                        directory/'models'/slug(frame.solid_name.iloc[0]), budget)
                    models[primary] = load_model(spec)
                predictor = Predictor(ctx, models)
                phase = pd.read_csv(directory/'experimental_liquidus_predictions.csv')
                stable_errors = {(r['system'], int(r['Source Row'])): r['implicit_error_K'] for _,r in phase.iterrows()}
                for (system, component), group in selected.groupby(['system', 'component_index']):
                    mean, _ = predictor.predict((system,int(component)), group[['x_i','T_K']].to_numpy(float))
                    for (_, point), prediction in zip(group.iterrows(), mean):
                        target = float(np.log(point.gamma))
                        rows.append({'stage': stage, 'points_per_branch': points, 'mode': mode,
                            'system': system, 'component_index': int(component), 'Source Row': int(point['Source Row']),
                            'x_i': point.x_i, 'T_K': point.T_K, 'target_ln_gamma': target,
                            'predicted_ln_gamma': float(prediction), 'ln_gamma_error': float(prediction-target),
                            'implicit_stable_liquidus_error_K': stable_errors[(system,int(point['Source Row']))]})
    frame = pd.DataFrame(rows)
    frame.to_csv(root/'04_evaluation/selected_target_predictions.csv', index=False)
    summaries = []
    for keys, group in frame.groupby(['stage','points_per_branch','mode']):
        summaries.append({'stage': keys[0], 'points_per_branch': keys[1], 'mode': keys[2], 'n_selected': len(group),
            'ln_gamma_RMSE': float(np.sqrt(np.mean(group.ln_gamma_error.to_numpy()**2))),
            'max_abs_ln_gamma_error': float(group.ln_gamma_error.abs().max()),
            'implicit_stable_liquidus_RMSE_K': float(np.sqrt(np.mean(group.implicit_stable_liquidus_error_K.to_numpy()**2)))})
    pd.DataFrame(summaries).to_csv(root/'04_evaluation/selected_target_fit_quality.csv', index=False)


def summarize(root):
    fit_quality(root)
    validation = []
    for path in (root/'01_inner_validation').glob('points_*/*/*/fold_*/validation_phase_curve.csv'):
        frame = pd.read_csv(path)
        relative = path.relative_to(root/'01_inner_validation').parts
        curve = frame.stable_liquidus_K.to_numpy()
        roots = [c for c in frame if c.endswith('_root_count')]
        validation.append({'points_per_branch': int(relative[0].split('_')[1]), 'mode': relative[1],
            'configuration': relative[2], 'fold': relative[3],
            'n_finite_stable_grid_points': int(np.isfinite(curve).sum()),
            'n_finite_branch_0_grid_points': int(np.isfinite(frame.branch_0_K).sum()),
            'n_finite_branch_1_grid_points': int(np.isfinite(frame.branch_1_K).sum()),
            'max_adjacent_temperature_change_K': float(np.nanmax(np.abs(np.diff(curve)))),
            'branch_grid_points_with_multiple_roots': int(sum((frame[c]>1).sum() for c in roots)),
            'maximum_roots_at_one_composition': int(max((frame[c].max() for c in roots), default=0))})
    pd.DataFrame(validation).to_csv(root/'01_inner_validation/root_topology_diagnostics.csv', index=False)
    final, fits, counts, hashes = [], [], [], []
    for stage in ['02_learned_shared_kernel', '03_regularized_joint_kernels']:
        for points in (1, 2):
            for mode in ['identity', 'descriptor']:
                directory = root/stage/('points_'+str(points))/mode
                phase = pd.read_csv(directory/'phase_metrics.csv')
                phase['stage'], phase['points_per_branch'], phase['mode'] = stage, points, mode
                final.append(phase)
                counts.append({'stage': stage, 'points_per_branch': points, 'mode': mode,
                    'mixtures': phase.system.nunique(), 'contour_figures': len(list((directory/'plots').glob('*_contours.png'))),
                    'phase_figures': len(list((directory/'plots').glob('*_sle.png'))),
                    'checkpointed_primary_models': len(list((directory/'models').glob('*/model.pt')))})
                for path in (directory/'models').glob('*/model.json'):
                    record = json.loads(path.read_text())
                    fit = record['fit']
                    for attempt in fit.get('attempts', []):
                        fits.append({'stage': stage, 'points_per_branch': points, 'mode': mode,
                            'primary': path.parent.name, 'configuration': record['configuration'],
                            'start': attempt.get('start'), 'optimizer_success': attempt['success'],
                            'optimizer_message': attempt['message'], 'iterations': attempt.get('iterations'),
                            'selected_fit_has_successful_start': fit.get('any_optimizer_success'),
                            'rho': fit.get('rho'), 'normalized_rescue_jitter': fit.get('normalized_rescue_jitter'),
                            'rho_at_upper_bound': fit.get('rho', 0)>=.5-1e-6})
                for row in pd.read_csv(directory/'code11_benchmark/source_hashes.csv').itertuples(index=False):
                    archived = hashlib.sha256((directory/'code11_benchmark'/row.file).read_bytes()).hexdigest()
                    original = hashlib.sha256((ROOT/row.source).read_bytes()).hexdigest()
                    hashes.append({'stage': stage, 'points_per_branch': points, 'mode': mode, 'file': row.file,
                        'unchanged': archived == original == row.sha256})
    evaluation = root/'04_evaluation'
    pd.concat(final, ignore_index=True).to_csv(evaluation/'phase_roots_and_coverage.csv', index=False)
    pd.DataFrame(fits).to_csv(evaluation/'optimizer_attempts.csv', index=False)
    pd.DataFrame(counts).to_csv(root/'completed_output_counts.csv', index=False)
    pd.DataFrame(hashes).to_csv(root/'preserved_code11_hashes.csv', index=False)
    count_frame = pd.DataFrame(counts)
    summary = {'reporting_cases': len(counts), 'new_contour_figures': int(count_frame.contour_figures.sum()),
        'new_model_phase_figures': int(count_frame.phase_figures.sum()), 'checkpointed_full_models': int(count_frame.checkpointed_primary_models.sum()),
        'inner_validation_phase_figures': len(validation), 'code11_files_compared': len(hashes),
        'code11_hash_mismatches': int(sum(not row['unchanged'] for row in hashes)),
        'root_diagnostics': 'Maximum adjacent change and root multiplicity are descriptive, not post-hoc model-selection criteria.',
        'tests': 'No unit-test suite run; this aggregates the requested scientific experiment outputs.'}
    (root/'report_summary.json').write_text(json.dumps(summary, indent=2))
    import html
    review = pd.concat(final, ignore_index=True).sort_values('max_curve_jump_K', ascending=False)
    import re
    review['figure'] = ['<a href="../'+str(Path(stage)/('points_'+str(points))/mode/'plots'/
        (re.sub(r'[^a-z0-9]+', '_', system.lower()).strip('_')+'_sle.png'))+'">Open plot</a>'
        for stage, points, mode, system in zip(review.stage, review.points_per_branch, review['mode'], review.system)]
    review['system'] = review.system.map(html.escape)
    (evaluation/'root_topology_review.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Root topology and coverage</title>'
        '<style>body{font:15px system-ui;margin:24px}td,th{padding:6px;border:1px solid #bbb}table{border-collapse:collapse}</style>'
        '<h1>Root topology and coverage</h1><p>Sorted by largest adjacent stable-liquidus change. '
        'Root multiplicity, missing branch roots and sharp changes remain visible; these diagnostics do not alter locked model selection.</p>'+
        review[['stage','points_per_branch','mode','system','n_finite','max_curve_jump_K','multiple_root_compositions','figure']].to_html(index=False,escape=False),encoding='utf-8')
    page = root/'index.html'
    text = page.read_text(encoding='utf-8')
    if 'phase_roots_and_coverage.csv' not in text:
        text += ('<p><a href="00_preserved_benchmarks/index.html">Preserved reference benchmarks</a> | '
            '<a href="software_versions.json">Software versions</a> | '
            '<a href="01_inner_validation/root_topology_diagnostics.csv">Validation root topology</a> | '
            '<a href="04_evaluation/phase_roots_and_coverage.csv">Final root topology and coverage</a> | '
            '<a href="04_evaluation/optimizer_attempts.csv">Optimizer attempts and flags</a> | '
            '<a href="04_evaluation/root_topology_review.html">Root-topology plot review</a> | '
            '<a href="04_evaluation/selected_target_fit_quality.csv">Selected activity-target fit versus liquidus error</a> | '
            '<a href="completed_output_counts.csv">Completed output counts</a> | '
            '<a href="preserved_code11_hashes.csv">Preserved Code 11 hashes</a></p>')
        page.write_text(text, encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    summarize(parser.parse_args().output)
