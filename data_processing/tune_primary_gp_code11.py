"""Tune per-primary SLE GPs to training-system Code 11 contour similarity.

Fits use only original sparse experimental targets and virtual anchors. Code 11
contours are tuning references, not extra experimental targets or validation truth.
"""
import argparse
import html
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from encoders.partner_molar_mass import partner_molar_mass, descriptor_record
from encoders.role_aware_smiles import canonical_smiles
from models.primary_compound_sle_gp import PrimaryCompoundGP, PrimaryBranchAdapter, CANDIDATES
from data_processing.run_expanded_shared_identity_sle import HOLDOUT, _slug, _plot_phase_diagram, _sle_temperature_from_gamma


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def finite_number(value):
    return float(value) if np.isfinite(value) else None


def build_training(selected, properties):
    experimental = selected[~selected.system.eq(HOLDOUT)].copy()
    anchors, records = [], []
    x1 = np.linspace(0, 1, 101)
    for (system, component), branch in experimental.groupby(['system', 'component_index']):
        ideal = []
        for c in (0, 1):
            p = properties[system][c]
            ideal.append(_sle_temperature_from_gamma(x1 if c == 0 else 1-x1, np.ones(101),
                         float(p['Tm_K']), float(p['Hfus_J_per_mol'])))
        stable = np.fmax(*ideal)
        lower, upper = float(np.nanmin(stable)), float(np.nanmax(stable))
        frame = pd.concat([branch.iloc[[0]].copy() for _ in range(100)], ignore_index=True)
        frame['T_K'] = np.linspace(lower, upper, 100)
        frame['x_i'] = 1.0
        frame['x1'] = 1.0 if component == 0 else 0.0
        frame['gamma'], frame['ln_gamma'] = 1.0, 0.0
        frame['Source Row'] = np.nan
        frame['data_role'] = 'virtual_pure_endpoint'
        anchors.append(frame)
        records.append({'system': system, 'component_index': int(component), 'n_anchors': 100,
                        'T_min_K': lower, 'T_max_K': upper, 'x_i': 1.0})
    training = pd.concat([experimental] + anchors, ignore_index=True)
    return training, records


def inputs_for_grid(model, reference, mass):
    inputs = reference[['x_i', 'T_K']].to_numpy(float)
    return np.column_stack((inputs, np.full(len(inputs), mass))) if model.use_partner_descriptor else inputs


def tune_variant(variant, training, branch_metadata, references, status, output):
    use_descriptor = variant == 'xT_partner_MW'
    destination = output / variant
    (destination / 'models').mkdir(parents=True)
    winners, records, scores, selections = {}, {}, [], []
    for primary, frame in training.groupby('primary_key', sort=True):
        name = frame.solid_name.iloc[0]
        print(f'Fitting {variant}: {name} ({len(frame)} rows)', flush=True)
        directory = destination / 'models' / _slug(name)
        directory.mkdir()
        frame.to_csv(directory / 'training_data.csv', index=False)
        trusted = [key for key, meta in branch_metadata.items() if meta['primary_key'] == primary
                   and key[0] != HOLDOUT and not status[key]]
        candidates = []
        records[primary] = {'primary_name': name, 'candidates': {}}
        for config in CANDIDATES:
            candidate = config['name']
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model = PrimaryCompoundGP(use_descriptor).fit(frame, config)
                    branch_mse = []
                    for key in trusted:
                        reference = references[key].iloc[::4]
                        mean = model.predict_ln_mean(inputs_for_grid(model, reference,
                            branch_metadata[key]['partner_molar_mass_g_mol']))
                        residual = mean - reference.code11_ln_gamma_mean.to_numpy()
                        branch_mse.append(float(np.mean(residual**2)) if np.isfinite(residual).all() else np.inf)
                score = float(np.sqrt(np.mean(branch_mse))) if branch_mse else None
                record = model.record()
                record['warnings'] = [str(w.message) for w in caught]
                record['tuning_ln_gamma_RMSE'] = finite_number(score) if score is not None else None
                record['n_trusted_reference_branches'] = len(trusted)
                records[primary]['candidates'][candidate] = record
                dump(directory / f'{candidate}.json', record)
                torch.save({'state_dict': model.gp.model.state_dict(),
                    'train_x': model.gp.model.train_inputs[0], 'train_y': model.gp.model.train_targets},
                    directory / f'{candidate}.pt')
                success = record['parameters']['optimizer_success']
                fallback = record['parameters']['negative_log_marginal_likelihood'] / len(frame)
                rank_score = score if score is not None else fallback
                if np.isfinite(rank_score):
                    candidates.append((not success, rank_score, candidate, model))
                scores.append({'variant': variant, 'primary_name': name, 'primary_key': primary,
                    'candidate': candidate, 'tuning_ln_gamma_RMSE': finite_number(score) if score is not None else None,
                    'n_trusted_reference_branches': len(trusted), 'optimizer_success': success,
                    'n_experimental_targets': int(frame.component_index.notna().sum() - frame.data_role.eq('virtual_pure_endpoint').sum()),
                    'negative_log_marginal_likelihood': record['parameters']['negative_log_marginal_likelihood'],
                    'fit_exception': None})
            except Exception as error:
                message = f'{type(error).__name__}: {error}'
                records[primary]['candidates'][candidate] = {'fit_exception': message}
                scores.append({'variant': variant, 'primary_name': name, 'primary_key': primary,
                               'candidate': candidate, 'fit_exception': message, 'optimizer_success': False})
                print(f'Candidate failed: {variant}/{name}/{candidate}: {message}', flush=True)
        if not candidates:
            dump(destination / 'model_records.json', records)
            raise RuntimeError(f'No finite candidate for {name}')
        # Prefer converged fits; score only trusted, non-holdout Code 11 surfaces.
        candidates.sort(key=lambda item: item[:3])
        failed, score, candidate, winner = candidates[0]
        winners[primary] = winner
        records[primary]['selected_candidate'] = candidate
        records[primary]['selection_basis'] = 'Training-reference contour RMSE' if trusted else 'Training marginal likelihood: no converged Code 11 reference for this primary'
        selections.append({'variant': variant, 'primary_name': name, 'primary_key': primary,
            'candidate': candidate, 'selection_basis': records[primary]['selection_basis'],
            'selection_score': float(score), 'optimizer_success': not failed,
            'n_trusted_reference_branches': len(trusted)})
        dump(destination / 'model_records.json', records)
        pd.DataFrame(scores).to_csv(destination / 'candidate_scores.csv', index=False)
        pd.DataFrame(selections).to_csv(destination / 'selected_configurations.csv', index=False)
    return winners, destination


def report_variant(variant, winners, directory, stage, metadata, references, status,
                   observed, selected, points, properties, reference_dir):
    contour_scores, gamma_rows, phase_rows, coverage, links = [], [], [], [], []
    systems = sorted(selected.system.unique())
    for system in systems:
        print(f'Plotting {variant}: {system}', flush=True)
        slug = _slug(system)
        chosen = selected[selected.system.eq(system)]
        system_obs = observed[observed.system.eq(system)]
        adapters, paths = {}, []
        for c in (0, 1):
            key = (system, c)
            meta, reference = metadata[key], references[key]
            if meta['primary_key'] not in winners:
                raise ValueError(f'Unseen primary has no training GP: {meta["solid_name"]}')
            model = winners[meta['primary_key']]
            adapters[c] = PrimaryBranchAdapter(model, meta['partner_molar_mass_g_mol'])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                mean, sd = model.predict_ln(inputs_for_grid(model, reference, meta['partner_molar_mass_g_mol']))
            frame = reference[['x_i', 'T_K', 'code11_ln_gamma_mean', 'code11_ln_gamma_sd']].copy()
            frame['gpytorch_ln_gamma_mean'], frame['gpytorch_ln_gamma_sd'] = mean, sd
            frame.to_csv(directory / f'{slug}_component{c}_contours.csv', index=False)
            residual = mean - reference.code11_ln_gamma_mean.to_numpy()
            with np.errstate(over='ignore'):
                gamma_residual = np.exp(mean) - np.exp(reference.code11_ln_gamma_mean.to_numpy())
            count = int(np.isfinite(residual).sum())
            contour_scores.append({'variant': variant, 'system': system, 'component_index': c,
                'primary_name': meta['solid_name'], 'code11_optimizer_warning': status[key],
                'heldout_system': system == HOLDOUT, 'n_total': len(mean), 'n_finite': count,
                'ln_gamma_RMSE': finite_number(np.sqrt(np.mean(residual**2))),
                'gamma_RMSE': finite_number(np.sqrt(np.mean(gamma_residual**2))),
                'old_shared_path_ln_gamma_RMSE': finite_number(np.sqrt(np.mean((reference.gpytorch_ln_gamma_mean-reference.code11_ln_gamma_mean)**2))),
                'gpytorch_optimizer_success': model.gp.parameters_record()['optimizer_success'],
                'posterior_warnings': ' | '.join(str(w.message) for w in caught)})
            nx, nt = reference.x_i.nunique(), reference.T_K.nunique()
            xx = reference.x_i.to_numpy().reshape(nt, nx)
            tt = reference.T_K.to_numpy().reshape(nt, nx)
            surfaces = [(reference.code11_ln_gamma_mean.to_numpy(), reference.code11_ln_gamma_sd.to_numpy()), (mean, sd)]
            limit = max(0.1, max(np.nanmax(np.abs(m)) for m, s in surfaces))
            sdmax = max(0.1, max(np.nanmax(s) for m, s in surfaces))
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True, constrained_layout=True)
            branch = system_obs[system_obs.component_index.eq(c)]
            branch_chosen = chosen[chosen.component_index.eq(c)]
            for col, (m, s) in enumerate(surfaces):
                for row, values, levels, cmap in [(0, m, np.linspace(-limit, limit, 31), 'coolwarm'),
                                                (1, s, np.linspace(0, sdmax, 31), 'viridis')]:
                    ax = axes[row, col]
                    contour = ax.contourf(xx, tt, values.reshape(nt, nx), levels=levels, cmap=cmap)
                    fig.colorbar(contour, ax=ax, label='Mean ln(gamma)' if row == 0 else 'Latent SD ln(gamma)')
                    if row == 0:
                        ax.scatter(branch.x_i, branch.T_K, c=branch.ln_gamma, cmap=cmap,
                            norm=contour.norm, s=22, edgecolors='black', label='Inferred experimental ln(gamma)')
                    if col == 0 or system != HOLDOUT:
                        ax.scatter(branch_chosen.x_i, branch_chosen.T_K, marker='*', s=125,
                            facecolors='none', edgecolors='lime', linewidths=1.5, label='Selected fitting targets')
                    ax.set(xlim=(0.01, 1), ylim=(tt.min(), tt.max()))
                    if row == 1:
                        ax.set_xlabel('Primary component mole fraction x_i')
                    if col == 0:
                        ax.set_ylabel('Temperature / K')
                title = ('Code 11 component GP' + (' [optimizer warning]' if status[key] else '')) if col == 0 else f'Per-primary GP: {variant}'
                axes[0, col].set_title(title)
            axes[0, 0].legend(fontsize=7)
            role = 'HELD-OUT SYSTEM: excluded from GPyTorch fitting and tuning' if system == HOLDOUT else 'Training-system diagnostic; unselected observations shown for comparison'
            fig.suptitle(f'{system}: solid {meta["solid_name"]}\n{role}')
            filename = f'{slug}_component{c}_code11_vs_{variant}.png'
            fig.savefig(directory / filename, dpi=170)
            plt.close(fig)
            paths.append(filename)
            experimental_query = branch[['x_i', 'T_K']].to_numpy(float)
            fitted = adapters[c].model.predict_ln_mean(adapters[c].inputs(experimental_query))
            training_keys = set(chosen[chosen.component_index.eq(c)]['Source Row'].astype(int)) if system != HOLDOUT else set()
            for (_, row), value in zip(branch.iterrows(), fitted):
                gamma_rows.append({'variant': variant, 'system': system, 'component_index': c,
                    'Source Row': row['Source Row'], 'used_for_fitting': int(row['Source Row']) in training_keys,
                    'heldout_system': system == HOLDOUT, 'ln_gamma_inferred': row.ln_gamma,
                    'ln_gamma_predicted': value, 'residual': value-row.ln_gamma})
        _plot_phase_diagram(system, variant, system_obs, points, properties, adapters, {},
            chosen if system != HOLDOUT else chosen.iloc[:0], directory, directory, model_label=f'Per-primary {variant}')
        curve = pd.read_csv(directory / f'{slug}_{variant}_phase_curve.csv')
        code_curve = pd.read_csv(reference_dir / f'{slug}_code11_phase_curve.csv')
        raw = pd.DataFrame(points[system])
        figure, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True, constrained_layout=True)
        for ax, frame, title in zip(axes, (code_curve, curve), ('Code 11 branches', f'Per-primary {variant} branches')):
            for c, column in enumerate([k for k in frame if k.endswith('_solid_branch_SLE_K')]):
                ax.plot(frame.x1, frame[column], '--', color=('tab:blue', 'tab:orange')[c], linewidth=1, label=f'Solid branch {c+1}')
            ax.plot(code_curve.x1, code_curve.smiles_GP_stable_liquidus_K, color='tab:green', linewidth=2, label='Code 11 stable liquidus')
            ax.plot(curve.x1, curve.smiles_GP_stable_liquidus_K, color='tab:purple', linewidth=2, label=f'{variant} stable liquidus')
            ax.scatter(raw.x1, raw.T_K, c='gray', s=25, label='Experimental SLE', zorder=4)
            if system != HOLDOUT:
                ax.scatter(chosen.x1, chosen.T_K, marker='*', s=100, facecolors='none', edgecolors='black', label='Selected training points', zorder=5)
            ax.set(title=title, xlabel='Component 1 mole fraction x1', xlim=(0, 1))
            ax.grid(alpha=0.2)
        axes[0].set_ylabel('SLE temperature / K')
        axes[1].legend(fontsize=8)
        warning_text = 'Code 11 optimizer warning on at least one branch' if any(status[(system, c)] for c in (0, 1)) else ''
        role = 'HELD OUT from GPyTorch fitting and tuning; Code 11 reference uses its selected targets' if system == HOLDOUT else 'Experimental targets per branch unchanged; model structures differ'
        figure.suptitle(f'{system}\n{role}\n{warning_text}')
        filename = f'{slug}_sle_code11_vs_{variant}.png'
        figure.savefig(directory / filename, dpi=180)
        plt.close(figure)
        paths.append(filename)
        links.append((system, paths))
        predicted = np.interp(raw.x1, curve.x1, curve.smiles_GP_stable_liquidus_K)
        code_predicted = np.interp(raw.x1, code_curve.x1, code_curve.smiles_GP_stable_liquidus_K)
        training_rows = set(chosen['Source Row'].astype(int)) if system != HOLDOUT else set()
        for (_, row), value, code_value in zip(raw.iterrows(), predicted, code_predicted):
            phase_rows.append({'variant': variant, 'system': system, 'Source Row': row['Source Row'],
                'x1': row.x1, 'T_measured_K': row.T_K, 'T_predicted_K': value, 'code11_T_predicted_K': code_value,
                'residual_K': value-row.T_K, 'code11_residual_K': code_value-row.T_K,
                'used_for_fitting': int(row['Source Row']) in training_rows, 'heldout_system': system == HOLDOUT})
        coverage.append({'system': system, 'n_total': len(curve),
            'n_finite': int(np.isfinite(curve.smiles_GP_stable_liquidus_K).sum())})
    pd.DataFrame(contour_scores).to_csv(directory / 'contour_metrics.csv', index=False)
    pd.DataFrame(gamma_rows).to_csv(directory / 'experimental_gamma_predictions.csv', index=False)
    pd.DataFrame(phase_rows).to_csv(directory / 'experimental_liquidus_predictions.csv', index=False)
    pd.DataFrame(coverage).to_csv(directory / 'liquidus_coverage.csv', index=False)
    rows = ''.join('<tr><td>'+html.escape(s) + ('<br><strong>Held-out system</strong>' if s == HOLDOUT else '') +
        ('<br><strong>Code 11 optimizer warning</strong>' if any(status[(s,c)] for c in (0,1)) else '') + '</td>'+''.join(
        '<td><a href="'+html.escape(p, quote=True)+'">'+label+'</a></td>' for p, label in zip(paths,
        ('Component 1 contours', 'Component 2 contours', 'SLE comparison')))+'</tr>' for s, paths in links)
    (directory / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Per-primary GP comparison</title>'
        '<style>body{font:16px system-ui;margin:32px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse}</style>'
        f'<h1>{html.escape(variant)}: one GP per primary compound</h1><p>Each GP pools its primary compound across training partners. '
        'Fitted to sparse experimental targets and pure-boundary anchors only. Configurations selected using converged Code 11 '
        'training-system surfaces; surface agreement is a tuning result, not independent validation. '
        'The designated holdout is excluded from both fitting and tuning. Code 11 is a fitted reference, not ground truth. '
        'Experimental and pure-property uncertainties are not propagated. Latent SD includes White, excludes likelihood noise.</p>'
        '<p><a href="candidate_scores.csv">All candidates</a> | <a href="selected_configurations.csv">Selected settings</a> | '
        '<a href="contour_metrics.csv">Contour metrics</a> | <a href="experimental_liquidus_predictions.csv">Liquidus predictions</a></p>'
        '<table><tr><th>Mixture</th><th colspan="2">Contours</th><th>SLE</th></tr>'+rows+'</table>')
    return pd.DataFrame(contour_scores), pd.DataFrame(phase_rows)


def run(stage):
    torch.set_num_threads(1)
    source_manifest = json.loads((stage / 'run_manifest.json').read_text())
    source = Path(source_manifest['source_run'])
    reference_dir = stage / 'code11_vs_gpytorch'
    selected = pd.read_csv(stage / 'training_data.csv')
    selected = selected[selected.component_index.isin((0, 1))].copy()
    selected['primary_key'] = selected.solid_smiles.map(canonical_smiles)
    selected['partner_molar_mass_g_mol'] = selected.partner_smiles.map(partner_molar_mass)
    observed = pd.read_csv(source / 'inferred_activity_coefficients.csv')
    props = pd.read_csv(source / 'selected_pure_properties.csv')
    properties = {s: {int(r.component_index): r._asdict() for r in g.itertuples(index=False)} for s, g in props.groupby('system')}
    assignments = pd.read_csv(source / 'liquidus_branch_assignments.csv')
    points = {s: g[['x1', 'T_K', 'Source Row']].to_dict('records') for s, g in assignments.groupby('mixture')}
    statuses = pd.read_csv(reference_dir / 'code11_fit_status.csv')
    status = {(r.system, int(r.component_index)): bool(r.optimizer_failure_warning) for r in statuses.itertuples(index=False)}
    metadata, references = {}, {}
    for (system, component), frame in selected.groupby(['system', 'component_index']):
        key = (system, int(component))
        metadata[key] = frame.iloc[0].to_dict()
        references[key] = pd.read_csv(reference_dir / f'{_slug(system)}_component{int(component)}_contours.csv')
    training, anchor_record = build_training(selected, properties)
    if training.system.eq(HOLDOUT).any():
        raise ValueError('Holdout leaked into training.')
    output = ROOT / 'data/output' / datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d/primary_gp_code11_tuning_%H%M%S_%f')
    output.mkdir(parents=True)
    training.to_csv(output / 'training_data.csv', index=False)
    selected.to_csv(output / 'source_selected_rows_including_holdout.csv', index=False)
    descriptor_table = selected[['partner_name', 'partner_smiles', 'partner_molar_mass_g_mol']].drop_duplicates()
    descriptor_table.to_csv(output / 'partner_descriptor_values.csv', index=False)
    dump(output / 'run_manifest.json', {'source_stage_run': str(stage), 'source_run': str(source),
        'heldout_system': HOLDOUT, 'selection': source_manifest.get('experimental_selection'),
        'model_grouping': 'One exact GP per canonical primary SMILES; same GP across all partner compounds. Primary identity chooses the GP; it is not a numerical input.',
        'variants': ['xT', 'xT_partner_MW'], 'descriptor': descriptor_record(),
        'inputs': 'Primary mole fraction x_i, temperature K, optionally raw partner molar mass g/mol. Per-primary MinMax scaling fitted on training inputs only. No PCA or path rotation.',
        'targets': 'Original sparse inferred ln(gamma), from source pure-solid equilibrium, constant-Hfus SLE assumption; not direct measurements. No Code 11 pseudo-targets used for fitting.',
        'anchors': anchor_record,
        'anchor_mapping': '100 virtual gamma=1 points per training branch and partner at x_i=1; same input encoding for anchors and branch queries. Partner mass is retained at pure boundary; every training partner gets anchors.',
        'tuning': 'Four predeclared RQ+White candidates, fitting experimental targets by marginal likelihood. Within each primary and variant, choose minimum contour ln(gamma) RMSE on every fourth saved grid point of converged non-holdout Code 11 branches; prefer converged GPyTorch optimizers. No trusted branch: choose training marginal likelihood, explicitly flagged.',
        'candidate_grid': list(CANDIDATES), 'holdout_rule': 'Holdout experimental targets, Code 11 surfaces and phase metrics excluded from model/configuration selection. Evaluate only after each variant is locked. No active learning.',
        'reference': 'Saved Code 11 GPflow component models. Failed-optimizer surfaces excluded from tuning and reported separately. Reference similarity is not experimental accuracy.',
        'uncertainty': 'Latent ln(gamma) posterior SD, White included, likelihood excluded. No new measurement/property uncertainty propagated. Fixed small White is a modeling assumption, not measured noise.',
        'limitations': 'One scalar partner descriptor may collide or be uninformative. Primary sharing and varying property-source estimates can conflict. Holdout partner inputs may be out of scaler range; predictions remain visible.',
        'evaluation': 'Source-selected points unchanged. Training-system contour similarity is tuned; physical SLE errors separately report selected vs unselected points and designated heldout system. Code 11 holdout reference itself used its selected holdout targets.'})
    summaries, physical_summaries = [], []
    for variant in ('xT', 'xT_partner_MW'):
        winners, directory = tune_variant(variant, training, metadata, references, status, output)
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
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Primary GP tuning</title>'
        '<style>body{font:18px system-ui;margin:32px}li{margin:16px}</style><h1>Per-primary GP comparisons to Code 11</h1>'
        '<p>Original one/two-point targets per branch retained; held-out chemical system excluded from fitting and tuning.</p>'
        '<ol><li><a href="xT/index.html">Stage 1: primary-specific GP(x_i,T)</a></li>'
        '<li><a href="xT_partner_MW/index.html">Stage 2: primary-specific GP(x_i,T,partner molar mass)</a></li></ol>'
        '<p><a href="contour_summary.csv">Contour RMSE summary</a> | <a href="liquidus_summary.csv">Experimental liquidus RMSE summary</a> | '
        '<a href="partner_descriptor_values.csv">Descriptor values</a> | <a href="run_manifest.json">Assumptions and provenance</a></p>')
    print(f'COMPLETED: {output}', flush=True)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-run', type=Path, required=True)
    args = parser.parse_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        output = run(args.stage_run)
    dump(output / 'numerical_warnings.json', [{'category': w.category.__name__, 'message': str(w.message)} for w in caught])
