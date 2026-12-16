"""Train and iterate adaptive partner kernels using training-system validation only."""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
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
import gpytorch
from models.partner_sharing_gp import PartnerSharingGP
from models.adaptive_partner_sharing_gp import AdaptivePartnerGP, CONFIGS
from data_processing.run_partner_sharing_study import (
    context, snapshot, Predictor, solve_curve, reference_curve, report,
    write_index, slug, dump, rmse, HOLDOUT)

ORIGINAL = ROOT/'data/output/20261125/partner_sharing_study_154436_600377'
MODEL_SOURCE = ROOT/'models/adaptive_partner_sharing_gp.py'


def fingerprint(spec):
    columns = ['system', 'component_index', 'x_i', 'T_K', 'gamma', 'partner_key',
               'partner_descriptor', 'data_role', 'Source Row']
    payload = spec['frame'][columns].to_csv(index=False)+json.dumps(spec['branches'], sort_keys=True)
    payload += spec['config']+spec['mode']+str(spec['maxiter'])
    payload += hashlib.sha256(MODEL_SOURCE.read_bytes()).hexdigest()
    return hashlib.sha256(payload.encode()).hexdigest()


def construct(spec):
    with gpytorch.settings.min_fixed_noise(double_value=0.):
        if spec['config'] == 'frozen':
            return PartnerSharingGP(spec['frame'], spec['branches'], spec['mode']=='descriptor')
        return AdaptivePartnerGP(spec['frame'], spec['branches'], spec['mode']=='descriptor', spec['config'])


def load_model(spec):
    model = construct(spec)
    record = json.loads((spec['destination']/'model.json').read_text())
    if record['input_fingerprint'] != fingerprint(spec):
        raise ValueError('Saved model fingerprint differs: '+str(spec['destination']))
    saved = torch.load(spec['destination']/'model.pt', map_location='cpu', weights_only=True)
    if not torch.equal(saved['train_x'], model.x) or not torch.equal(saved['train_y'], model.y):
        raise ValueError('Saved training inputs or targets differ')
    model.model.load_state_dict(saved['state_dict'])
    model.fit_record = record['fit']
    for parameter in model.kernel.parameters():
        parameter.requires_grad_(False)
    if isinstance(model, AdaptivePartnerGP):
        model.synchronize_records()
    return model


def fit_task(spec):
    torch.set_num_threads(1)
    destination = spec['destination']
    destination.mkdir(parents=True, exist_ok=True)
    identity = str(destination.relative_to(ROOT))
    started = time.monotonic()
    if (destination/'model.json').exists() and (destination/'model.pt').exists():
        saved = json.loads((destination/'model.json').read_text())
        if saved.get('input_fingerprint') == fingerprint(spec):
            print('REUSED', identity, flush=True)
            return {'destination': identity, 'reused': True}
        raise ValueError('Refusing to replace a checkpoint with a different fingerprint: '+identity)
    print('FITTING', identity, len(spec['frame']), flush=True)
    model = construct(spec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit() if spec['config']=='frozen' else model.fit(maxiter=spec['maxiter'])
    spec['frame'].to_csv(destination/'training_data.csv', index=False)
    temporary = destination/'model.pt.tmp'
    torch.save({'state_dict': model.model.state_dict(), 'train_x': model.x, 'train_y': model.y}, temporary)
    temporary.replace(destination/'model.pt')
    record = model.record()
    record.update(input_fingerprint=fingerprint(spec), runtime_warnings=sorted(set(str(w.message) for w in caught)),
        elapsed_seconds=time.monotonic()-started, configuration=spec['config'])
    dump(destination/'model.json', record)
    print('FITTED', identity, 'rho', model.fit_record.get('rho'), 'seconds', round(record['elapsed_seconds'], 2), flush=True)
    return {'destination': identity, 'reused': False, 'seconds': record['elapsed_seconds']}


def run_tasks(tasks, workers, log_path):
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as executor:
        futures = [executor.submit(fit_task, spec) for spec in tasks]
        for future in as_completed(futures):
            result = future.result()
            with log_path.open('a') as handle:
                handle.write(json.dumps(result)+'\n')


def branch_records(ctx, frame):
    branches = {}
    for (system, component), group in frame.groupby(['system', 'component_index']):
        key = group.partner_key.iloc[0]
        if key in branches:
            raise ValueError('Duplicate primary/partner task')
        branches[key] = ctx['records'][(system, int(component))]
    return branches


def spec_for(ctx, primary, frame, mode, config, destination, maxiter):
    if frame.system.eq(HOLDOUT).any():
        raise ValueError('Designated held-out system in training')
    return dict(primary=primary, frame=frame.copy(), branches=branch_records(ctx, frame),
                mode=mode, config=config, destination=destination, maxiter=maxiter)


def select_validation_systems(ctx):
    identities = ctx['training'][['system', 'primary_key', 'partner_key']].drop_duplicates()
    counts = identities.groupby('primary_key').partner_key.nunique().to_dict()
    candidates = {system: set(group.primary_key) for system, group in identities.groupby('system')
                  if len(set(group.primary_key))==2 and all(counts[key]>=3 for key in group.primary_key)}
    selected, covered = [], set()
    for _ in range(3):
        if not candidates:
            break
        # Deterministic chemical-identity coverage; no temperatures, targets,
        # contour values, or validation errors enter this choice.
        order = sorted(candidates, key=lambda system: (
            -(5*len(candidates[system]-covered)+sum(math.log(counts[key]) for key in candidates[system])),
            system))
        system = order[0]
        selected.append(system)
        covered |= candidates.pop(system)
    return selected


def draw_validation(ctx, system, curve, path, title):
    teacher = reference_curve(ctx, system)
    chosen = ctx['chosen'][ctx['chosen'].system.eq(system)].drop_duplicates('Source Row')
    fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
    ax.plot(teacher.x1, teacher.stable_liquidus_K, c='black', lw=2, label='Code 11 local fit (uses validation targets)')
    ax.plot(curve.x1, curve.stable_liquidus_K, c='tab:blue', ls='--', lw=2, label='Prediction with entire mixture excluded')
    ax.scatter(chosen.x1, chosen.T_K, facecolors='none', edgecolors='red', marker='s', s=65,
               label='Original selected points, used only for inner validation')
    ax.set(title=system+'\n'+title, xlabel='Original component-1 mole fraction x1', ylabel='Liquidus temperature / K', xlim=(0, 1))
    ax.legend(fontsize=7)
    ax.grid(alpha=.2)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def validate(root, contexts, systems, workers, maxiter):
    directory = root/'01_inner_validation'
    configurations = ['frozen']+list(CONFIGS)
    tasks, cases = [], []
    for points, ctx in contexts.items():
        for mode in ('identity', 'descriptor'):
            for config in configurations:
                for fold, system in enumerate(systems, 1):
                    case = directory/('points_'+str(points))/mode/config/('fold_'+str(fold))
                    primaries = sorted({ctx['metadata'][(system, component)]['primary_key'] for component in (0, 1)})
                    specs = []
                    for primary in primaries:
                        frame = ctx['training'][ctx['training'].primary_key.eq(primary)&ctx['training'].system.ne(system)]
                        name = frame.solid_name.iloc[0]
                        spec = spec_for(ctx, primary, frame, mode, config, case/'models'/slug(name), maxiter)
                        specs.append(spec)
                        tasks.append(spec)
                    cases.append((points, mode, config, fold, system, case, specs))
    run_tasks(tasks, workers, root/'fit_progress.jsonl')
    rows, links = [], []
    for points, mode, config, fold, system, case, specs in cases:
        ctx = contexts[points]
        models = {spec['primary']: load_model(spec) for spec in specs}
        inner = ctx.copy()
        selected = ctx['chosen'][ctx['chosen'].system.eq(system)].drop_duplicates('Source Row')
        inner['raw'] = {system: selected[['x1', 'T_K', 'Source Row']]}
        print('VALIDATING', points, mode, config, system, flush=True)
        curve = solve_curve(inner, system, Predictor(inner, models))
        curve.to_csv(case/'validation_phase_curve.csv', index=False)
        for _, point in selected.iterrows():
            prediction = float(np.interp(point.x1, curve.x1, curve.stable_liquidus_K))
            rows.append({'points_per_branch': points, 'mode': mode, 'configuration': config,
                'family': 'frozen' if config=='frozen' else CONFIGS[config]['family'], 'fold': fold,
                'validation_system': system, 'Source Row': int(point['Source Row']), 'x1': point.x1,
                'T_observed_K': point.T_K, 'predicted_liquidus_K': prediction,
                'error_K': prediction-point.T_K, 'n_training_primaries': len(models)})
        draw_validation(ctx, system, curve, case/'validation_sle.png', str(points)+' point(s)/branch; '+mode+'; '+config)
        links.append((str(points)+'pt '+mode+' '+config+' '+system, str((case/'validation_sle.png').relative_to(directory))))
        pd.DataFrame(rows).to_csv(directory/'validation_predictions.csv', index=False)
    scores = []
    predictions = pd.DataFrame(rows)
    for keys, group in predictions.groupby(['points_per_branch', 'mode', 'configuration', 'family']):
        points, mode, config, family = keys
        errors = group.error_K.to_numpy()
        scores.append({'points_per_branch': points, 'mode': mode, 'configuration': config, 'family': family,
            'n_total': len(errors), 'n_finite': int(np.isfinite(errors).sum()),
            'liquidus_RMSE_K': rmse(errors), 'liquidus_MAE_K': float(np.mean(np.abs(errors)))})
    scores = pd.DataFrame(scores)
    scores.to_csv(directory/'validation_scores.csv', index=False)
    selections = {}
    def order(row):
        return (int(row.n_total-row.n_finite), row.liquidus_RMSE_K if np.isfinite(row.liquidus_RMSE_K) else np.inf, row.configuration)
    for (points, mode), group in scores.groupby(['points_per_branch', 'mode']):
        chosen = {}
        for family in ('shared', 'joint'):
            eligible = group[group.family.eq(family)]
            winner = sorted(eligible.itertuples(index=False), key=order)[0]
            chosen[family] = winner.configuration
        overall = sorted(group.itertuples(index=False), key=order)[0]
        chosen['overall'] = overall.configuration
        selections[str(points)+'_'+mode] = chosen
    dump(root/'selection_locked_before_final_evaluation.json', {
        'criterion': 'Fewest missing predictions, then RMSE of implicit liquidus on original sparse selected points in 3 excluded training mixtures',
        'designated_holdout_used': False, 'unselected_observation_targets_used': False,
        'validation_systems': systems, 'choices': selections})
    write_index(directory/'index.html', 'Inner training-system validation',
        'Three entire training mixtures excluded in turn. Only their originally selected one/two points per branch score configurations. No designated holdout or unselected observation targets enter selection.',
        [('Validation scores', 'validation_scores.csv'), ('Individual validation predictions', 'validation_predictions.csv')]+links,
        scores.to_html(index=False, float_format=lambda value: format(value, '.5g')))
    return selections


def report_task(payload):
    torch.set_num_threads(1)
    points, mode, family, config, destination, specs, assumptions = payload
    if (destination/'COMPLETED.json').exists():
        print('REUSED complete report', destination, flush=True)
        return str(destination)
    ctx = context(points)
    snapshot(ctx, destination)
    dump(destination.parent/'assumptions.json', assumptions)
    dump(destination/'selected_configuration.json', {'configuration': config, 'family': family,
        'selected_using': 'Inner training-system validation only'})
    models = {spec['primary']: load_model(spec) for spec in specs}
    label = ('Learned shared kernel' if family=='shared' else 'Regularized joint kernels')+' ('+mode+')'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        report(ctx, destination, Predictor(ctx, models), label, 1, resume=True)
    dump(destination/'runtime_warnings.json', sorted(set(str(w.message) for w in caught)))
    dump(destination/'COMPLETED.json', {'points_per_branch': points, 'mode': mode,
        'family': family, 'configuration': config})
    print('REPORT COMPLETED', destination, flush=True)
    return str(destination)


def full_reports(root, contexts, selections, workers, maxiter, assumptions):
    tasks, payloads = [], []
    for points, ctx in contexts.items():
        for mode in ('identity', 'descriptor'):
            for family, folder in [('shared', '02_learned_shared_kernel'), ('joint', '03_regularized_joint_kernels')]:
                config = selections[str(points)+'_'+mode][family]
                destination = root/folder/('points_'+str(points))/mode
                specs = []
                for primary, frame in ctx['training'].groupby('primary_key'):
                    spec = spec_for(ctx, primary, frame, mode, config,
                        destination/'models'/slug(frame.solid_name.iloc[0]), maxiter)
                    specs.append(spec)
                    tasks.append(spec)
                payloads.append((points, mode, family, config, destination, specs, assumptions))
    run_tasks(tasks, workers, root/'fit_progress.jsonl')
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(report_task, payload) for payload in payloads]):
            print('FINISHED', future.result(), flush=True)


def compare_phase(ctx, system, curves, path, title):
    teacher = reference_curve(ctx, system)
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    ax.plot(teacher.x1, teacher.stable_liquidus_K, c='black', lw=2.5, label='Code 11 local reference')
    colors = ['tab:gray', 'tab:purple', 'tab:blue', 'tab:orange']
    for index, (name, curve) in enumerate(curves.items()):
        if not np.isfinite(curve.stable_liquidus_K).any():
            ax.plot([], [], marker='x', ls='none', c=colors[index], label=name+' unavailable')
            continue
        ax.plot(curve.x1, curve.stable_liquidus_K, c=colors[index], ls=[':', '--', '-.', '-'][index],
                lw=1.8, label=name)
    raw = ctx['raw'][system]
    ax.scatter(raw.x1, raw.T_K, s=20, c='gray', label='Observed SLE', zorder=5)
    if system != HOLDOUT:
        chosen = ctx['chosen'][ctx['chosen'].system.eq(system)]
        ax.scatter(chosen.x1, chosen.T_K, marker='*', s=105, facecolors='none', edgecolors='black',
                   label='Original selected fitting points', zorder=6)
    ax.set(title=system+'\n'+title, xlabel='Original component-1 mole fraction x1',
           ylabel='Liquidus temperature / K', xlim=(0, 1))
    if system == HOLDOUT:
        ax.text(.01, .02, 'Code 11 used local targets; adaptive models excluded this mixture.',
                transform=ax.transAxes, fontsize=8)
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def evaluate_new(root, contexts, selections):
    directory = root/'04_evaluation'
    directory.mkdir(exist_ok=True)
    summary, contour_summary, all_predictions, parameter_rows = [], [], [], []
    for points, ctx in contexts.items():
        for mode in ('identity', 'descriptor'):
            target = directory/('points_'+str(points))/mode
            target.mkdir(parents=True, exist_ok=True)
            original_mode = '02_partner_identity_sharing' if mode=='identity' else '03_descriptor_sharing'
            sources = {
                'Independent': ORIGINAL/'01_independent_xt'/('points_'+str(points)),
                'Frozen sharing': ORIGINAL/original_mode/('points_'+str(points)),
                'Learned shared': root/'02_learned_shared_kernel'/('points_'+str(points))/mode,
                'Regularized joint': root/'03_regularized_joint_kernels'/('points_'+str(points))/mode,
            }
            labels = list(sources)
            frames = []
            for name, source in sources.items():
                frame = pd.read_csv(source/'experimental_liquidus_predictions.csv')
                frame['iteration'], frame['mode'] = name, mode
                frames.append(frame)
                for (heldout, fitted), group in frame.groupby(['heldout_system', 'used_for_fitting']):
                    error = group.implicit_error_K.to_numpy()
                    summary.append({'points_per_branch': points, 'mode': mode, 'iteration': name,
                        'heldout_system': heldout, 'used_for_fitting': fitted, 'n_total': len(group),
                        'n_finite': int(np.isfinite(error).sum()), 'implicit_liquidus_RMSE_K': rmse(error),
                        'MAE_K': float(np.mean(np.abs(error))), 'code11_implicit_RMSE_K': rmse(group.code11_implicit_error_K)})
                contour = pd.read_csv(source/'contour_metrics.csv')
                for keys, group in contour.groupby(['heldout_system', 'code11_optimizer_warning', 'numerically_fragile_reference']):
                    contour_summary.append({'points_per_branch': points, 'mode': mode, 'iteration': name,
                        'heldout_system': keys[0], 'code11_optimizer_warning': keys[1],
                        'numerically_fragile_reference': keys[2], 'n_branches': len(group),
                        'ln_gamma_RMSE': rmse(group.ln_gamma_RMSE)})
            combined = pd.concat(frames, ignore_index=True)
            combined.to_csv(target/'all_predictions.csv', index=False)
            all_predictions.append(combined)
            links = []
            for system in sorted({key[0] for key in ctx['metadata']}):
                curves = {name: pd.read_csv(source/'plots'/(slug(system)+'_phase_curve.csv'))
                          for name, source in sources.items()}
                file = slug(system)+'_iterations_sle.png'
                compare_phase(ctx, system, curves, target/file, str(points)+' point(s)/branch; '+mode)
                links.append((system, file))
            for family, folder in [('shared', '02_learned_shared_kernel'), ('joint', '03_regularized_joint_kernels')]:
                model_dir = root/folder/('points_'+str(points))/mode/'models'
                for path in model_dir.glob('*/model.json'):
                    record = json.loads(path.read_text())
                    fit = record['fit']
                    parameter_rows.append({'points_per_branch': points, 'mode': mode, 'family': family,
                        'configuration': record['configuration'], 'primary': path.parent.name,
                        'rho': fit.get('rho'), 'shared_x_lengthscale': fit.get('shared_lengthscales', [np.nan, np.nan])[0],
                        'shared_T_lengthscale': fit.get('shared_lengthscales', [np.nan, np.nan])[1],
                        'shared_alpha': fit.get('shared_alpha'), 'status': fit.get('status'),
                        'optimizer_success': fit.get('any_optimizer_success'),
                        'rho_at_upper_bound': fit.get('rho', 0)>=.5-1e-6,
                        'max_abs_private_log_change': max((abs(value) for changes in fit.get('private_log_changes', []) for value in changes.values()), default=0.)})
            subset = pd.DataFrame(summary)
            subset = subset[subset.points_per_branch.eq(points)&subset['mode'].eq(mode)]
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout='constrained')
            for ax, heldout, fitted, title in zip(axes, [False, False, True], [True, False, False],
                    ['Selected compositions', 'Unselected compositions', 'Designated held-out mixture']):
                group = subset[subset.heldout_system.eq(heldout)&subset.used_for_fitting.eq(fitted)].set_index('iteration').reindex(labels)
                ax.bar(range(4), group.implicit_liquidus_RMSE_K, color=['gray', 'tab:purple', 'tab:blue', 'tab:orange'])
                ax.set_xticks(range(4), ['Independent', 'Frozen', 'Shared free', 'Joint prior'], rotation=20)
                ax.set(title=title, ylabel='Implicit liquidus RMSE / K')
                ax.axhline(group.code11_implicit_RMSE_K.dropna().iloc[0], c='black', ls='--', label='Code 11 local reference')
                ax.legend(fontsize=7)
                for index, value in enumerate(group.implicit_liquidus_RMSE_K):
                    if not np.isfinite(value):
                        ax.text(index, .02, 'Unavailable', transform=ax.get_xaxis_transform(), rotation=90, ha='center', fontsize=7)
            fig.suptitle(str(points)+' point(s)/branch; '+mode+'; configurations locked by inner validation')
            fig.savefig(target/'rmse_overview.png', dpi=145)
            plt.close(fig)
            write_index(target/'index.html', 'Iteration comparison: '+str(points)+' point(s), '+mode,
                'All configurations were locked before this evaluation. Code 11 contours are references, not off-path ground truth. Missing predictions remain explicit.',
                [('RMSE overview', 'rmse_overview.png'), ('All point predictions', 'all_predictions.csv')]+links)
    summary = pd.DataFrame(summary)
    summary.to_csv(directory/'liquidus_summary.csv', index=False)
    pd.DataFrame(contour_summary).to_csv(directory/'contour_summary.csv', index=False)
    pd.DataFrame(parameter_rows).to_csv(directory/'learned_parameters.csv', index=False)
    predictions = pd.concat(all_predictions, ignore_index=True)
    strata = []
    for keys, group in predictions.groupby(['points_per_branch', 'mode', 'iteration', 'heldout_system', 'used_for_fitting', 'code11_optimizer_warning', 'numerically_fragile_reference']):
        strata.append(dict(zip(['points_per_branch', 'mode', 'iteration', 'heldout_system', 'used_for_fitting', 'code11_optimizer_warning', 'numerically_fragile_reference'], keys),
                          n_total=len(group), n_finite=int(np.isfinite(group.implicit_error_K).sum()),
                          liquidus_RMSE_K=rmse(group.implicit_error_K)))
    pd.DataFrame(strata).to_csv(directory/'liquidus_by_reference_reliability.csv', index=False)
    write_index(directory/'index.html', 'Locked-model liquidus evaluation',
        'Unselected compositions and the designated held-out chemical system are evaluation only. Existing pure-property provenance and previously inspected holdout limitations remain unchanged.',
        [(str(points)+' point(s), '+mode, 'points_'+str(points)+'/'+mode+'/index.html')
         for points in (1, 2) for mode in ('identity', 'descriptor')]+[
             ('Liquidus summary', 'liquidus_summary.csv'), ('Contour summary', 'contour_summary.csv'),
             ('Learned parameters', 'learned_parameters.csv'), ('Errors by reference reliability', 'liquidus_by_reference_reliability.csv')],
        summary.to_html(index=False, float_format=lambda value: format(value, '.5g')))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--maxiter', type=int, default=90)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.output or ROOT/'data/output/20261130'/('adaptive_partner_kernels_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True, exist_ok=args.resume)
    print('OUTPUT', root, flush=True)
    contexts = {points: context(points) for points in (1, 2)}
    systems = select_validation_systems(contexts[1])
    assumptions = {
        'date': '2026-11-30', 'recommendation': 1, 'scope': 'Learn shared x,T geometry; then private kernels under benchmark-centered priors',
        'original_study': str(ORIGINAL.relative_to(ROOT)), 'points_per_branch': [1, 2],
        'configurations': CONFIGS, 'validation_systems': systems, 'workers': args.workers, 'maxiter_per_start': args.maxiter,
        'validation_choice': 'Greedy primary-identity coverage weighted by training partner counts; deterministic, no target values used',
        'validation_targets': 'Only originally selected points in each excluded training mixture; no unselected targets and no designated holdout',
        'no_validation_kernel_leakage': 'Excluded-mixture private kernels and anchors absent; remaining private centers were independently fitted within their own mixtures',
        'unchanged': 'Zero ln(gamma) mean, both x_i and T, canonical primary grouping, partner identity or SAME calculated-refractivity descriptor, 100 anchors/branch with original T span, noise/White values, rho bounds [0,0.5]',
        'shared_prior': 'Weak log(lengthscale) Normal(0,2), log(RQ alpha) Normal(0,3), independent of held-out targets',
        'joint_prior': 'Empirical regularization: log variance/lengthscale/alpha Normal(log independent benchmark value,0.5), bounds +/-1.5 in log space',
        'fitting': 'Float64 regularized marginal likelihood, two predetermined starts plus exact independent statistical limit',
        'selection': 'Choose best shared and best joint configuration by inner-validation missing-count then implicit-liquidus RMSE. Overall winner may remain frozen. Lock before final evaluation.',
        'science': 'Same pure-solid-equilibrium, constant-Hfus, no-Cp-correction SLE-inferred ln(gamma) targets. These are not direct measurements.',
        'uncertainty': 'Conditional latent GP SD; property/measurement uncertainty and hyperparameter uncertainty not newly propagated',
        'limitations': 'Only 3 inner mixtures validate model settings. Some source pure properties use observed branches; existing designated holdout was previously inspected and is not pristine.',
        'prior_panels': 'Unconditioned and anchor-only panels use final fitted hyperparameters to isolate conditioning; not pre-learning priors.',
        'tests': 'Research fitting and evaluation requested by user; no unit-test suite added or run',
    }
    dump(root/'run_manifest.json', assumptions)
    import importlib.metadata as package_metadata
    dump(root/'software_versions.json', {'python': sys.version,
        **{package: package_metadata.version(package) for package in
           ['torch', 'gpytorch', 'scipy', 'numpy', 'pandas', 'matplotlib', 'rdkit', 'scikit-learn']}})
    for points, ctx in contexts.items():
        destination = root/'00_preserved_benchmarks'/('points_'+str(points))
        snapshot(ctx, destination)
        for name, source in [('independent', '01_independent_xt'), ('identity_frozen', '02_partner_identity_sharing'), ('descriptor_frozen', '03_descriptor_sharing')]:
            old = ORIGINAL/source/('points_'+str(points))
            out = destination/name
            out.mkdir(exist_ok=True)
            for file in ['contour_metrics.csv', 'phase_metrics.csv', 'experimental_liquidus_predictions.csv']:
                shutil.copy2(old/file, out/file)
            write_index(out/'index.html', 'Preserved '+name+' benchmark',
                'Original predictions and source benchmark reports retained unchanged.',
                [('Original complete plots and report', os.path.relpath(old/'index.html', out).replace(os.sep, '/')),
                 ('Point predictions', 'experimental_liquidus_predictions.csv')])
    write_index(root/'00_preserved_benchmarks/index.html', 'Preserved reference benchmarks',
        'Code 11 and the original independent/frozen sharing results remain unchanged.',
        [(str(points)+' point(s), '+mode, 'points_'+str(points)+'/'+mode+'/index.html')
         for points in (1, 2) for mode in ['independent', 'identity_frozen', 'descriptor_frozen']])
    for name in ['01_inner_validation', '02_learned_shared_kernel', '03_regularized_joint_kernels', '04_evaluation']:
        (root/name).mkdir(exist_ok=True)
    write_index(root/'index.html', 'Adaptive partner-kernel experiment: running',
        'Recommendation 1 only. Preserves the original Code 11 and independent benchmarks. Completed reports appear as the run progresses.',
        [('Preserved benchmarks', '00_preserved_benchmarks/index.html'), ('Training-system validation', '01_inner_validation/index.html'), ('Settings', 'run_manifest.json')])
    selection_file = root/'selection_locked_before_final_evaluation.json'
    if args.resume and selection_file.exists():
        selections = json.loads(selection_file.read_text())['choices']
        print('REUSED locked selection', selections, flush=True)
    else:
        selections = validate(root, contexts, systems, args.workers, args.maxiter)
    full_reports(root, contexts, selections, args.workers, args.maxiter, assumptions)
    summary = evaluate_new(root, contexts, selections)
    for folder in ['02_learned_shared_kernel', '03_regularized_joint_kernels']:
        write_index(root/folder/'index.html', folder.replace('_', ' '),
            'Best configuration within this model family, chosen using training-system validation only.',
            [(str(points)+' point(s), '+mode, 'points_'+str(points)+'/'+mode+'/index.html')
             for points in (1, 2) for mode in ('identity', 'descriptor')])
    code_dir = root/'source_snapshot'
    files = ['models/adaptive_partner_sharing_gp.py', 'models/partner_sharing_gp.py',
             'data_processing/iterate_partner_kernel_learning.py', 'data_processing/run_partner_sharing_study.py',
             'models/code11_branch_gp.py', 'models/abranches_sle_torch.py', 'encoders/partner_refractivity.py',
             'models/ADAPTIVE_PARTNER_KERNELS.md', 'data_processing/summarize_adaptive_kernel_run.py']
    hashes = []
    for relative in files:
        target = code_dir/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
        hashes.append({'file': relative, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    pd.DataFrame(hashes).to_csv(code_dir/'source_hashes.csv', index=False)
    write_index(root/'index.html', 'Learnable shared and regularized private GP kernels',
        'Completed recommendation-1 iterations. One/two points per liquidus branch, original anchors and descriptors retained. Model settings selected within training mixtures before final held-out evaluation.',
        [('Preserved benchmarks', '00_preserved_benchmarks/index.html'), ('Inner training-system validation', '01_inner_validation/index.html'),
         ('Iteration 1: learned shared geometry', '02_learned_shared_kernel/index.html'),
         ('Iteration 2: regularized joint kernels', '03_regularized_joint_kernels/index.html'),
         ('Liquidus evaluation and comparison plots', '04_evaluation/index.html'),
         ('Locked configuration choices', 'selection_locked_before_final_evaluation.json'),
         ('Assumptions and provenance', 'run_manifest.json'), ('Software versions', 'software_versions.json'),
         ('Model documentation', 'source_snapshot/models/ADAPTIVE_PARTNER_KERNELS.md')],
        summary.to_html(index=False, float_format=lambda value: format(value, '.5g')))
    from data_processing.summarize_adaptive_kernel_run import summarize
    summarize(root)
    dump(root/'COMPLETED.json', {'recommendation': 1, 'points_per_branch': [1, 2], 'modes': ['identity', 'descriptor'],
        'validation_systems': systems, 'new_reporting_cases': 8})
    print(summary.to_string(index=False), flush=True)
    print('COMPLETED', root, flush=True)


if __name__ == '__main__':
    main()
