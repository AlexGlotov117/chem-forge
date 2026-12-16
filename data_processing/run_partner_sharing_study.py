"""Run the four-stage partner-sharing study without changing source data."""
import argparse
import hashlib
import html
import json
import re
import shutil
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
import gpytorch
from rdkit import Chem
from encoders.partner_refractivity import partner_refractivity, descriptor_record
from models.code11_branch_gp import Code11BranchGP
from models.partner_sharing_gp import PartnerSharingGP

HOLDOUT = 'tetramethylammonium chloride + tetrapropylammonium chloride'
R = 8.31446261815324
SOURCES = {
    1: ('sle_gp_stages_073838_300372', 'code11_xt_reproduction_121955_996088'),
    2: ('sle_gp_stages_073903_404443', 'code11_xt_reproduction_121854_285300'),
}
STAGES = ['01_independent_xt', '02_partner_identity_sharing', '03_descriptor_sharing', '04_liquidus_evaluation']


def slug(value):
    return re.sub(r'[^a-z0-9]+', '_', str(value).lower()).strip('_')


def canonical(value):
    molecule = Chem.MolFromSmiles(str(value))
    if molecule is None:
        raise ValueError(f'Invalid SMILES: {value!r}')
    return Chem.MolToSmiles(molecule, canonical=True)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def rmse(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values**2))) if len(values) and np.isfinite(values).all() else np.nan


def write_index(path, title, intro, entries, extra=''):
    rows = ''.join('<li><a href="'+html.escape(link)+'">'+html.escape(label)+'</a></li>' for label, link in entries)
    path.write_text('<!doctype html><meta charset="utf-8"><title>'+html.escape(title)+'</title>'
        '<style>body{font:16px system-ui;max-width:1250px;margin:30px auto;padding:0 20px}li{margin:10px 0}'
        'table{border-collapse:collapse;font-size:13px}td,th{padding:6px;border:1px solid #bbb}img{max-width:100%}</style>'
        '<h1>'+html.escape(title)+'</h1><p>'+html.escape(intro)+'</p><ul>'+rows+'</ul>'+extra, encoding='utf-8')


def context(points):
    stage_name, strict_name = SOURCES[points]
    stage = ROOT/'data/output/20261125'/stage_name
    strict = ROOT/'data/output/20261125'/strict_name
    source_record = Path(json.loads((stage/'run_manifest.json').read_text())['source_run'])
    source = ROOT/'data/output'/source_record.parent.name/source_record.name
    reference = stage/'code11_vs_gpytorch'
    chosen = pd.read_csv(stage/'training_data.csv', float_precision='round_trip')
    chosen = chosen[chosen.component_index.isin([0, 1])].copy()
    chosen['primary_key'] = chosen.solid_smiles.map(canonical)
    chosen['partner_key'] = chosen.partner_smiles.map(canonical)
    chosen['partner_descriptor'] = chosen.partner_smiles.map(partner_refractivity)
    metadata = {(s, int(c)): g.iloc[0].to_dict() for (s, c), g in chosen.groupby(['system', 'component_index'])}
    training = pd.read_csv(reference/'code11_training_data.csv', float_precision='round_trip')
    for column in ['solid_name', 'partner_name', 'solid_smiles', 'partner_smiles', 'primary_key', 'partner_key', 'partner_descriptor']:
        training[column] = [metadata[(s, int(c))][column] for s, c in zip(training.system, training.component_index)]
    training['x_i'] = np.where(training.component_index.eq(0), training.x1, 1-training.x1)
    training['ln_gamma'] = np.log(training.gamma)
    training = training[training.system.ne(HOLDOUT)].copy()
    old_metrics = pd.read_csv(strict/'strict_contour_metrics.csv')
    flags = {(r.system, int(r.component_index)): {
        'code11_optimizer_warning': bool(r.code11_optimizer_warning),
        'numerically_fragile_reference': bool(r.numerically_fragile_reference),
        'reference_condition_number': float(r.condition_number)}
        for r in old_metrics[old_metrics['mode'].eq('parameter_transfer')].itertuples(index=False)}
    local, records = {}, {}
    reference_training = pd.read_csv(reference/'code11_training_data.csv', float_precision='round_trip')
    for key, meta in metadata.items():
        s, c = key
        if s == HOLDOUT:
            continue
        stem = slug(s)+'_component'+str(c)
        record = json.loads((strict/'independent_fits'/(stem+'_parameters.json')).read_text())
        frame = reference_training[reference_training.system.eq(s)&reference_training.component_index.eq(c)]
        model = Code11BranchGP.from_fitted_record(frame, record)
        with torch.no_grad():
            x = model.model.train_inputs[0]
            cov = model.model.rq(x).to_dense()+(model.model.white.variance+model.model.likelihood.noise)*torch.eye(len(x), dtype=torch.float64)
            record['independent_condition_number'] = float(torch.linalg.cond(cov))
        local[key], records[key] = model, record
    props = pd.read_csv(source/'selected_pure_properties.csv')
    properties = {(r.system, int(r.component_index)): r._asdict() for r in props.itertuples(index=False)}
    observed = pd.read_csv(source/'inferred_activity_coefficients.csv', float_precision='round_trip')
    raw = pd.read_csv(source/'liquidus_branch_assignments.csv')
    raw = {s: g[['x1', 'T_K', 'Source Row']].drop_duplicates('Source Row') for s, g in raw.groupby('mixture')}
    return dict(points=points, stage=stage, strict=strict, source=source, reference=reference,
        chosen=chosen, metadata=metadata, training=training, flags=flags,
        local=local, records=records, properties=properties, observed=observed, raw=raw)


def snapshot(ctx, destination):
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    ref = destination/'code11_benchmark'
    ref.mkdir(exist_ok=True)
    for path in sorted(ctx['reference'].iterdir()):
        if path.suffix in ('.csv', '.json'):
            shutil.copy2(path, ref/path.name)
            copied.append({'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'source': str(path.relative_to(ROOT))})
    pd.DataFrame(copied).to_csv(ref/'source_hashes.csv', index=False)
    ctx['training'].to_csv(destination/'training_data.csv', index=False)
    ctx['chosen'].to_csv(destination/'original_selected_rows_including_excluded_holdout.csv', index=False)
    ctx['chosen'][['partner_name', 'partner_smiles', 'partner_key', 'partner_descriptor']].drop_duplicates().to_csv(destination/'partner_descriptor_values.csv', index=False)
    shutil.copy2(ctx['source']/'selected_pure_properties.csv', destination/'selected_pure_properties.csv')
    dump(destination/'provenance.json', {
        'source_stage': str(ctx['stage'].relative_to(ROOT)),
        'strict_independent_benchmark': str(ctx['strict'].relative_to(ROOT)),
        'observations': str((ctx['source']/'inferred_activity_coefficients.csv').relative_to(ROOT)),
        'points_per_liquidus_branch': ctx['points'], 'heldout_system': HOLDOUT,
        'training_rule': 'Exact Code 11 sparse targets and 100 temperature-spanning anchors per training branch; no heldout-system rows',
        'composition': 'Primary fraction x_i for every partner; x1 means original component-1 fraction in phase diagrams',
        'units': {'temperature': 'K', 'Hfus': 'J/mol', 'ln_gamma': 'dimensionless'},
    })


def fit_shared(ctx, destination, descriptor_mode, resume=False):
    models, fits = {}, []
    model_dir = destination/'models'
    model_dir.mkdir(exist_ok=True)
    groups = list(ctx['training'].groupby('primary_key'))
    groups.sort(key=lambda item: (any(ctx['flags'][(s, int(c))]['code11_optimizer_warning']
        for s, c in item[1][['system', 'component_index']].drop_duplicates().itertuples(index=False, name=None)), item[1].solid_name.iloc[0]))
    for primary, frame in groups:
        name = frame.solid_name.iloc[0]
        print('FIT', destination.parent.name, ctx['points'], name, len(frame), flush=True)
        branches = {}
        for (system, component), group in frame.groupby(['system', 'component_index']):
            partner = group.partner_key.iloc[0]
            if partner in branches:
                raise ValueError('Multiple local kernels for one primary/partner task')
            branches[partner] = ctx['records'][(system, int(component))]
        model = PartnerSharingGP(frame, branches, descriptor_mode)
        state_path = model_dir/(slug(name)+'.pt')
        record_path = model_dir/(slug(name)+'.json')
        if resume and state_path.exists() and record_path.exists():
            checkpoint = torch.load(state_path, map_location='cpu', weights_only=True)
            if not torch.equal(checkpoint['train_x'], model.x) or not torch.equal(checkpoint['train_y'], model.y):
                raise ValueError('Saved checkpoint training inputs/targets differ; refusing silent reuse')
            model.model.load_state_dict(checkpoint['state_dict'])
            model.fit_record = json.loads(record_path.read_text())['fit']
            model.kernel.rho.requires_grad_(False)
            model.kernel.log_descriptor_scale.requires_grad_(False)
            print('REUSED checkpoint', name, flush=True)
        else:
            model.fit()
        models[primary] = model
        dump(model_dir/(slug(name)+'.json'), model.record())
        torch.save({'state_dict': model.model.state_dict(), 'train_x': model.x, 'train_y': model.y},
                   model_dir/(slug(name)+'.pt'))
        fits.append({'primary_name': name, 'n_training_partners': len(branches),
                     'n_experimental': int(frame.data_role.ne('virtual_pure_endpoint').sum()),
                     'n_anchors': int(frame.data_role.eq('virtual_pure_endpoint').sum()), **model.fit_record})
        pd.DataFrame(fits).to_csv(destination/'sharing_fit_summary.csv', index=False)
    return models


class Predictor:
    def __init__(self, ctx, models=None):
        self.ctx, self.models = ctx, models
        self.anchor_models = {}

    def predict(self, key, values, variance=False, mode='full'):
        meta = self.ctx['metadata'][key]
        if self.models is not None:
            model = self.models[meta['primary_key']]
            return model.predict_ln(values, meta['partner_key'], meta['partner_descriptor'], variance, mode)
        if key not in self.ctx['local']:
            return None, None
        model = self.ctx['local'][key]
        if mode == 'prior':
            state = self.ctx['records'][key]
            return np.zeros(len(values)), np.full(len(values), np.sqrt(state['variance']+state['white_variance'])) if variance else None
        if mode == 'anchors':
            if key not in self.anchor_models:
                anchors = model.training[model.training.data_role.eq('virtual_pure_endpoint')]
                self.anchor_models[key] = Code11BranchGP.from_fitted_record(anchors, self.ctx['records'][key])
            model = self.anchor_models[key]
        values = np.asarray(values, dtype=float).copy()
        if key[1] == 1:
            values[:, 0] = 1-values[:, 0]
        return model.predict_ln(values, variance=variance)


def solve_curve(ctx, system, predictor):
    x1 = np.linspace(0, 1, 101)
    raw = ctx['raw'][system]
    maximum = max(600., max(ctx['properties'][(system, c)]['Tm_K'] for c in (0, 1))+100., raw.T_K.max()+50.)
    temperatures = np.linspace(100., maximum, 501)
    result = pd.DataFrame({'x1': x1})
    for component in (0, 1):
        prop = ctx['properties'][(system, component)]
        tm, hfus = float(prop['Tm_K']), float(prop['Hfus_J_per_mol'])
        xi = x1[1:-1] if component == 0 else 1-x1[1:-1]
        query = np.column_stack((np.repeat(xi, len(temperatures)), np.tile(temperatures, len(xi))))
        mean, _ = predictor.predict((system, component), query)
        if mean is None:
            result['branch_'+str(component)+'_K'] = np.nan
            continue
        residual = mean.reshape(len(xi), len(temperatures))+np.log(xi)[:, None]-hfus/R*(1/tm-1/temperatures[None, :])
        curve = np.full(len(x1), np.nan)
        n_roots = np.zeros(len(x1), dtype=int)
        curve[-1 if component == 0 else 0] = tm
        order = list(range(98, -1, -1)) if component == 0 else list(range(99))
        previous = tm
        for i in order:
            values = residual[i]
            indices = np.where(np.isfinite(values[:-1])&np.isfinite(values[1:])&(values[:-1]*values[1:] <= 0))[0]
            roots = []
            for b in indices:
                a, z = values[b], values[b+1]
                roots.append(float(temperatures[b] if a == 0 else temperatures[b+1] if z == 0
                                   else temperatures[b]-a*(temperatures[b+1]-temperatures[b])/(z-a)))
            n_roots[i+1] = len(roots)
            if roots:
                previous = min(roots, key=lambda value: abs(value-previous))
                curve[i+1] = previous
        result['branch_'+str(component)+'_K'] = curve
        result['branch_'+str(component)+'_root_count'] = n_roots
    result['stable_liquidus_K'] = np.fmax(result.branch_0_K, result.branch_1_K)
    return result


def reference_curve(ctx, system):
    frame = pd.read_csv(ctx['reference']/(slug(system)+'_code11_phase_curve.csv'))
    branches = [c for c in frame if c.endswith('_solid_branch_SLE_K')]
    return pd.DataFrame({'x1': frame.x1, 'branch_0_K': frame[branches[0]],
        'branch_1_K': frame[branches[1]], 'stable_liquidus_K': frame.smiles_GP_stable_liquidus_K})


def draw_contours(ctx, key, grid, surfaces, labels, path):
    system, component = key
    nx, nt = grid.x_i.nunique(), grid.T_K.nunique()
    xx, tt = grid.x_i.to_numpy().reshape(nt, nx), grid.T_K.to_numpy().reshape(nt, nx)
    mean_limit = max(.1, float(grid.code11_ln_gamma_mean.abs().max()))
    sd_limit = max(.01, float(grid.code11_ln_gamma_sd.max()))
    fig, axes = plt.subplots(2, len(surfaces), figsize=(4.5*len(surfaces), 7), sharex=True, sharey=True, layout='constrained')
    branch = ctx['observed'][ctx['observed'].system.eq(system)&ctx['observed'].component_index.eq(component)]
    chosen = ctx['chosen'][ctx['chosen'].system.eq(system)&ctx['chosen'].component_index.eq(component)]
    for col, (surface, label) in enumerate(zip(surfaces, labels)):
        axes[0, col].set_title(label, fontsize=9)
        if surface is None:
            for ax in axes[:, col]:
                ax.text(.5, .5, 'No independent fit\nfor designated holdout', transform=ax.transAxes, ha='center', va='center')
            continue
        for row in (0, 1):
            ax = axes[row, col]
            values = surface[row]
            levels = np.linspace(-mean_limit, mean_limit, 27) if row == 0 else np.linspace(0, sd_limit, 27)
            contour = ax.contourf(xx, tt, np.asarray(values).reshape(nt, nx), levels=levels,
                cmap='coolwarm' if row == 0 else 'viridis', extend='both' if row == 0 else 'max')
            fig.colorbar(contour, ax=ax, label='Mean ln(gamma)' if row == 0 else 'Conditional latent SD')
            if row == 0:
                ax.scatter(branch.x_i, branch.T_K, c=branch.ln_gamma, cmap='coolwarm', norm=contour.norm,
                           s=16, edgecolors='black', linewidths=.4)
            if system != HOLDOUT:
                ax.scatter(chosen.x_i, chosen.T_K, marker='*', s=90, facecolors='none', edgecolors='lime', linewidths=1.2)
            ax.set(xlim=(.01, 1), ylim=(tt.min(), tt.max()))
            if row == 1:
                ax.set_xlabel('Primary mole fraction x_i')
            if col == 0:
                ax.set_ylabel('Temperature / K')
    flags = ctx['flags'][key]
    notice = ('Code 11 optimizer warning. ' if flags['code11_optimizer_warning'] else '')+('Ill-conditioned Code 11 reference. ' if flags['numerically_fragile_reference'] else '')
    if system == HOLDOUT:
        notice += 'Held-out system: Code 11 used local selected points; sharing models did not.'
    fig.suptitle(system+': '+ctx['metadata'][key]['solid_name']+'\n'+notice+
        '\nCommon Code 11 color limits; saturated values retained in CSV. SD excludes property/measurement uncertainty.', fontsize=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_phase(ctx, system, curves, path):
    teacher = reference_curve(ctx, system)
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    ax.plot(teacher.x1, teacher.stable_liquidus_K, color='black', lw=2.5, label='Code 11 reference')
    for i, (label, curve) in enumerate(curves.items()):
        ax.plot(curve.x1, curve.stable_liquidus_K, color=['tab:purple', 'tab:blue', 'tab:orange'][i%3],
                lw=2, ls=['--', '-.', ':'][i%3], label=label)
        if len(curves) == 1:
            for c in (0, 1):
                ax.plot(curve.x1, curve['branch_'+str(c)+'_K'], color=['tab:blue', 'tab:orange'][c],
                        lw=.9, alpha=.65, label='Model solid branch '+str(c+1))
    raw = ctx['raw'][system]
    ax.scatter(raw.x1, raw.T_K, c='gray', s=23, edgecolors='white', linewidths=.3, label='Experimental SLE', zorder=5)
    if system != HOLDOUT:
        selected = ctx['chosen'][ctx['chosen'].system.eq(system)]
        ax.scatter(selected.x1, selected.T_K, marker='*', s=140, facecolors='none', edgecolors='black', label='Selected training points', zorder=6)
    notice = 'Held-out chemical system; Code 11 is a locally trained reference' if system == HOLDOUT else 'Same original 1/2-point selections and source pure properties'
    if any(ctx['flags'][(system, c)]['code11_optimizer_warning'] for c in (0, 1)):
        notice += '; Code 11 optimizer warning'
    if any(ctx['flags'][(system, c)]['numerically_fragile_reference'] for c in (0, 1)):
        notice += '; ill-conditioned reference'
    ax.set(title=system+'\n'+notice, xlabel='Original component-1 mole fraction x1', ylabel='Liquidus temperature / K', xlim=(0, 1))
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def curve_interp(curve, x, column='stable_liquidus_K'):
    # Missing roots remain missing; do not interpolate across failed segments.
    return np.interp(x, curve.x1, curve[column])


def report(ctx, destination, predictor, name, stage_number, resume=False):
    plot_dir = destination/'plots'
    plot_dir.mkdir(exist_ok=True)
    contours, observations, phases, links = [], [], [], []
    completed_systems = set()
    required_tables = ['contour_metrics.csv', 'phase_metrics.csv', 'experimental_liquidus_predictions.csv']
    if resume and all((destination/f).exists() for f in required_tables):
        previous_phase = pd.read_csv(destination/'phase_metrics.csv')
        previous_contour = pd.read_csv(destination/'contour_metrics.csv')
        previous_observations = pd.read_csv(destination/'experimental_liquidus_predictions.csv')
        for system in previous_phase.system:
            prefix = slug(system)
            files = [prefix+'_component0_contours.csv', prefix+'_component1_contours.csv',
                     prefix+'_component0_contours.png', prefix+'_component1_contours.png',
                     prefix+'_phase_curve.csv', prefix+'_sle.png']
            expected_branches = 0 if predictor.models is None and system == HOLDOUT else 2
            has_rows = int(previous_contour.system.eq(system).sum()) == expected_branches
            has_points = int(previous_observations.system.eq(system).sum()) == len(ctx['raw'][system])
            if has_rows and has_points and all((plot_dir/f).exists() for f in files):
                completed_systems.add(system)
        contours = previous_contour[previous_contour.system.isin(completed_systems)].to_dict('records')
        phases = previous_phase[previous_phase.system.isin(completed_systems)].to_dict('records')
        observations = previous_observations[previous_observations.system.isin(completed_systems)].to_dict('records')
    systems = sorted({key[0] for key in ctx['metadata']},
        key=lambda s: (any(ctx['flags'][(s, c)]['code11_optimizer_warning'] for c in (0, 1)), s))
    for system in systems:
        if system in completed_systems:
            print('REUSED report', name, ctx['points'], system, flush=True)
            files = [slug(system)+'_component0_contours.png', slug(system)+'_component1_contours.png', slug(system)+'_sle.png']
            links.extend((system+' - '+str(index+1), 'plots/'+file) for index,file in enumerate(files))
            continue
        print('REPORT', name, ctx['points'], system, flush=True)
        files = []
        for component in (0, 1):
            key = system, component
            stem = slug(system)+'_component'+str(component)
            grid = pd.read_csv(ctx['reference']/(stem+'_contours.csv'), float_precision='round_trip')
            query = grid[['x_i', 'T_K']].to_numpy(float)
            full = predictor.predict(key, query, True)
            saved = grid[['x_i', 'T_K', 'code11_ln_gamma_mean', 'code11_ln_gamma_sd']].copy()
            surfaces = [(grid.code11_ln_gamma_mean, grid.code11_ln_gamma_sd)]
            labels = ['Code 11 reference (full fit)']
            if full[0] is not None:
                prior = predictor.predict(key, query, True, 'prior')
                anchors = predictor.predict(key, query, True, 'anchors')
                for mode, surface in [('prior', prior), ('anchors', anchors), ('full', full)]:
                    saved[mode+'_ln_gamma_mean'], saved[mode+'_ln_gamma_sd'] = surface
                surfaces += [prior, anchors, full]
                labels += ['Unconditioned\nbenchmark-informed fitted kernel', 'Anchors only\nsame fitted kernel', name+'\nanchors + selected observations']
                error = full[0]-grid.code11_ln_gamma_mean.to_numpy()
                contours.append({'system': system, 'component_index': component, 'model': name,
                    'heldout_system': system == HOLDOUT, **ctx['flags'][key], 'n_total': len(error),
                    'n_finite': int(np.isfinite(error).sum()), 'ln_gamma_RMSE': rmse(error),
                    'max_abs_ln_gamma_error': float(np.max(np.abs(error))),
                    'sd_RMSE': rmse(full[1]-grid.code11_ln_gamma_sd),
                    'pass_reference_RMSE_1e_3': rmse(error) <= 1e-3})
            else:
                surfaces += [None, None, None]
                labels += ['Independent prior omitted', 'Independent anchors omitted', 'Independent fit omitted: holdout']
            saved.to_csv(plot_dir/(stem+'_contours.csv'), index=False)
            image = stem+'_contours.png'
            draw_contours(ctx, key, grid, surfaces, labels, plot_dir/image)
            files.append(image)
        if predictor.models is None and system == HOLDOUT:
            curve = pd.DataFrame({'x1': np.linspace(0, 1, 101), 'branch_0_K': np.nan, 'branch_1_K': np.nan, 'stable_liquidus_K': np.nan})
        elif predictor.models is None:
            old = pd.read_csv(ctx['strict']/'plots'/(slug(system)+'_independent_phase_curve.csv'))
            columns = [c for c in old if c.endswith('_solid_branch_SLE_K')]
            curve = pd.DataFrame({'x1': old.x1, 'branch_0_K': old[columns[0]], 'branch_1_K': old[columns[1]], 'stable_liquidus_K': old.smiles_GP_stable_liquidus_K})
        else:
            curve = solve_curve(ctx, system, predictor)
        curve.to_csv(plot_dir/(slug(system)+'_phase_curve.csv'), index=False)
        teacher = reference_curve(ctx, system)
        phase_error = curve.stable_liquidus_K.to_numpy()-teacher.stable_liquidus_K.to_numpy()
        phases.append({'system': system, 'model': name, 'heldout_system': system == HOLDOUT,
            'n_total': len(curve), 'n_finite': int(np.isfinite(curve.stable_liquidus_K).sum()),
            'liquidus_vs_code11_RMSE_K': rmse(phase_error),
            'max_curve_jump_K': float(np.nanmax(np.abs(np.diff(curve.stable_liquidus_K)))) if np.isfinite(curve.stable_liquidus_K).any() else np.nan,
            'multiple_root_compositions': int(sum((curve[c] > 1).sum() for c in curve if c.endswith('_root_count'))),
            'code11_optimizer_warning': any(ctx['flags'][(system, c)]['code11_optimizer_warning'] for c in (0, 1)),
            'numerically_fragile_reference': any(ctx['flags'][(system, c)]['numerically_fragile_reference'] for c in (0, 1))})
        selected_rows = set(ctx['chosen'].loc[ctx['chosen'].system.eq(system), 'Source Row'].astype(int)) if system != HOLDOUT else set()
        for _, point in ctx['raw'][system].iterrows():
            predicted = float(curve_interp(curve, point.x1))
            reference = float(curve_interp(teacher, point.x1))
            conditional = []
            for c in (0, 1):
                xi = point.x1 if c == 0 else 1-point.x1
                loggamma, _ = predictor.predict((system, c), [[xi, point.T_K]])
                prop = ctx['properties'][(system, c)]
                denominator = 1/prop['Tm_K']-R/prop['Hfus_J_per_mol']*(np.log(xi)+loggamma[0]) if loggamma is not None and xi > 0 else np.nan
                conditional.append(1/denominator if np.isfinite(denominator) and denominator > 0 else np.nan)
            conditional_stable = float(np.fmax(*conditional))
            observations.append({'system': system, 'Source Row': int(point['Source Row']), 'x1': point.x1,
                'T_observed_K': point.T_K, 'model': name, 'points_per_branch': ctx['points'],
                'heldout_system': system == HOLDOUT, 'used_for_fitting': int(point['Source Row']) in selected_rows,
                'predicted_implicit_liquidus_K': predicted, 'implicit_error_K': predicted-point.T_K,
                'code11_implicit_liquidus_K': reference, 'code11_implicit_error_K': reference-point.T_K,
                'temperature_conditioned_liquidus_K': conditional_stable,
                'temperature_conditioned_error_K': conditional_stable-point.T_K,
                'code11_optimizer_warning': phases[-1]['code11_optimizer_warning'],
                'numerically_fragile_reference': phases[-1]['numerically_fragile_reference'],
                'model_available': not (predictor.models is None and system == HOLDOUT)})
        image = slug(system)+'_sle.png'
        draw_phase(ctx, system, {name: curve}, plot_dir/image)
        files.append(image)
        links.extend((system+' — '+str(index+1), 'plots/'+file) for index, file in enumerate(files))
        pd.DataFrame(contours).to_csv(destination/'contour_metrics.csv', index=False)
        pd.DataFrame(phases).to_csv(destination/'phase_metrics.csv', index=False)
        pd.DataFrame(observations).to_csv(destination/'experimental_liquidus_predictions.csv', index=False)
    if predictor.models:
        for primary, model in predictor.models.items():
            primary_name = model.frame.solid_name.iloc[0]
            dump(destination/'models'/(slug(primary_name)+'.json'), model.record())
    write_index(destination/'index.html', name+' — '+str(ctx['points'])+' point(s) per branch',
        'Code 11 is preserved. Prior/anchor/full panels use the SAME training-derived kernel, isolating conditioning; these are not priors specified before learning. Stars mark fitted observations. Held-out-system targets and anchors are excluded.',
        [('Contour metrics', 'contour_metrics.csv'), ('Phase coverage and root warnings', 'phase_metrics.csv'),
         ('Experimental liquidus predictions', 'experimental_liquidus_predictions.csv'), ('Original Code 11 parameters', 'code11_benchmark/code11_parameters.json'),
         ('Assumptions', '../assumptions.json')]+links)


def evaluate(root, contexts):
    destination = root/STAGES[3]
    summaries, contour_summary, phase_summaries = [], [], []
    stage_names = ['Independent GP(x,T)', 'Partner-identity sharing', 'Descriptor sharing']
    for points, ctx in contexts.items():
        out = destination/('points_'+str(points))
        out.mkdir(exist_ok=True)
        links, prediction_frames = [], []
        for stage, name in zip(STAGES[:3], stage_names):
            directory = root/stage/('points_'+str(points))
            predictions = pd.read_csv(directory/'experimental_liquidus_predictions.csv')
            predictions['model'] = name
            prediction_frames.append(predictions)
            for (heldout, fitted), group in predictions.groupby(['heldout_system', 'used_for_fitting']):
                errors = group.implicit_error_K.to_numpy()
                summaries.append({'points_per_branch': points, 'model': name, 'heldout_system': heldout,
                    'used_for_fitting': fitted, 'n_total': len(group), 'n_finite': int(np.isfinite(errors).sum()),
                    'implicit_liquidus_RMSE_K': rmse(errors), 'implicit_liquidus_MAE_K': float(np.mean(np.abs(errors))),
                    'code11_implicit_RMSE_K': rmse(group.code11_implicit_error_K),
                    'temperature_conditioned_RMSE_K': rmse(group.temperature_conditioned_error_K)})
            contour = pd.read_csv(directory/'contour_metrics.csv')
            for (heldout, warned, fragile), group in contour.groupby(['heldout_system', 'code11_optimizer_warning', 'numerically_fragile_reference']):
                contour_summary.append({'points_per_branch': points, 'model': name, 'heldout_system': heldout,
                    'code11_optimizer_warning': warned, 'numerically_fragile_reference': fragile,
                    'n_branches': len(group), 'ln_gamma_RMSE': rmse(group.ln_gamma_RMSE)})
            phase = pd.read_csv(directory/'phase_metrics.csv')
            phase['points_per_branch'], phase['model'] = points, name
            phase_summaries.append(phase)
        pd.concat(prediction_frames, ignore_index=True).to_csv(out/'all_experimental_predictions.csv', index=False)
        for system in sorted({key[0] for key in ctx['metadata']}):
            curves = {name: pd.read_csv(root/stage/('points_'+str(points))/'plots'/(slug(system)+'_phase_curve.csv'))
                      for stage, name in zip(STAGES[:3], stage_names)}
            image = slug(system)+'_all_stages_sle.png'
            draw_phase(ctx, system, curves, out/image)
            links.append((system, image))
        subset = pd.DataFrame(summaries)
        subset = subset[subset.points_per_branch.eq(points)]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout='constrained')
        for ax, heldout, fitted, title in zip(axes, [False, False, True], [True, False, False],
                ['Selected compositions', 'Unselected compositions', 'Held-out chemical system']):
            group = subset[subset.heldout_system.eq(heldout)&subset.used_for_fitting.eq(fitted)].set_index('model').reindex(stage_names)
            ax.bar(np.arange(3), group.implicit_liquidus_RMSE_K, color=['tab:purple', 'tab:blue', 'tab:orange'])
            ax.set_xticks(np.arange(3), ['Independent', 'Identity', 'Descriptor'], rotation=15)
            ax.set(title=title, ylabel='Implicit liquidus RMSE / K')
            if len(group) and np.isfinite(group.code11_implicit_RMSE_K).any():
                ax.axhline(group.code11_implicit_RMSE_K.dropna().iloc[0], c='black', ls='--', label='Code 11 (locally trained)')
                ax.legend(fontsize=7)
            for x, row in enumerate(group.itertuples()):
                if not np.isfinite(row.implicit_liquidus_RMSE_K):
                    ax.text(x, .02, 'Unavailable', rotation=90, transform=ax.get_xaxis_transform(), ha='center', fontsize=8)
        fig.suptitle(str(points)+' point(s) per branch; unchanged selections and property sources')
        fig.savefig(out/'liquidus_rmse.png', dpi=150)
        plt.close(fig)
        write_index(out/'index.html', 'Liquidus evaluation — '+str(points)+' point(s) per branch',
            'Models locked before evaluation. Unselected-composition and held-out-system errors are separate. Source property estimates can reuse unselected observations; these are benchmark diagnostics, not a new pristine validation set.',
            [('RMSE overview', 'liquidus_rmse.png'), ('All individual predictions', 'all_experimental_predictions.csv')]+links)
    pd.DataFrame(summaries).to_csv(destination/'liquidus_summary.csv', index=False)
    pd.DataFrame(contour_summary).to_csv(destination/'contour_summary.csv', index=False)
    pd.concat(phase_summaries, ignore_index=True).to_csv(destination/'phase_coverage_and_warnings.csv', index=False)
    summary = pd.DataFrame(summaries)
    write_index(destination/'index.html', 'Stage 4 — liquidus evaluation',
        'Primary endpoint: implicit liquidus temperature at each observed composition. Code 11 contour similarity is secondary; no held-out errors or Code 11 surfaces used to fit sharing parameters.',
        [('One-point results', 'points_1/index.html'), ('Two-point results', 'points_2/index.html'),
         ('Liquidus summary', 'liquidus_summary.csv'), ('Contour summary', 'contour_summary.csv'),
         ('Phase coverage and root warnings', 'phase_coverage_and_warnings.csv')],
        summary.to_html(index=False, float_format=lambda x: format(x, '.5g')))
    return summary




def finish_reporting(root):
    """Expose descriptor collisions, boundary behavior and fitted sharing limits."""
    fits, collisions, boundaries, ranges = [], [], [], []
    for stage in STAGES[:3]:
        for points in (1, 2):
            directory = root/stage/('points_'+str(points))
            descriptors = pd.read_csv(directory/'partner_descriptor_values.csv')
            descriptors['rounded_descriptor'] = descriptors.partner_descriptor.round(10)
            for value, group in descriptors.groupby('rounded_descriptor'):
                if len(group) > 1:
                    collisions.append({'stage': stage, 'points_per_branch': points,
                        'calculated_molar_refractivity': value, 'n_distinct_partners': len(group),
                        'partners': ' | '.join(group.partner_name), 'partner_SMILES': ' | '.join(group.partner_smiles)})
            fit_path = directory/'sharing_fit_summary.csv'
            if fit_path.exists():
                frame = pd.read_csv(fit_path)
                frame['stage'], frame['points_per_branch'] = stage, points
                frame['sharing_at_upper_bound'] = frame.rho >= .5-1e-6
                frame['sharing_zero'] = frame.rho <= 1e-8
                if 'descriptor_lengthscale' in frame:
                    frame['descriptor_scale_at_bound'] = (frame.descriptor_lengthscale <= .1+1e-6)|(frame.descriptor_lengthscale >= 4-1e-6)
                fits.append(frame)
            metadata = pd.read_csv(directory/'original_selected_rows_including_excluded_holdout.csv')
            for (system, component), group in metadata.groupby(['system', 'component_index']):
                grid = pd.read_csv(directory/'plots'/(slug(system)+'_component'+str(int(component))+'_contours.csv'))
                if 'full_ln_gamma_mean' not in grid:
                    continue

                if stage != STAGES[0]:
                    state = json.loads((directory/'models'/(slug(group.solid_name.iloc[0])+'.json')).read_text())
                    lower = np.asarray(state['common_min'])
                    upper = lower+np.asarray(state['common_span'])
                    query = grid[['x_i', 'T_K']].to_numpy(float)
                    outside = ((query < lower)|(query > upper)).any(axis=1)
                    descriptor = float(group.partner_descriptor.iloc[0])
                    span = state['descriptor_span']
                    normalized = (descriptor-state['descriptor_min'])/(span or 1.)
                    ranges.append({'stage': stage, 'points_per_branch': points, 'system': system,
                        'component_index': int(component), 'heldout_system': system == HOLDOUT,
                        'n_display_queries': len(grid), 'n_outside_training_xT_box': int(outside.sum()),
                        'normalized_partner_descriptor': normalized,
                        'descriptor_outside_training_range': normalized < 0 or normalized > 1,
                        'interpretation': 'Bounding-box diagnostic only; sparse paths do not validate the intervening 2D surface.'})

                pure = grid[np.isclose(grid.x_i, 1.)]
                boundaries.append({'stage': stage, 'points_per_branch': points, 'system': system,
                    'component_index': int(component), 'heldout_system': system == HOLDOUT,
                    'n_pure_display_grid_points': len(pure),
                    'max_abs_predicted_ln_gamma_at_x_i_1': float(pure.full_ln_gamma_mean.abs().max()),
                    'interpretation': 'Pure-boundary display-grid diagnostic; grid may extend outside anchor T range. Holdout has no local training anchors.'})
    evaluation = root/STAGES[3]
    pd.DataFrame(collisions).to_csv(evaluation/'descriptor_collisions.csv', index=False)
    pd.DataFrame(ranges).to_csv(evaluation/'input_range_diagnostics.csv', index=False)
    fit_table = pd.concat(fits, ignore_index=True)
    fit_table.to_csv(evaluation/'sharing_strength_and_bound_flags.csv', index=False)
    pd.DataFrame(boundaries).to_csv(evaluation/'pure_boundary_diagnostics.csv', index=False)

    stratified = []
    for points in (1, 2):
        predictions = pd.read_csv(evaluation/('points_'+str(points))/'all_experimental_predictions.csv')
        predictions['reference_reliability'] = np.where(predictions.code11_optimizer_warning,
            'optimizer_warning', np.where(predictions.numerically_fragile_reference,
            'converged_but_ill_conditioned', 'converged_well_conditioned'))
        for keys, group in predictions.groupby(['model', 'heldout_system', 'used_for_fitting', 'reference_reliability']):
            model, heldout, fitted, reliability = keys
            errors = group.implicit_error_K.to_numpy()
            finite = np.isfinite(errors)
            reference_errors = group.code11_implicit_error_K.to_numpy()
            common = finite & np.isfinite(reference_errors)
            stratified.append({'points_per_branch': points, 'model': model, 'heldout_system': heldout,
                'used_for_fitting': fitted, 'reference_reliability': reliability,
                'n_total': len(group), 'n_finite': int(finite.sum()), 'n_common_finite': int(common.sum()),
                'implicit_RMSE_K_all_required': rmse(errors),
                'finite_only_RMSE_K_diagnostic': rmse(errors[finite]),
                'paired_finite_model_RMSE_K': rmse(errors[common]),
                'paired_finite_code11_RMSE_K': rmse(reference_errors[common])})
    pd.DataFrame(stratified).to_csv(evaluation/'liquidus_by_reference_reliability.csv', index=False)

    summary = pd.read_csv(evaluation/'liquidus_summary.csv')
    contours = pd.read_csv(evaluation/'contour_summary.csv')
    intro = ('Completed one- and two-point experiments with the original selections, 100 temperature-spanning anchors per training branch, and preserved Code 11 references. '
             'Primary reported errors use solved implicit liquidus curves. Descriptor collisions and sharing-bound flags are explicit. '
             'No model or descriptor was selected using these evaluation results. Some source properties were inferred from full observed branches, so unselected errors are diagnostic rather than pristine validation.')
    write_index(root/'index.html', 'Partner-sharing GP study',
        intro, [(stage.replace('_', ' '), stage+'/index.html') for stage in STAGES]+[
            ('Liquidus RMSE summary', STAGES[3]+'/liquidus_summary.csv'),
            ('Descriptor collisions', STAGES[3]+'/descriptor_collisions.csv'),
            ('Liquidus errors by reference reliability', STAGES[3]+'/liquidus_by_reference_reliability.csv'),
            ('Sharing strengths and boundary flags', STAGES[3]+'/sharing_strength_and_bound_flags.csv'),
            ('Pure-boundary diagnostics', STAGES[3]+'/pure_boundary_diagnostics.csv'),
            ('Input-range diagnostics', STAGES[3]+'/input_range_diagnostics.csv'),
            ('Scientific assumptions and source provenance', 'run_manifest.json'),
            ('Model documentation', 'source_snapshot/models/PARTNER_SHARING_GP.md')],
        '<h2>Experimental liquidus errors</h2>'+summary.to_html(index=False, float_format=lambda x: format(x, '.5g'))+
        '<h2>Code 11 contour similarity</h2>'+contours.to_html(index=False, float_format=lambda x: format(x, '.5g'))+
        '<p>Blank entries retain missing predictions; aggregate RMSE does not silently drop them. Code 11 used local selected targets in the designated held-out system and is not a transfer prediction there.</p>')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', default='20261125')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.output or ROOT/'data/output'/args.date/('partner_sharing_study_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True, exist_ok=args.resume)
    print('OUTPUT', root, flush=True)
    for stage in STAGES:
        (root/stage).mkdir(exist_ok=True)
    assumptions = {
        'version': 'partner_sharing_v1', 'date': args.date,
        'stages': STAGES, 'points_per_branch': [1, 2], 'descriptor': descriptor_record(),
        'data': 'Saved curated observations and selections; raw files and property sources unchanged',
        'targets': 'ln(gamma) inferred assuming equilibrium with assigned pure solid, constant fusion enthalpy, no Cp correction',
        'anchors': 'Same 100 gamma=1 constraints per training branch across original Code 11 ideal-liquidus T range',
        'fit': 'Frozen independent GPyTorch x,T kernels. Fit only 0<=rho<=0.5 and optional descriptor scale by regularized MLL on sparse experimental targets and anchors. No reference-contour loss.',
        'shared_structure': 'One model per canonical primary. Independent 2D partner corrections plus rank-one shared response, optionally modulated by descriptor similarity.',
        'holdout': 'TMACl+TPACl has no experimental/anchor rows or local fitted kernel in sharing models. Independent stage has no generalization prediction. Code 11 holdout was locally fitted and is labeled accordingly.',
        'conditioning_panels': 'Unconditioned, anchors-only and full panels use each final benchmark-informed kernel. These isolate conditioning and are not pre-learning priors. No anchor-only hyperparameter refit.',
        'uncertainty': 'Conditional latent ln(gamma) SD includes source White variance, excludes likelihood. Property, measurement and processing uncertainties not newly propagated. Numerical rescue jitter recorded separately.',
        'evaluation': 'Locked models, no new split or active learning. Implicit liquidus uses original 101-x / 501-T bracket grid and pure-endpoint continuation; missing roots retained. Original temperature-conditioned diagnostic also retained.',
        'limitations': 'Sparse paths do not identify off-path chemical surfaces. Code 11 contours are references, not ground truth. Some source property estimates use full branches, so unselected errors are not fully independent of property estimation. Existing holdout has been inspected in earlier work and is not pristine.',
        'no_tests': 'User-requested research experiments; no test suite added or run',
        'software': {'python': sys.version, 'torch': torch.__version__, 'gpytorch': gpytorch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
        'command': 'python -B data_processing/run_partner_sharing_study.py --date '+args.date,
    }
    dump(root/'run_manifest.json', assumptions)
    for stage in STAGES:
        dump(root/stage/'assumptions.json', assumptions)
    contexts = {}
    for points in (1, 2):
        ctx = context(points)
        contexts[points] = ctx
        for index, stage in enumerate(STAGES[:3]):
            destination = root/stage/('points_'+str(points))
            if args.resume and (destination/'COMPLETED.json').exists():
                print('RESUME completed', stage, points, flush=True)
                continue
            snapshot(ctx, destination)
            if index == 0:
                shutil.copytree(ctx['strict'], destination/'preserved_strict_benchmark', dirs_exist_ok=True)
                predictor, name = Predictor(ctx), 'Independent GP(x,T)'
            else:
                predictor = Predictor(ctx, fit_shared(ctx, destination, index == 2, resume=args.resume))
                name = 'Descriptor sharing' if index == 2 else 'Partner-identity sharing'
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                report(ctx, destination, predictor, name, index+1, resume=args.resume)
            dump(destination/'runtime_warnings.json', sorted(set(str(w.message) for w in caught)))
            dump(destination/'COMPLETED.json', {'stage': stage, 'points_per_branch': points})
            print('STAGE COMPLETED', destination, flush=True)
    summary = evaluate(root, contexts)
    for stage in STAGES[:3]:
        write_index(root/stage/'index.html', stage.replace('_', ' '),
            'Separate one-point and two-point experiments; each retains original Code 11 numeric references.',
            [('One point per liquidus branch', 'points_1/index.html'), ('Two points per liquidus branch', 'points_2/index.html'),
             ('Assumptions and settings', 'assumptions.json')])
    code = root/'source_snapshot'
    code.mkdir(exist_ok=True)
    source_paths = ['encoders/partner_refractivity.py', 'models/partner_sharing_gp.py',
                    'data_processing/run_partner_sharing_study.py', 'models/code11_branch_gp.py', 'models/abranches_sle_torch.py', 'models/PARTNER_SHARING_GP.md']
    hashes = []
    for relative in source_paths:
        target = code/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
        hashes.append({'file': relative, 'sha256': hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()})
    pd.DataFrame(hashes).to_csv(code/'source_hashes.csv', index=False)
    write_index(root/'index.html', 'Partner-sharing GP study — '+args.date,
        'Independent 2D benchmark, partner-identity sharing, descriptor-informed sharing, and locked-model liquidus evaluation. Code 11 references retained throughout.',
        [(stage.replace('_', ' '), stage+'/index.html') for stage in STAGES]+[('Settings and assumptions', 'run_manifest.json')])
    finish_reporting(root)
    dump(root/'COMPLETED.json', {'stages': STAGES, 'points_per_branch': [1, 2]})
    print(summary.to_string(index=False), flush=True)
    print('COMPLETED', root, flush=True)


if __name__ == '__main__':
    main()
