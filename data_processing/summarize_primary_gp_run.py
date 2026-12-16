"""Summarize input-domain coverage and source-property variation in a primary GP run."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def run(output):
    manifest = json.loads((output / 'run_manifest.json').read_text())
    import sys
    from importlib.metadata import version, PackageNotFoundError
    versions = {'python': sys.version}
    for package in ('torch', 'gpytorch', 'scipy', 'numpy', 'pandas', 'scikit-learn', 'rdkit'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    (output / 'runtime_versions.json').write_text(json.dumps(versions, indent=2))
    eligibility = pd.read_csv(Path(manifest['source_run']) / 'system_eligibility.csv')
    eligibility[~eligibility.phase_eligible].to_csv(output / 'excluded_systems.csv', index=False)
    selected = pd.read_csv(output / 'source_selected_rows_including_holdout.csv')
    actual_training = pd.read_csv(output / 'training_data.csv')
    counts = actual_training[~actual_training.data_role.eq('virtual_pure_endpoint')].groupby(
        ['system', 'component_index']).size().rename('n_experimental_training_points').reset_index()
    counts = selected[['system', 'component_index']].drop_duplicates().merge(counts,
        on=['system', 'component_index'], how='left')
    counts['n_experimental_training_points'] = counts.n_experimental_training_points.fillna(0).astype(int)
    counts['heldout_system'] = counts.system.eq(manifest['heldout_system'])
    counts.to_csv(output / 'experimental_training_counts.csv', index=False)
    props = pd.read_csv(Path(manifest['source_run']) / 'selected_pure_properties.csv')
    provenance = selected[['system', 'component_index', 'solid_name', 'primary_key']].drop_duplicates().merge(
        props, on=['system', 'component_index'], validate='one_to_one')
    provenance.to_csv(output / 'primary_property_provenance.csv', index=False)
    variations = provenance.groupby(['primary_key', 'solid_name']).agg(
        n_mixtures=('system', 'nunique'), n_distinct_Tm=('Tm_K', 'nunique'),
        n_distinct_Hfus=('Hfus_J_per_mol', 'nunique'))
    variations.to_csv(output / 'primary_property_variation.csv')
    summary = []
    for variant in ('xT', 'xT_partner_MW'):
        directory = output / variant
        records = json.loads((directory / 'model_records.json').read_text())
        domains = []
        for (system, component), rows in selected.groupby(['system', 'component_index']):
            row = rows.iloc[0]
            primary = records[row.primary_key]
            config = primary['candidates'][primary['selected_candidate']]
            lower, upper = np.asarray(config['scaler_min']), np.asarray(config['scaler_max'])
            # Read exact plotted physical grid; report numerical scaler ranges, not a convex hull.
            import re
            slug = re.sub(r'[^a-z0-9]+', '_', system.lower()).strip('_')
            grid = pd.read_csv(directory / f'{slug}_component{int(component)}_contours.csv')
            values = grid[['x_i', 'T_K']].to_numpy(float)
            mass = row.partner_molar_mass_g_mol
            descriptor_outside = bool(variant == 'xT_partner_MW' and (mass < lower[2]-1e-9 or mass > upper[2]+1e-9))
            partner_distance = None
            if variant == 'xT_partner_MW':
                training_masses = actual_training[actual_training.primary_key.eq(row.primary_key)].partner_molar_mass_g_mol.unique()
                scale = 2.0/(upper[2]-lower[2]) if upper[2] != lower[2] else 2.0
                partner_distance = float(np.min(np.abs(training_masses-mass))*scale/config['parameters']['lengthscale'])
            domains.append({'system': system, 'component_index': int(component), 'primary_name': row.solid_name,
                'partner_name': row.partner_name, 'heldout_system': system == manifest['heldout_system'],
                'partner_molar_mass_g_mol': mass, 'descriptor_outside_training_range': descriptor_outside,
                'nearest_training_partner_distance_in_kernel_lengthscales': partner_distance,
                'x_grid_fraction_outside_scaler_range': float(((values[:,0] < lower[0]-1e-9) | (values[:,0] > upper[0]+1e-9)).mean()),
                'T_grid_fraction_outside_scaler_range': float(((values[:,1] < lower[1]-1e-9) | (values[:,1] > upper[1]+1e-9)).mean()),
                'primary_gp_optimizer_success': config['parameters']['optimizer_success'],
                'selection_basis': primary['selection_basis']})
        pd.DataFrame(domains).to_csv(directory / 'input_domain_coverage.csv', index=False)
        candidates = pd.read_csv(directory / 'candidate_scores.csv')
        expected = int(candidates.groupby('primary_key').n_trusted_reference_branches.max().sum())
        for candidate, group in candidates.groupby('candidate'):
            valid = group[group.tuning_ln_gamma_RMSE.notna() & group.optimizer_success.eq(True)]
            count = int(valid.n_trusted_reference_branches.sum())
            weighted = np.sum(valid.tuning_ln_gamma_RMSE**2 * valid.n_trusted_reference_branches)
            summary.append({'variant': variant, 'candidate': candidate,
                'tuning_ln_gamma_RMSE_on_converged_covered_branches': float(np.sqrt(weighted/count)) if count else None,
                'n_reference_branches_covered': count, 'n_reference_branches_total': expected,
                'n_candidate_exceptions': int(group.fit_exception.notna().sum()),
                'n_optimizer_success': int(group.optimizer_success.eq(True).sum())})
        phase_flags = []
        for file in directory.glob(f'*_{variant}_phase_curve.csv'):
            curve = pd.read_csv(file)
            differences = np.abs(np.diff(curve.smiles_GP_stable_liquidus_K))
            phase_flags.append({'curve_file': file.name, 'max_adjacent_jump_K': float(np.nanmax(differences)),
                'n_adjacent_jumps_over_25_K': int((differences > 25).sum()),
                'n_finite_stable': int(curve.smiles_GP_stable_liquidus_K.notna().sum()), 'n_total': len(curve)})
        pd.DataFrame(phase_flags).to_csv(directory / 'phase_curve_flags.csv', index=False)
        index = directory / 'index.html'
        page = index.read_text()
        link = '<p><a href="input_domain_coverage.csv">Input-domain coverage and optimizer status</a> | <a href="phase_curve_flags.csv">Phase-curve jumps and coverage</a></p>'
        if 'Phase-curve jumps and coverage' not in page:
            page = page.replace('<table>', link+'<table>')
        index.write_text(page)
    pd.DataFrame(summary).to_csv(output / 'candidate_aggregate_scores.csv', index=False)
    if manifest.get('parent_experiment'):
        parent = Path(manifest['parent_experiment'])
        before = pd.read_csv(parent / 'contour_summary.csv')
        after = pd.read_csv(output / 'contour_summary.csv')
        progress = []
        for label, data in [('Initial MLL candidate selection', before), ('Direct contour-RMSE refinement', after)]:
            trusted = data[~data.heldout_system & ~data.code11_optimizer_warning]
            for row in trusted.itertuples(index=False):
                progress.append({'stage': label, 'variant': row.variant, 'n_reference_branches': row.n_branches,
                                 'ln_gamma_RMSE': row.ln_gamma_RMSE})
        progress_frame = pd.DataFrame(progress)
        progress_frame.to_csv(output / 'progress_summary.csv', index=False)
        page_path = output / 'index.html'
        physical = pd.read_csv(output / 'liquidus_summary.csv')
        heldout = physical[physical.heldout_system][['variant', 'n_total', 'n_finite', 'liquidus_RMSE_K', 'code11_liquidus_RMSE_K']]
        page = page_path.read_text()
        if 'Initial experiment and negative results' not in page or 'Designated held-out system: experimental liquidus errors' not in page:
            import os
            relative = os.path.relpath(parent / 'index.html', output)
            page += '<h2>Progress</h2><p><a href="' + relative + '">Initial experiment and negative results</a></p>'
            page += '<p>RMSE in mean ln(gamma) on the full saved grids of converged Code 11 training-system branches. These surfaces informed tuning; scores are not independent validation.</p>'
            page += progress_frame.to_html(index=False, float_format=lambda x: f'{x:.5f}')
            page += '<p><a href="progress_summary.csv">Progress scores</a> | <a href="primary_property_variation.csv">Source property variation</a></p>'
            page += '<h2>Designated held-out system: experimental liquidus errors</h2>'
            page += heldout.to_html(index=False, float_format=lambda x: f'{x:.2f}')
            page += '<p>The new GPs exclude this mixture from fitting and calibration. The saved Code 11 reference was fitted to its selected observations, so it is not a matched transfer baseline. This system has been inspected in prior exploratory work.</p>'
            page += '<p>Mean-only calibration does not identify absolute covariance scale or noise decomposition. Displayed SDs are conditional, unvalidated uncertainty estimates. Failed Code 11 references and large phase-curve jumps remain flagged in the reports.</p>'
            page_path.write_text(page)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)




