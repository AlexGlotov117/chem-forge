"""Generate all-mixture stage contours and phase diagrams with 1 or 2 targets per branch."""
import argparse
import json
import sys
import warnings
from pathlib import Path
import pandas as pd
from plot_sle_gp_stages import run as contours
from plot_sle_stage_phase_diagrams import run as phases


def run(source, count):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        output = contours(source, 'all_systems_sparse_fit', None, 61, 'reference-span', count)
    (output / 'numerical_warnings.json').write_text(json.dumps([
        {'category': w.category.__name__, 'message': str(w.message)} for w in caught], indent=2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        phases(output)
    (output / 'sle_stages_warnings.json').write_text(json.dumps([
        {'category': w.category.__name__, 'message': str(w.message)} for w in caught], indent=2))
    eligibility = pd.read_csv(source / 'system_eligibility.csv')
    eligibility[~eligibility.phase_eligible].to_csv(output / 'excluded_systems.csv', index=False)
    training = pd.read_csv(output / 'training_data.csv')
    counts = training[training.component_index.isin((0, 1))].groupby(
        ['system', 'component_index']).size().rename('n_experimental_training_points')
    counts.to_csv(output / 'experimental_training_counts.csv')
    # Local HTML index links existing artifacts; no hosting or external dependencies.
    import html
    from data_processing.run_expanded_shared_identity_sle import _slug
    manifest = json.loads((output / 'run_manifest.json').read_text())
    links = []
    for system in manifest['systems']:
        stem = system.replace(' ', '_')
        files = [(f'{stem}_component0_stages.png', 'Component 1 contours'),
                 (f'{stem}_component1_stages.png', 'Component 2 contours'),
                 (f'{_slug(system)}_sle_stages.png', 'SLE stages')]
        links.append('<tr><td>' + html.escape(system) + '</td>' + ''.join(
            '<td><a href="' + html.escape(name, quote=True) + '">' + label + '</a></td>'
            for name, label in files) + '</tr>')
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SLE stage plots</title>'
        '<style>body{font:16px system-ui;margin:32px}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>'
        f'<h1>{count} experimental point(s) per solid branch</h1>'
        '<p>All-systems diagnostic shared path GP; 100 temperature-spanning virtual anchors. '
        'Each link shows prior, anchor-only and full training stages. '
        'The original pooled-anchor/local-branch coordinate limitation is retained. '
        'With one point per branch, directions use the pooled training fallback. '
        'Excluded systems are listed in excluded_systems.csv.</p>'
        '<table><tr><th>Mixture</th><th colspan="2">Contours</th><th>SLE</th></tr>' + ''.join(links) + '</table>')
    print(f'COMPLETED {count} point(s) per branch: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--points-per-branch', type=int, choices=[1, 2], required=True)
    args = parser.parse_args()
    run(args.source_run, args.points_per_branch)
