"""Experimental x_i,T point maps by primary compound and partner; no GP fitting."""
import argparse
import hashlib
import html
import json
import re
import textwrap
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = 'tetramethylammonium chloride + tetrapropylammonium chloride'
MARKERS = ['o', 's', '^', 'v', 'D', 'P', 'X', 'h', 'p', '<', '>', '*', 'd', 'H']


def identity(smiles):
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f'Invalid compound identity: {smiles!r}')
    return Chem.MolToSmiles(molecule, canonical=True)


def slug(name):
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def plot_primary(frame, name, partner_order, marker_map, output, connected):
    limit = max(.05, float(frame.ln_gamma.abs().max()))
    norm = Normalize(-limit, limit)
    cmap = plt.get_cmap('coolwarm')
    figure = plt.figure(figsize=(14, 7.6), layout='constrained')
    grid = figure.add_gridspec(1, 3, width_ratios=[1, .045, .56])
    ax = figure.add_subplot(grid[0, 0])
    color_ax = figure.add_subplot(grid[0, 1])
    legend_ax = figure.add_subplot(grid[0, 2]); legend_ax.axis('off')
    handles = []
    for partner in partner_order:
        branch = frame[frame.partner_key.eq(partner)].sort_values(['x_i', 'T_K', 'Source Row'])
        marker = marker_map[partner]
        if connected and len(branch) > 1:
            segments, colors = [], []
            locations = branch[['x_i', 'T_K']].to_numpy(float)
            values = branch.ln_gamma.to_numpy(float)
            for start, end, lower, upper in zip(locations[:-1], locations[1:], values[:-1], values[1:]):
                fraction = np.linspace(0, 1, 21)
                path = start[None, :] + fraction[:, None]*(end-start)[None, :]
                values_line = lower + fraction*(upper-lower)
                segments.extend(np.stack((path[:-1], path[1:]), axis=1))
                colors.extend((values_line[:-1]+values_line[1:])/2)
            lines = LineCollection(segments, array=np.asarray(colors), cmap=cmap, norm=norm,
                                   linewidth=1.4, alpha=.75, zorder=2)
            ax.add_collection(lines)
        ax.scatter(branch.x_i, branch.T_K, c=branch.ln_gamma, norm=norm, cmap=cmap,
                   marker=marker, s=72, edgecolors='black', linewidths=.65, zorder=3)
        partner_name = branch.partner_name.iloc[0]
        label = textwrap.fill(f'{partner_name} (n={len(branch)})', width=34)
        handles.append(Line2D([], [], linestyle='none', marker=marker, markersize=8,
            markerfacecolor='white', markeredgecolor='black', label=label))
    ax.set(xlabel='Primary-component mole fraction, x_i', ylabel='Experimental temperature / K',
           xlim=(0, 1))
    span = float(frame.T_K.max()-frame.T_K.min())
    margin = max(3., .035*span)
    ax.set_ylim(frame.T_K.min()-margin, frame.T_K.max()+margin)
    ax.grid(color='.88', linewidth=.6, zorder=0)
    figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_ax,
                   label='SLE-inferred ln(gamma_i), dimensionless')
    legend_ax.legend(handles=handles, loc='upper left', title='Partner compound — marker shape',
                     frameon=False, fontsize=8.8, title_fontsize=10, labelspacing=1.1,
                     handletextpad=1., borderaxespad=0)
    title = 'Observed points with within-partner linear connections' if connected else 'Observed points only — no fitted surface'
    figure.suptitle(f'{name}\n{title}', fontsize=14)
    footer = ('Colored lines interpolate only between adjacent observations for the same partner; no surface interpolation or extrapolation.'
              if connected else 'Blank background: color is shown only at observed x_i,T locations; no interpolation or extrapolation.')
    figure.supxlabel(footer+'\nColor is inferred from SLE and source pure properties, not directly measured gamma. Color limits are specific to this primary.', fontsize=9)
    filename = slug(name) + ('_linear_paths.png' if connected else '_points_only.png')
    figure.savefig(output/filename, dpi=180)
    plt.close(figure)
    return filename


def run(source, include_holdout=False):
    observations_path = source/'inferred_activity_coefficients.csv'
    properties_path = source/'selected_pure_properties.csv'
    observations = pd.read_csv(observations_path)
    exclusions = []
    if not include_holdout:
        heldout = observations[observations.system.eq(HOLDOUT)].copy()
        heldout['plot_exclusion_reason'] = 'Designated chemical-system holdout omitted from trend exploration'
        exclusions.append(heldout)
        observations = observations[~observations.system.eq(HOLDOUT)].copy()
    finite = np.isfinite(observations[['x_i', 'T_K', 'gamma', 'ln_gamma']].to_numpy(float)).all(axis=1)
    valid = finite & observations.x_i.gt(0) & observations.x_i.le(1) & observations.gamma.gt(0)
    if not valid.all():
        bad = observations[~valid].copy(); bad['plot_exclusion_reason'] = 'Invalid/nonfinite curated coordinate or color'
        exclusions.append(bad)
    observations = observations[valid].copy()
    observations['primary_key'] = observations.solid_smiles.map(identity)
    observations['partner_key'] = observations.partner_smiles.map(identity)
    partner_counts = observations.groupby('primary_key').partner_key.nunique()
    primary_keys = partner_counts[partner_counts.ge(2)].index
    single = observations[~observations.primary_key.isin(primary_keys)].copy()
    single['plot_exclusion_reason'] = 'Primary compound has only one partner in this plot dataset'
    exclusions.append(single)
    plotted = observations[observations.primary_key.isin(primary_keys)].copy()
    output = ROOT/'data/output'/datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d/experimental_partner_maps_%H%M%S_%f')
    output.mkdir(parents=True)
    properties = pd.read_csv(properties_path)
    plotted = plotted.merge(properties, on=['system', 'component_index'], how='left',
                            validate='many_to_one', suffixes=('', '_property_record'))
    plotted.to_csv(output/'plotted_observations.csv', index=False)
    pd.concat(exclusions, ignore_index=True).to_csv(output/'excluded_observations.csv', index=False)
    summaries, legend_rows, index_rows = [], [], []
    names = {key: frame.solid_name.iloc[0] for key, frame in plotted.groupby('primary_key')}
    order = sorted(primary_keys, key=lambda key: (-partner_counts[key], names[key]))
    for key in order:
        frame = plotted[plotted.primary_key.eq(key)].copy()
        name = names[key]
        partners = sorted(frame.partner_key.unique(), key=lambda partner: frame[frame.partner_key.eq(partner)].partner_name.iloc[0])
        if len(partners) > len(MARKERS):
            raise ValueError(f'Too many partners for distinct markers: {name}')
        marker_map = dict(zip(partners, MARKERS))
        print(f'Plotting {name}: {len(partners)} partners, {len(frame)} observed points', flush=True)
        points_file = plot_primary(frame, name, partners, marker_map, output, False)
        paths_file = plot_primary(frame, name, partners, marker_map, output, True)
        data_file = slug(name)+'_observations.csv'; frame.to_csv(output/data_file, index=False)
        property_file = slug(name)+'_property_sources.csv'
        property_columns = ['system', 'component_index', 'partner_name', 'Tm_K', 'Hfus_J_per_mol',
            'Tm_source_type_property_record', 'Hfus_source_type_property_record', 'Tm_literature_source', 'Hfus_literature_source']
        frame[[c for c in property_columns if c in frame]].drop_duplicates().to_csv(output/property_file, index=False)
        for partner in partners:
            branch = frame[frame.partner_key.eq(partner)]
            legend_rows.append({'primary_name': name, 'primary_key': key, 'partner_name': branch.partner_name.iloc[0],
                'partner_key': partner, 'marker': marker_map[partner], 'n_points': len(branch)})
        summaries.append({'primary_name': name, 'n_partners': len(partners), 'n_observations': len(frame),
            'T_min_K': frame.T_K.min(), 'T_max_K': frame.T_K.max(),
            'ln_gamma_min': frame.ln_gamma.min(), 'ln_gamma_max': frame.ln_gamma.max(),
            'symmetric_color_limit': max(.05, float(frame.ln_gamma.abs().max()))})
        index_rows.append('<tr><td>'+html.escape(name)+f'<br>{len(partners)} partners; {len(frame)} points</td>'
            +'<td><a href="'+points_file+'"><img width="380" src="'+points_file+'" alt="'+html.escape(name,quote=True)+' points"></a></td>'
            +'<td><a href="'+paths_file+'">Linear connections only</a><br><a href="'+data_file+'">Point data CSV</a><br><a href="'+property_file+'">Property provenance</a></td></tr>')
    pd.DataFrame(summaries).to_csv(output/'primary_summary.csv', index=False)
    pd.DataFrame(legend_rows).to_csv(output/'marker_keys.csv', index=False)
    overlapping = plotted.groupby(['primary_key', 'x_i', 'T_K']).filter(lambda g: len(g)>1)
    overlapping.to_csv(output/'overlapping_observations.csv', index=False)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Experimental partner maps</title>'
        '<style>body{font:16px system-ui;margin:28px;max-width:1300px}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse}img{max-width:100%;height:auto}</style>'
        '<h1>Experimental x_i,T maps by primary compound</h1><p>No GP fitting, virtual anchors, filled background or extrapolated values. '
        'All curated observations are used, not only the sparse GP training selections. '
        'Color shows SLE-inferred ln(gamma_i); shape identifies the partner. '
        'Each primary uses its own symmetric, zero-centered color range, shared across its two plot versions. '
        'Marker keys are specific to each primary and identical in both versions.</p>'
        '<p>Optional connections linearly interpolate location and color between adjacent observations of the same partner, ordered by x_i. '
        'They do not estimate a two-dimensional surface or bridge different partners. '
        'Coordinates are not jittered; exactly overlapping observations remain in the CSV.</p>'
        '<p>Gamma colors are inferred using source melting properties and pure-solid SLE assumptions, not directly measured. '
        'Property estimates and provenance can differ between mixtures; inspect the supplied property tables when interpreting differences. '
        +('The designated holdout is included for descriptive plotting only.' if include_holdout else 'The designated TMACl/TPACl holdout is omitted from trend exploration.')
        +'</p><p><a href="primary_summary.csv">Summary</a> | <a href="plotted_observations.csv">All plotted points</a> | '
        '<a href="excluded_observations.csv">Excluded rows and reasons</a> | <a href="overlapping_observations.csv">Overlapping coordinates</a></p>'
        '<table><tr><th>Primary compound</th><th>Points-only plot — click to enlarge</th><th>Additional views and data</th></tr>'
        +''.join(index_rows)+'</table>')
    manifest = {'source_run': str(source), 'observation_file': str(observations_path),
        'observation_sha256': hashlib.sha256(observations_path.read_bytes()).hexdigest(),
        'property_file': str(properties_path), 'property_sha256': hashlib.sha256(properties_path.read_bytes()).hexdigest(),
        'primary_grouping': 'Canonical full-compound SMILES, including all salt fragments; source names retained',
        'selection': 'At least two distinct partners per primary after holdout/validity exclusions; all curated observations, no sparse-selection filter',
        'include_designated_holdout': include_holdout, 'holdout_system': HOLDOUT,
        'coordinates': ['primary component mole fraction x_i', 'temperature K'],
        'color': 'Source SLE-inferred ln(gamma_i), read unchanged from curated observations; not a direct measurement',
        'marker': 'Distinct partner-specific shape within each primary',
        'color_scaling': 'Symmetric about zero, max(abs(ln_gamma)) per primary with minimum limit 0.05; no clipping of data',
        'interpolation': 'Points-only primary view. Optional within-partner linear segments with 20 subdivisions per adjacent observation pair; no 2D interpolation or extrapolation',
        'gp_fitting': False, 'virtual_anchors': False, 'n_primary_compounds': len(order), 'n_plotted_observations': len(plotted),
        'assumptions': 'Existing source branch assignments and SLE pure-property assumptions unchanged. No uncertainty added or propagated. Coordinate overlap preserved without jitter.'}
    (output/'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('COMPLETED', output, flush=True)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--include-heldout', action='store_true')
    args = parser.parse_args(); run(args.source_run, args.include_heldout)
