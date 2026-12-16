"""Explicit virtual pure-boundary constraints for descriptor-free shared SLE GPs."""
import numpy as np
import pandas as pd


def temperature_spanning_anchors(training, properties, count=100):
    """Replace source anchors with a shared grid; preserve experimental rows.

    Code 11 uses 100 temperatures spanning each system's ideal stable liquidus.
    A shared descriptor-free model uses the union of training-system ideal ranges
    and one grid, rather than repeating identical rows for chemical identities.
    Anchors retain component_index=-1 and the established pooled coordinate map.
    """
    if count < 2:
        raise ValueError('A temperature-spanning boundary requires at least two anchors.')
    experimental = training[training.component_index.isin((0, 1))].copy()
    existing = training[training.data_role.eq('virtual_pure_endpoint')]
    if len(experimental) + len(existing) != len(training) or existing.empty:
        raise ValueError('Unrecognized training roles or missing source anchors.')
    ranges = []
    x1 = np.linspace(0, 1, 101)
    for system in sorted(experimental.system.unique()):
        branches = []
        for component in (0, 1):
            prop = properties[properties.system.eq(system) & properties.component_index.eq(component)]
            if len(prop) != 1:
                raise ValueError(f'Missing or ambiguous pure properties: {system}, {component}')
            tm, hfus = prop[['Tm_K', 'Hfus_J_per_mol']].iloc[0].to_numpy(float)
            if not np.isfinite([tm, hfus]).all() or min(tm, hfus) <= 0:
                raise ValueError(f'Invalid pure properties: {system}, {component}')
            xi = x1 if component == 0 else 1-x1
            with np.errstate(divide='ignore'):
                branches.append(1 / (1/tm - 8.31446261815324/hfus * np.log(xi)))
        liquidus = np.maximum(*branches)
        ranges.append({'system': system, 'T_min_K': float(liquidus.min()),
                       'T_max_K': float(liquidus.max())})
    lower = min(r['T_min_K'] for r in ranges)
    upper = max(r['T_max_K'] for r in ranges)
    temperatures = np.linspace(lower, upper, count)
    anchors = pd.concat([existing.iloc[[0]].copy() for _ in temperatures], ignore_index=True)
    anchors['T_K'] = temperatures
    anchors['x_i'] = 1.0
    anchors['gamma'] = 1.0
    anchors['ln_gamma'] = 0.0
    anchors['component_index'] = -1
    anchors['Source Row'] = np.nan
    # These constraints represent the shared pure limit, not one selected chemical.
    for column in ('solid_name', 'partner_name', 'solid_smiles', 'partner_smiles'):
        if column in anchors:
            anchors[column] = 'shared_pure_boundary' if column.endswith('name') else None
    record = {'policy': 'reference_temperature_span_shared_v1', 'n_anchors': count,
        'T_range_K': [lower, upper], 'x_i': 1.0, 'gamma': 1.0,
        'temperature_grid': 'uniform, endpoints included',
        'range_source': 'Union of training-system ideal stable liquidus ranges on 101 x1 points; selected source pure properties, constant Hfus, no Cp correction.',
        'training_system_ranges': ranges, 'n_source_anchors_replaced': len(existing),
        'reference_scope': 'Code 11 temperature-spanning principle adapted to shared GP; not a verbatim reproduction of independent branch GPs.',
        'coordinate_map': 'Established pooled training rotation for virtual anchors; branch queries retain local rotations. Thus shared anchors do not directly condition every locally rotated branch boundary.',
        'provenance': 'Virtual thermodynamic constraints, not measured observations. Source training rows and property workbook unchanged.'}
    return pd.concat([experimental, anchors], ignore_index=True), record

