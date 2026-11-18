"""Run the cbb5a5f Code 11 script with its built-in Thymol/TOPO default."""
import argparse
import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ACAL_CODE = ROOT / 'reference' / 'ACAL' / 'cbb5a5f' / 'Code'
SOURCE = ACAL_CODE / '11_AL_Binary_SLE_Experimental.py'
COMMIT = 'cbb5a5fc9a8eb1c0bb6d1620959aaf12138acad7'


def run(min_af_override=None, max_iter_override=None):
    import gpflow
    import scipy
    import tensorflow as tf

    stamp = datetime.now(ZoneInfo('America/New_York'))
    output = ROOT / 'data' / 'output' / stamp.strftime('%Y%m%d') / stamp.strftime('abranches_code11_as_is_%H%M%S_%f')
    plot_dir = output / 'source_plots'
    plot_dir.mkdir(parents=True)
    shown = []
    original_show = plt.show

    def capture_show(*args, **kwargs):
        path = plot_dir / f'plot_{len(shown) + 1:02d}.png'
        plt.gcf().savefig(path, dpi=600)
        shown.append(path)
        plt.close('all')

    plt.show = capture_show
    sys.path.insert(0, str(ACAL_CODE))
    try:
        source_tree = ast.parse(SOURCE.read_text())
        source_settings = {}
        for node in source_tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ('min_AF', 'maxIter'):
                        source_settings[target.id] = ast.literal_eval(node.value)
        if min_af_override is None and max_iter_override is None:
            # Execute the checked-out script directly, with no source edits.
            namespace = runpy.run_path(str(SOURCE), run_name='__main__')
        else:
            # Explicit CLI overrides affect only Code 11's AL stop/cap values.
            for node in source_tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                names = {target.id for target in node.targets if isinstance(target, ast.Name)}
                if min_af_override is not None and 'min_AF' in names:
                    node.value = ast.Constant(value=float(min_af_override))
                if max_iter_override is not None and 'maxIter' in names:
                    node.value = ast.Constant(value=int(max_iter_override))
            ast.fix_missing_locations(source_tree)
            namespace = {'__name__': '__main__', '__file__': str(SOURCE)}
            exec(compile(source_tree, str(SOURCE), 'exec'), namespace)
    finally:
        plt.show = original_show

    if not shown:
        raise RuntimeError('Code 11 completed without calling plt.show().')
    # The source's final NRTL figure is left open at script exit rather than
    # passed to plt.show(); save that live figure after runpy returns.
    plt.gcf().savefig(output / 'phase_diagram_final.png', dpi=600)
    plt.close('all')
    pd.DataFrame(namespace['SLE_Exp_'], columns=['x1', 'T_K']).to_csv(
        output / 'experimental.csv', index=False)
    pd.DataFrame(namespace['X_AL'], columns=['x1', 'T_K']).assign(
        acquisition_order=np.arange(1, len(namespace['X_AL']) + 1)
    ).to_csv(output / 'acquisition_history.csv', index=False)
    pd.DataFrame({
        'x1': namespace['SLE_gp'][:, 0],
        'Abranches_GPflow_T_K': namespace['SLE_gp'][:, 1],
        'NRTL_T_K': namespace['SLE_NRTL'][:, 1],
    }).to_csv(output / 'phase_diagram.csv', index=False)
    manifest = {
        'upstream_url': 'https://github.com/MaginnGroup/ACAL',
        'commit': COMMIT,
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'execution': ('runpy.run_path on the exact source file; only plt.show was redirected to save figures.'
                      if min_af_override is None and max_iter_override is None
                      else 'Exact source body with explicit AL setting override(s); only plt.show was redirected to save figures.'),
        'components_from_source': namespace['components'],
        'max_iterations_in_source': int(source_settings['maxIter']),
        'acquisition_threshold_percent_in_source': float(source_settings['min_AF']),
        'effective_max_iterations': int(namespace['maxIter']),
        'effective_acquisition_threshold_percent': float(namespace['min_AF']),
        'acquisition_threshold_override_percent': min_af_override,
        'max_iterations_override': max_iter_override,
        'gp_config_from_source': namespace['gpConfig'],
        'selected_points': len(namespace['X_AL']),
        'selected_compositions': namespace['X_AL'][:, 0].tolist(),
        'mean_acquisition_values_percent': np.asarray(namespace['MAF_Vector']).tolist(),
        'source_plot_count': len(shown),
        'versions': {
            'gpflow': gpflow.__version__, 'tensorflow': tf.__version__,
            'scipy': scipy.__version__, 'numpy': np.__version__,
            'pandas': pd.__version__,
        },
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(output)
    print(json.dumps(manifest, indent=2))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--min-af', type=float)
    parser.add_argument('--max-iter', type=int)
    args = parser.parse_args()
    run(min_af_override=args.min_af, max_iter_override=args.max_iter)
