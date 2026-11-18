"""Execute ACAL Code 11 at cbb5a5f with its original GPflow implementation."""
import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ACAL = ROOT / 'reference' / 'ACAL' / 'cbb5a5f'
SOURCE = ACAL / 'Code' / '11_AL_Binary_SLE_Experimental.py'
COMMIT = 'cbb5a5fc9a8eb1c0bb6d1620959aaf12138acad7'
SYSTEMS = [('ChCl', 'Urea'), ('Thymol', 'Menthol'), ('Thymol', 'TOPO')]


def run_system(components, system_dir):
    import gpflow
    import tensorflow as tf

    sys.path.insert(0, str(ACAL / 'Code'))
    tree = ast.parse(SOURCE.read_text())
    # Code 11 contains all three paper systems as built-in data branches. Select
    # one system per execution; leave every GP and AL statement untouched.
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'components'
            for target in node.targets
        ):
            node.value = ast.List(
                elts=[ast.Constant(value=value) for value in components],
                ctx=ast.Load(),
            )
            break
    ast.fix_missing_locations(tree)

    system_dir.mkdir(parents=True)
    progress_dir = system_dir / 'source_plots'
    progress_dir.mkdir()
    namespace = {'__name__': '__main__', '__file__': str(SOURCE)}
    shown = []
    original_show = plt.show

    def save_source_plot(*args, **kwargs):
        path = progress_dir / f'plot_{len(shown) + 1:02d}.png'
        plt.gcf().savefig(path, dpi=600)
        shown.append(path)
        plt.close('all')

    plt.show = save_source_plot
    try:
        with (system_dir / 'upstream_execution.log').open('w') as log:
            from contextlib import redirect_stdout, redirect_stderr
            with redirect_stdout(log), redirect_stderr(log):
                exec(compile(tree, str(SOURCE), 'exec'), namespace)
    finally:
        plt.show = original_show
        plt.close('all')

    if not shown:
        raise RuntimeError(f'Code 11 did not produce a plot for {components}')
    final_plot = system_dir / 'phase_diagram_final.png'
    final_plot.write_bytes(shown[-1].read_bytes())

    experimental = np.asarray(namespace['SLE_Exp_'])
    selected = np.asarray(namespace['X_AL'])
    gp_curve = np.asarray(namespace['SLE_gp'])
    nrtl_curve = np.asarray(namespace['SLE_NRTL'])
    pd.DataFrame(experimental, columns=['x1', 'T_K']).to_csv(
        system_dir / 'experimental.csv', index=False)
    pd.DataFrame(selected, columns=['x1', 'T_K']).assign(
        acquisition_order=np.arange(1, len(selected) + 1)
    ).to_csv(system_dir / 'acquisition_history.csv', index=False)
    pd.DataFrame({
        'x1': gp_curve[:, 0],
        'Abranches_GPflow_T_K': gp_curve[:, 1],
        'NRTL_T_K': nrtl_curve[:, 1],
        'ideal_T_K': np.asarray(namespace['SLE_ID'])[:, 1],
    }).to_csv(system_dir / 'phase_diagram.csv', index=False)
    return {
        'components': components,
        'selected_points': len(selected),
        'selected_compositions': selected[:, 0].tolist(),
        'mean_acquisition_values_percent': np.asarray(namespace['MAF_Vector']).tolist(),
        'max_iterations': int(namespace['maxIter']),
        'acquisition_threshold_percent': float(namespace['min_AF']),
        'gp_config': namespace['gpConfig'],
        'gpflow_version': gpflow.__version__,
        'tensorflow_version': tf.__version__,
        'source_plot_count': len(shown),
    }


def make_figure9(run_dir, results):
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams['font.family'] = 'serif'
    fig, axes = plt.subplots(3, 1, figsize=(5.2, 8.5), sharex=True)
    for ax, result in zip(axes, results):
        folder = run_dir / '_'.join(result['components'])
        curve = pd.read_csv(folder / 'phase_diagram.csv')
        experiment = pd.read_csv(folder / 'experimental.csv')
        selected = pd.read_csv(folder / 'acquisition_history.csv')
        ax.plot(experiment.x1, experiment.T_K, 'Dk', markersize=3, label='Exp. Data')
        ax.plot(curve.x1, curve.Abranches_GPflow_T_K, '--r', linewidth=1, label='GP-Predicted')
        ax.plot(curve.x1, curve.NRTL_T_K, '--k', linewidth=1, label='NRTL Fit')
        ax.plot(selected.x1, selected.T_K, 'ob', markersize=5, markerfacecolor='none',
                label='AL Training Data')
        for point in selected.itertuples():
            ax.annotate(str(point.acquisition_order), (point.x1, point.T_K),
                        xytext=(5, 1), textcoords='offset points', color='blue', fontsize=8)
        ax.set_ylabel('T / K')
        ax.text(0.98, 0.05, '/'.join(result['components']), ha='right', transform=ax.transAxes)
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, loc='best')
    axes[-1].set_xlabel(r'$x_1$')
    fig.tight_layout()
    fig.savefig(run_dir / 'figure9_reproduction.png', dpi=600)
    fig.savefig(run_dir / 'figure9_reproduction.pdf')
    plt.close(fig)


def run():
    import gpflow
    import tensorflow as tf

    now = datetime.now(ZoneInfo('America/New_York'))
    run_dir = ROOT / 'data' / 'output' / now.strftime('%Y%m%d') / now.strftime('abranches_figure9_verbatim_%H%M%S_%f')
    run_dir.mkdir(parents=True)
    results = [run_system(system, run_dir / '_'.join(system)) for system in SYSTEMS]
    make_figure9(run_dir, results)
    manifest = {
        'upstream_url': 'https://github.com/MaginnGroup/ACAL',
        'commit': COMMIT,
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'gpflow_version': gpflow.__version__,
        'tensorflow_version': tf.__version__,
        'script_execution': 'Original Code 11 source executed with only the built-in components assignment selected per system; GP, AL, NRTL, and plotting statements are unchanged. plt.show is redirected to save the source figures.',
        'results': results,
    }
    (run_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(run_dir)
    print(json.dumps(results, indent=2))
    return run_dir


if __name__ == '__main__':
    run()
