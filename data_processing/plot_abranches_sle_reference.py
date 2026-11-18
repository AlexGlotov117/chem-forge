"""Save one phase-diagram image per mixture and one image per AL stage."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _draw(ax, curve, experiment, selected, components, title):
    ax.scatter(experiment.x1, experiment.T_K, c='black', s=25, marker='D',
               label='Experimental / pure endpoints', zorder=5)
    if 'Ideal_T_K' in curve:
        ax.plot(curve.x1, curve.Ideal_T_K, color='0.5', linestyle=':', label='Ideal SLE')
    if 'NRTL_T_K' in curve:
        ax.plot(curve.x1, curve.NRTL_T_K, 'k--', label='NRTL (original ACAL fit)')
    if 'Abranches_GPflow_T_K' in curve:
        ax.plot(curve.x1, curve.Abranches_GPflow_T_K, color='tab:red', linewidth=2,
                label='Abranches GP (original GPflow)')
    if 'Our_GPyTorch_T_K' in curve:
        ax.plot(curve.x1, curve.Our_GPyTorch_T_K, color='tab:blue', linestyle='--',
                label='Our GP (GPyTorch, x₁,T)')
    if not selected.empty:
        ax.scatter(selected.x1, selected.T_K, s=80, facecolors='none', edgecolors='tab:green',
                   label='AL training points', zorder=6)
        for point in selected.itertuples():
            ax.annotate(str(point.acquisition_order), (point.x1, point.T_K), xytext=(4, 5),
                        textcoords='offset points', fontsize=8, color='tab:green')
    ax.set(xlabel=f'Mole fraction of {components[0]}', ylabel='Liquidus temperature / K',
           title=title, xlim=(0, 1))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)


def _save_one(curve, experiment, selected, components, title, stem, folder):
    fig, ax = plt.subplots(figsize=(5, 4))
    _draw(ax, curve, experiment, selected, components, title)
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(folder / f'{stem}.{extension}', dpi=240)
    plt.close(fig)


def plot_run(run_dir):
    run_dir = Path(run_dir)
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams['font.family'] = 'DejaVu Serif'
    manifest = json.loads((run_dir / 'run_manifest.json').read_text())
    agreement = []
    for system in manifest['systems']:
        components = system['components']
        folder = run_dir / '_'.join(components)
        progression_dir = folder / 'progression'
        progression_dir.mkdir(exist_ok=True)
        experiment = pd.read_csv(folder / 'experimental.csv')
        final = pd.read_csv(folder / 'phase_diagram.csv')
        selected = pd.read_csv(folder / 'acquisition_history.csv')
        difference = final.Our_GPyTorch_T_K - final.Abranches_GPflow_T_K
        agreement.append({'system': '/'.join(components), 'grid_points': len(final),
                          'max_abs_difference_K': difference.abs().max(),
                          'rms_difference_K': (difference.pow(2).mean()) ** 0.5})
        _save_one(final, experiment, selected, components, '/'.join(components),
                  'phase_diagram_final', folder)
        for curve_path in sorted((folder / 'progression').glob('step_*.csv')):
            if curve_path.name.endswith('_selected_points.csv'):
                continue
            curve = pd.read_csv(curve_path)
            step = int(curve_path.name.split('_')[1])
            stage_points = pd.read_csv(folder / 'progression' / f'step_{step:02d}_selected_points.csv') if step else selected.iloc[:0]
            title = f"{'/'.join(components)}: ideal" if step == 0 else f"{'/'.join(components)}: after {step} AL point{'s' if step != 1 else ''}"
            _save_one(curve, experiment, stage_points, components, title, curve_path.stem, progression_dir)
        stage_rows = [{'iteration': 0, 'stage': 'ideal', 'selected_points': 0}]
        for selected_path in sorted(progression_dir.glob('step_*_selected_points.csv')):
            step = int(selected_path.name.split('_')[1])
            selected_step = pd.read_csv(selected_path)
            stage_rows.append({'iteration': step, 'stage': f'after_{step}_AL_points',
                               'selected_points': len(selected_step)})
        pd.DataFrame(stage_rows).to_csv(folder / 'progression_index.csv', index=False)
    pd.DataFrame(agreement).to_csv(run_dir / 'backend_agreement.csv', index=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    plot_run(parser.parse_args().run_dir)
