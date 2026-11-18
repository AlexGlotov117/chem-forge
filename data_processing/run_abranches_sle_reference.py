"""Run original ACAL experimental SLE script and a matched GPyTorch fit.

Usage: python -m data_processing.run_abranches_sle_reference
The only scientific configuration override to the upstream script is choosing
each of its three built-in systems. GPflow drives the original active learning;
GPyTorch reuses the final training arrays, branch labels and scaler exactly.
"""
import ast
import contextlib
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from models.abranches_sle_torch import AbranchesSLETorch

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'reference/ACAL'
PAPER_REFERENCE = REFERENCE / 'cbb5a5f'
COMMIT = '339eef3b5b052f31a7d4991963202138c3694c83'
PAPER_COMMIT = 'cbb5a5fc9a8eb1c0bb6d1620959aaf12138acad7'
BRANCH_FIX_COMMIT = 'e8c43bac3fadf1defa1253b5013c19576a61a1d9'
SYSTEMS = [('ChCl', 'Urea'), ('Thymol', 'Menthol'), ('Thymol', 'TOPO')]


def run_system(components, output, revision='paper'):
    from lib import mlAux as ml, thermoAux as thermo
    import gpflow
    import tensorflow as tf
    output.mkdir()
    source_root = PAPER_REFERENCE if revision == 'paper' else REFERENCE
    source_path = source_root / 'Code' / '11_AL_Binary_SLE_Experimental.py'
    tree = ast.parse(source_path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'components' for t in node.targets):
            node.value = ast.List(elts=[ast.Constant(c) for c in components], ctx=ast.Load())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names = {target.id for root in node.targets for target in ast.walk(root)
                 if isinstance(target, ast.Name)}
        if 'SLE_gp' in names:
            node_index = node
            callback = ast.Expr(ast.Call(ast.Name('__capture_progress__', ast.Load()),
                [ast.Name('SLE_gp', ast.Load()), ast.Name('X_AL', ast.Load()), ast.Name('MAF_Vector', ast.Load()), ast.Name('X_Scaler', ast.Load())], []))
            ast.copy_location(callback, node_index)
            node_index._capture_after = callback
        if 'X_Test' in names and isinstance(node.value, ast.Name) and node.value.id == 'SLE_ID':
            callback = ast.Expr(ast.Call(ast.Name('__capture_ideal__', ast.Load()), [ast.Name('SLE_ID', ast.Load())], []))
            ast.copy_location(callback, node)
            node._capture_after = callback
    # Insert recorder calls after the matching assignment, including the
    # SLE_gp assignment nested inside the upstream active-learning loop.
    for parent in ast.walk(tree):
        for field, value in ast.iter_fields(parent):
            if isinstance(value, list):
                replacement = []
                for child in value:
                    replacement.append(child)
                    if isinstance(child, ast.Assign) and hasattr(child, '_capture_after'):
                        replacement.append(child._capture_after)
                if len(replacement) != len(value):
                    setattr(parent, field, replacement)
    ast.fix_missing_locations(tree)

    builds = []
    fit_data = []
    progression = []
    ideal_curves = []
    original_build = ml.buildGP
    original_show = plt.show
    original_progress = thermo.tqdm

    def record_build(x, y, **kwargs):
        model = original_build(x, y, **kwargs)
        number = len(builds)
        fit_data.append((np.array(x, copy=True), np.array(y, copy=True)))
        pd.DataFrame({'x1': x[:, 0], 'T_K': x[:, 1], 'gamma': y[:, 0],
                      'kind': ['pure_endpoint'] * 100 + ['SLE_inferred'] * (len(x) - 100)}).to_csv(
            output / f'training_iteration_{number // 2 + 1:02d}_component_{number % 2 + 1}.csv', index=False)
        builds.append({str(k): np.asarray(v).tolist() for k, v in gpflow.utilities.parameter_dict(model).items()})
        # The upstream solver calls predict_f thousands of times with a single
        # row. Compile that same posterior operation; do not replace its math.
        original_posterior = model.posterior
        def compiled_posterior(*args, **kw):
            posterior = original_posterior(*args, **kw)
            posterior.predict_f = tf.function(
                posterior.predict_f,
                input_signature=[tf.TensorSpec(shape=[None, 2], dtype=tf.float64)],
            )
            return posterior
        model.posterior = compiled_posterior
        return model

    ml.buildGP = record_build
    plt.show = lambda *args, **kwargs: plt.close('all')
    thermo.tqdm = lambda iterable, *args, **kwargs: iterable
    namespace = {'__name__': '__main__', '__file__': str(source_path)}
    namespace['__capture_ideal__'] = lambda sle: ideal_curves.append(np.array(sle, copy=True))
    namespace['__capture_progress__'] = lambda sle, selected, maf, scaler: progression.append(
        {'sle': np.array(sle, copy=True), 'selected': np.array(selected, copy=True),
         'iteration': len(maf), 'scaler_min': scaler.data_min_.copy(), 'scaler_max': scaler.data_max_.copy()})
    try:
        with (output / 'upstream_execution.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            exec(compile(tree, str(source_path), 'exec'), namespace)
    finally:
        ml.buildGP = original_build
        plt.show = original_show
        thermo.tqdm = original_progress
        plt.close('all')
    (output / 'gpflow_parameters_by_fit.json').write_text(json.dumps(builds, indent=2))
    n = namespace
    experimental = n['SLE_Exp_']
    selected = n['X_AL']
    np.savez_compressed(output / 'active_learning_progression.npz',
        ideal=ideal_curves[0],
        **{f'gpflow_iteration_{i + 1}': record['sle'] for i, record in enumerate(progression)})
    pd.DataFrame([{'iteration': 0, 'stage': 'ideal', 'selected_points': 0}]
        + [{'iteration': i, 'stage': f'after_{i}_AL_points',
            'selected_points': len(item['selected'])} for i, item in enumerate(progression, 1)]).to_csv(
                output / 'progression_index.csv', index=False)
    pd.DataFrame(experimental, columns=['x1', 'T_K']).assign(
        source_kind=['pure_property_endpoint' if x in (0, 1) else 'literature_SLE' for x in experimental[:, 0]]
    ).to_csv(output / 'experimental.csv', index=False)
    pd.DataFrame(selected, columns=['x1', 'T_K']).assign(acquisition_order=np.arange(1, len(selected) + 1)).to_csv(output / 'acquisition_history.csv', index=False)
    pd.DataFrame({'iteration': np.arange(1, len(n['MAF_Vector']) + 1), 'mean_acquisition_percent': n['MAF_Vector']}).to_csv(output / 'acquisition_values.csv', index=False)
    n['parameters'].to_csv(output / 'nrtl_parameters.csv', index=False)
    nrtl_fit_data = []
    for component, x_fit, y_fit in ((1, n['X_AL_1'], n['Y_Train_1'][100:]),
                                    (2, n['X_AL_2'], n['Y_Train_2'][100:])):
        nrtl_fit_data.extend({'component_index': component, 'x1': x[0], 'T_K': x[1], 'gamma': y[0]}
                             for x, y in zip(x_fit, y_fit))
    pd.DataFrame(nrtl_fit_data).to_csv(output / 'nrtl_fit_data.csv', index=False)
    progression_dir = output / 'progression'
    progression_dir.mkdir()
    x_grid = n['x1_range']
    pd.DataFrame({'x1': x_grid, 'Ideal_T_K': n['SLE_ID'][:, 1],
                  'NRTL_T_K': n['SLE_NRTL'][:, 1]}).to_csv(
                      progression_dir / 'step_00_ideal.csv', index=False)
    for step, record in enumerate(progression, 1):
        models = []
        scaler = __import__('sklearn.preprocessing', fromlist=['MinMaxScaler']).MinMaxScaler(feature_range=(-1, 1))
        scaler.fit(np.array([record['scaler_min'], record['scaler_max']]))
        for component in (1, 2):
            x_train, y_train = fit_data[2 * (step - 1) + component - 1]
            models.append(AbranchesSLETorch().fit(x_train, y_train, scaler))
        def stage_gamma(component, x1, temperature):
            return float(models[component].predict([[x1, temperature]])[0][0])
        frame_data = {'x1': x_grid,
                      'Abranches_GPflow_T_K': record['sle'][:, 1],
                      'NRTL_T_K': n['SLE_NRTL'][:, 1]}
        torch_sle, _ = thermo.compute_Tx_SLE_Binary(
            [lambda x, t: stage_gamma(0, x, t), lambda x, t: stage_gamma(1, x, t)],
            n['properties_1'], n['properties_2'], x1_range=x_grid)
        frame_data['Our_GPyTorch_T_K'] = torch_sle[:, 1]
        stage = pd.DataFrame(frame_data)
        stage.to_csv(progression_dir / f'step_{step:02d}_after_{step}_AL_points.csv', index=False)
        pd.DataFrame(record['selected'], columns=['x1', 'T_K']).assign(
            acquisition_order=np.arange(1, len(record['selected']) + 1)).to_csv(
                progression_dir / f'step_{step:02d}_selected_points.csv', index=False)
    torch_models = [AbranchesSLETorch().fit(n[f'X_Train_{i}'], n[f'Y_Train_{i}'], n['X_Scaler']) for i in (1, 2)]
    (output / 'gpytorch_parameters.json').write_text(json.dumps([model.parameters_record() for model in torch_models], indent=2))

    def gamma(component, x1, temperature):
        model_index = component
        if n[f'curve_{component + 1}_lagging']:
            model_index = 1 - component
            x1 = 1 - x1
        return float(torch_models[model_index].predict([[x1, temperature]])[0][0])

    thermo.tqdm = lambda iterable, *args, **kwargs: iterable
    try:
        torch_sle, _ = thermo.compute_Tx_SLE_Binary(
            [lambda x, t: gamma(0, x, t), lambda x, t: gamma(1, x, t)],
            n['properties_1'], n['properties_2'], x1_range=n['x1_range'])
    finally:
        thermo.tqdm = original_progress
    curves = pd.DataFrame({'x1': n['x1_range'], 'Abranches_GPflow_T_K': n['SLE_gp'][:, 1],
                           'Our_GPyTorch_T_K': torch_sle[:, 1], 'NRTL_T_K': n['SLE_NRTL'][:, 1]})
    curves.to_csv(output / 'phase_diagram.csv', index=False)
    metrics = []
    for column in curves.columns[1:]:
        prediction = np.interp(experimental[:, 0], curves.x1, curves[column])
        interior = (experimental[:, 0] > 0) & (experimental[:, 0] < 1)
        unselected = interior & ~np.any(np.isclose(experimental[:, 0, None], selected[None, :, 0]), axis=1)
        for label, mask in [('all_interior_diagnostic', interior), ('unselected_AL_pool_diagnostic', unselected)]:
            residual = prediction[mask] - experimental[mask, 1]
            metrics.append({'model': column, 'subset': label, 'n': int(mask.sum()),
                            'RMSE_K': float(np.sqrt(np.mean(residual**2))) if mask.any() else None})
    pd.DataFrame(metrics).to_csv(output / 'temperature_metrics.csv', index=False)
    metadata = {'components': components, 'gp_config': n['gpConfig'], 'max_iterations': n['maxIter'],
                'acquisition_threshold_percent': n['min_AF'],
                'acquisition_settings_source': str(source_path.relative_to(ROOT)),
                'selected_points': len(selected),
                'pure_properties': [n['properties_1'], n['properties_2']],
                'scaler_min': n['X_Scaler'].data_min_.tolist(), 'scaler_max': n['X_Scaler'].data_max_.tolist(),
                'nrtl_optimizer_success': bool(n['results'].success),
                'nrtl_objective': float(n['results'].fun), 'nrtl_optimizer_message': str(n['results'].message),
                'nrtl_function': 'reference/ACAL/Code/lib/thermoAux.py:NRTL_Binary_fit and NRTL_Binary_getGamma',
                'nrtl_fit_data_points_per_component': [int(len(n['X_AL_1'])), int(len(n['X_AL_2']))],
                'nrtl_fit_observations': 'nrtl_fit_data.csv lists the exact selected gamma observations passed to the upstream NRTL optimizer; current built-in systems provide very few observations for its seven fitted parameters.',
                'max_GPflow_GPyTorch_temperature_difference_K': float(np.max(np.abs(torch_sle[:, 1] - n['SLE_gp'][:, 1]))),
                'comparison_design': 'GPyTorch uses the final original GPflow AL training arrays and scaler; no independent acquisition or holdout tuning.',
                'uncertainty': 'No experimental uncertainties supplied upstream; curves are point predictions.',
                'versions': {'gpflow': gpflow.__version__, 'tensorflow': tf.__version__, 'torch': torch.__version__}}
    (output / 'system_config.json').write_text(json.dumps(metadata, indent=2))
    return metadata


def run(output_root=None, systems=SYSTEMS, revision='paper'):
    if revision not in ('paper', 'e8c43ba', 'current'):
        raise ValueError('revision must be paper, e8c43ba, or current')
    torch.set_num_threads(1)
    source_root = PAPER_REFERENCE if revision == 'paper' else REFERENCE
    sys.path.insert(0, str(source_root / 'Code'))
    now = datetime.now(ZoneInfo('America/New_York'))
    output = Path(output_root or ROOT / 'data/output') / now.strftime('%Y%m%d') / now.strftime('abranches_sle_%H%M%S_%f')
    output.mkdir(parents=True)
    source_root = PAPER_REFERENCE if revision == 'paper' else REFERENCE
    hashes = {str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (source_root / 'Code').rglob('*.py')}
    selected_commit = PAPER_COMMIT if revision == 'paper' else (BRANCH_FIX_COMMIT if revision == 'e8c43ba' else COMMIT)
    manifest = {'upstream_url': 'https://github.com/MaginnGroup/ACAL', 'commit': selected_commit,
                'revision': revision,
                'source_sha256': hashes, 'timestamp': now.isoformat(),
                'package_versions': {name: version(name) for name in ('gpflow', 'tensorflow', 'tensorflow-probability', 'torch', 'gpytorch', 'numpy', 'scipy', 'pandas', 'scikit-learn', 'matplotlib')},
                'execution_overrides': ['select each system already defined in the upstream script', 'suppress interactive plots and progress bars', 'record GP fits', 'tf.function compilation of original posterior.predict_f'],
                'status': 'running', 'systems': []}
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Output: {output}', flush=True)
    try:
        for components in systems:
            print(f'Running original ACAL + matched GPyTorch: {components}', flush=True)
            metadata = run_system(components, output / '_'.join(components), revision=revision)
            manifest['systems'].append(metadata)
            (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
            print(f"Finished: {metadata['selected_points']} selected points; maximum GP curve difference {metadata['max_GPflow_GPyTorch_temperature_difference_K']:.4g} K", flush=True)
        from data_processing.plot_abranches_sle_reference import plot_run
        plot_run(output)
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest['status'] = 'failed'
        manifest['error'] = repr(exc)
        raise
    finally:
        (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    return output


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--revision', choices=['paper', 'e8c43ba', 'current'], default='paper')
    run(revision=parser.parse_args().revision)
