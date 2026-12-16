"""Descriptor-free full 2D GP with branch-local path coordinates and a soft scale prior."""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.preprocessing import FunctionTransformer
from encoders.sle_path_coordinates import SLEPathCoordinates
from data_processing.sle_boundary_anchors import temperature_spanning_anchors
from models.abranches_sle_torch import AbranchesSLETorch
from data_processing.run_expanded_shared_identity_sle import HOLDOUT, _slug, _plot_phase_diagram


class PathAdapter:
    def __init__(self, model, coordinates, system, component, path):
        self.model, self.coordinates = model, coordinates
        self.system, self.component, self.path = system, component, path

    def predict(self, inputs):
        encoded = self.coordinates.transform(inputs, self.system, self.component, self.path)
        return self.model.predict_mean_fast(encoded), None


def plot_path_coordinates(output):
    for split in ('heldout_evaluation', 'all_systems_sparse_fit'):
        frame = pd.read_csv(output/f'{split}_path_soft_prior_training.csv')
        frame = frame[frame.component_index.isin((0,1))]
        rec = json.loads((output/f'{split}_coordinates.json').read_text())
        lo, hi = np.array(rec['scaler_input_min']), np.array(rec['scaler_input_max'])
        fig, axes = plt.subplots(1,2,figsize=(10,4.5))
        for _, branch in frame.groupby(['system','component_index']):
            z = 2*(branch[['x_i','T_K']].to_numpy()-lo)/(hi-lo)-1
            axes[0].plot(z[:,0],z[:,1],'-o',markersize=3,alpha=0.6)
            axes[1].plot(branch.input_1,branch.input_2,'-o',markersize=3,alpha=0.6)
        axes[0].set(xlabel='Scaled x_i',ylabel='Scaled T',title='Selected training branch secants')
        axes[1].set(xlabel='Along-path s',ylabel='Cross-path n',title='Both transformed coordinates retained')
        for ax in axes:
            ax.grid(alpha=0.2)
            ax.set_aspect('equal',adjustable='datalim')
        fig.suptitle(f'{split}: local training paths; colors distinguish branches')
        fig.tight_layout()
        fig.savefig(output/'figures'/f'{split}_path_coordinates.png',dpi=180)
        plt.close(fig)


def contours(system, label, observations, adapters, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    xx, tt = np.meshgrid(np.linspace(0.01, 1, 101),
                         np.linspace(observations.T_K.min()-5, observations.T_K.max()+5, 101))
    for component, ax in enumerate(axes):
        gamma = adapters[component].predict(np.column_stack((xx.ravel(),tt.ravel())))[0]
        loggamma = np.log(gamma).reshape(xx.shape)
        branch = observations[observations.component_index.eq(component)]
        c = ax.contourf(xx, tt, loggamma, levels=30, cmap='plasma')
        ax.scatter(branch.x_i, branch.T_K, c=branch.ln_gamma, cmap='plasma',
                   norm=c.norm, edgecolors='white', s=30)
        ax.set(xlabel='Component mole fraction x_i', ylabel='Temperature / K',
               title=branch.solid_name.iloc[0])
        fig.colorbar(c, ax=ax, label='ln(gamma)')
    fig.suptitle(f'{system}\n{label}: descriptor-free GP')
    fig.tight_layout()
    fig.savefig(output/'figures'/f'{_slug(system)}_{label}_ln_gamma_contour.png', dpi=170)
    plt.close(fig)


def run(source, anchor_policy):
    torch.set_num_threads(1)
    output = ROOT/'data/output'/datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d/sle_local_path_gp_%H%M%S_%f')
    (output/'figures').mkdir(parents=True)
    obs = pd.read_csv(source/'inferred_activity_coefficients.csv')
    eligibility = pd.read_csv(source/'system_eligibility.csv')
    obs = obs[obs.system.isin(eligibility.loc[eligibility.phase_eligible,'system'])]
    props = pd.read_csv(source/'selected_pure_properties.csv')
    properties = {s:{int(r.component_index):r._asdict() for r in g.itertuples(index=False)} for s,g in props.groupby('system')}
    assignments = pd.read_csv(source/'liquidus_branch_assignments.csv')
    points = {s:g[['x1','T_K','Source Row']].to_dict('records') for s,g in assignments.groupby('mixture')}
    selections = pd.read_csv(source/'representative_point_selections.csv')
    records, metrics, gamma_records, phase_records, implicit_records = {}, [], [], [], []
    anchor_records = {}
    for split in ('heldout_evaluation','all_systems_sparse_fit'):
        training = pd.read_csv(source/f'{split}_model_training_data.csv')
        reps = training[training.component_index.isin((0,1))]
        expected = selections[selections['mode'].eq(split)]
        keys = lambda f:set(zip(f.system,f.component_index.astype(int),f['Source Row'].astype(int)))
        if keys(reps) != keys(expected):
            raise ValueError('Source training selections do not match.')
        if split == 'heldout_evaluation' and training.system.eq(HOLDOUT).any():
            raise ValueError('Held-out system occurs in training.')
        if anchor_policy == 'reference-span':
            training, anchor_records[split] = temperature_spanning_anchors(training, props)
        else:
            anchor_records[split] = {'policy': 'source'}
        coords = SLEPathCoordinates().fit(training)
        (output/f'{split}_coordinates.json').write_text(json.dumps(coords.record,indent=2))
        # Both controls contain only scaled x_i,T. No chemical features or one-hot labels.
        for variant, path, anisotropic in [('current_xT',False,False), ('axis_anisotropic',False,True), ('path_soft_prior',True,True)]:
            print(f'Fitting {split}: {variant}',flush=True)
            encoded = coords.encode_training(training,path)
            model = AbranchesSLETorch().fit(encoded,training.gamma.to_numpy(float),
                FunctionTransformer(),anisotropic_xt=anisotropic,cross_path_prior=path)
            label = f'{split}_{variant}'
            records[label] = model.parameters_record()
            saved = training[['system','component_index','Source Row','x_i','T_K','gamma','data_role']].copy()
            saved[['input_1','input_2']] = encoded
            saved.to_csv(output/f'{label}_training.csv',index=False)
            systems = [HOLDOUT] if split == 'heldout_evaluation' else sorted(obs.system.unique())
            for system in systems:
                observed = obs[obs.system.eq(system)]
                selected = reps[reps.system.eq(system)]
                adapters = {c:PathAdapter(model,coords,system,c,path) for c in (0,1)}
                contours(system,label,observed,adapters,output)
                gamma_residuals = []
                for c, branch in observed.groupby('component_index'):
                    pred = adapters[c].predict(branch[['x_i','T_K']].to_numpy())[0]
                    for (_, row), value in zip(branch.iterrows(),pred):
                        residual = value-row.gamma
                        gamma_residuals.append(residual)
                        gamma_records.append({'split':split,'variant':variant,'system':system,
                            'component_index':int(c),'Source Row':row['Source Row'], 'gamma_inferred':row.gamma,
                            'gamma_predicted':value,'residual':residual})
                phase = _plot_phase_diagram(system,label,observed,points,properties,adapters,{},selected,
                    output,output/'figures',model_label=variant)
                for row in phase:
                    row.update(split=split,variant=variant)
                phase_records.extend(phase)
                for name,residuals in [('gamma',np.asarray(gamma_residuals)),
                        ('liquidus_measured_xT',np.array([r['liquidus_residual_K'] for r in phase]))]:
                    finite = np.isfinite(residuals)
                    metrics.append({'split':split,'variant':variant,'system':system,'metric':name,
                        'n_total':len(residuals),'n_finite':int(finite.sum()),
                        'RMSE':float(np.sqrt(np.mean(residuals[finite]**2))) if finite.any() else None})
                curve = pd.read_csv(output/f'{_slug(system)}_{label}_phase_curve.csv')
                raw = pd.DataFrame(points[system])
                predicted = np.interp(raw.x1,curve.x1,curve.smiles_GP_stable_liquidus_K)
                for (_, row), value in zip(raw.iterrows(),predicted):
                    implicit_records.append({'split':split,'variant':variant,'system':system,
                        'Source Row':row['Source Row'],'T_measured_K':row.T_K,'T_predicted_K':value})
    pd.DataFrame(metrics).to_csv(output/'fit_metrics.csv',index=False)
    pd.DataFrame(gamma_records).to_csv(output/'gamma_predictions.csv',index=False)
    pd.DataFrame(phase_records).to_csv(output/'phase_predictions_measured_xT.csv',index=False)
    implicit = pd.DataFrame(implicit_records)
    implicit.to_csv(output/'implicit_liquidus_predictions.csv',index=False)
    implicit['square_error'] = (implicit.T_predicted_K-implicit.T_measured_K)**2
    summary = implicit.groupby(['split','variant']).agg(n_total=('square_error','size'),n_finite=('square_error','count'),MSE_K2=('square_error','mean'))
    summary['RMSE_K'] = np.sqrt(summary.MSE_K2)
    summary.to_csv(output/'implicit_liquidus_metrics.csv')
    (output/'models.json').write_text(json.dumps(records,indent=2))
    plot_path_coordinates(output)
    manifest = {'source_run':str(source),'descriptors':False,'dimensions_retained':['s','n'],
       'rotation':'Branch-local scaled training secant; held-out system uses pooled training covariance direction. No target or held-out input used in direction estimation.',
       'coordinate_origin':'Single global training origin, not a separate origin per branch. No whitening or coordinate dropped.',
       'soft_prior':'Normal(log(l_n/l_s); log(3),1). Favors longer cross-path scale; no enforced ordering. RQ+White zero-mean GP fits ln(gamma).',
       'locality':'Two selected points yield one straight local secant per branch, held fixed for queries; not a nonlinear curved-path chart.',
       'branch_information':'Branch identity selects only its training-estimated coordinate map; it is not encoded as a kernel feature. This geometry is branch context even though no chemical features enter.',
       'anchors':anchor_records,
       'controls':'Original isotropic x,T and axis-aligned anisotropic x,T refit on exactly the same descriptor-free targets and anchors. Previous chemistry-conditioned scores are not a matched control.',
       'interpretation':'Input-correlation prior, not gradient data. Does not identify ln(gamma) gradient direction or guarantee constant-gamma band orientation.',
       'evaluation':'Original strict chemical holdout and all-systems diagnostic preserved. Original measured-xT and implicit phase solver metrics reported separately with coverage.',
       'assumptions':'Original point-estimate properties, solid branches, equilibrium and no-Cp SLE assumptions preserved; no new uncertainty propagated.'}
    (output/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    fig,ax = plt.subplots(figsize=(8,5))
    raw = pd.DataFrame(points[HOLDOUT])
    ax.scatter(raw.x1,raw.T_K,color='black',label='Held-out experimental SLE')
    for variant in ('current_xT','axis_anisotropic','path_soft_prior'):
        curve = pd.read_csv(output/f'{_slug(HOLDOUT)}_heldout_evaluation_{variant}_phase_curve.csv')
        ax.plot(curve.x1,curve.smiles_GP_stable_liquidus_K,label=variant)
    ax.set(xlabel='TMACl mole fraction',ylabel='SLE temperature / K',title='Descriptor-free GP: strict chemical-system holdout')
    ax.legend();fig.tight_layout();fig.savefig(output/'figures/heldout_comparison.png',dpi=180);plt.close(fig)
    print(output,flush=True)
    print(summary.to_string(),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--anchor-policy', choices=['source', 'reference-span'], default='reference-span')
    args = parser.parse_args()
    run(args.source_run, args.anchor_policy)

