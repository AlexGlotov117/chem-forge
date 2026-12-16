"""Figures and stage gate for matched local GP(T)--NRTL assessment.

Consumes saved predictions only; does not fit models or open outer-test labels.
"""
import argparse,html,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT=ROOT/'data/output/20261203/hybrid_gp_nrtl/01_temperature_gp'
MODELS={
 'constant_tau':('NRTL: constant tau','#D55E00'),
 'constant_energy':('NRTL: constant interaction energy','#0072B2'),
 'quadratic_energy':('NRTL: quadratic interaction energies','#8E44AD'),
 'gp_T':('Hybrid GP--NRTL: interaction energies GP(T)','#009E73'),
 'direct_GP_x':('Direct activity GP(x)','#333333'),
 'direct_GP_xT':('Direct activity GP(x,T)','#CC79A7'),
}
VALID_FRACTION=.9


def slug(value):
    import re
    return re.sub('[^a-z0-9]+','_',str(value).lower()).strip('_')


def truth(s):
    if getattr(s,'dtype',None)==bool:return s.fillna(False)
    return s.astype(str).str.lower().isin(['true','1','1.0'])


def table(frame):
    if frame.empty:return '*No eligible records.*'
    data=frame.copy()
    for c in data:
        if pd.api.types.is_numeric_dtype(data[c]):data[c]=data[c].map(lambda x:'—' if pd.isna(x) else f'{x:.5g}')
        else:data[c]=data[c].fillna('—').astype(str).str.replace('|','/',regex=False)
    cols=list(data.columns)
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in data.itertuples(index=False,name=None))


def page(path,title,intro,links):
    body=''.join('<li><a href="'+html.escape(link)+'">'+html.escape(label)+'</a></li>' for label,link in links)
    path.write_text('<!doctype html><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>body{font:16px system-ui;max-width:1400px;margin:2rem auto;padding:0 1rem}li{margin:.6rem 0}img{max-width:100%}</style><h1>'+html.escape(title)+'</h1><p>'+html.escape(intro)+'</p><ul>'+body+'</ul>',encoding='utf-8')


def score_tables(out,points,diagnostics):
    points=points.copy()
    points['eligible_prediction']=np.isfinite(points.predicted_T_K)&points.valid_fraction.ge(VALID_FRACTION)
    points['error_from_output_K']=points.predicted_T_K-points.observed_T_K
    rows=[];systems=[]
    for (role,partition,model,system),g in points.groupby(['role','partition','model','system'],sort=True):
        good=g.eligible_prediction
        systems.append(dict(role=role,partition=partition,model=model,system=system,n_points=len(g),n_eligible=int(good.sum()),
            complete=bool(good.all()),RMSE_K=float(np.sqrt(np.mean(g.error_from_output_K**2))) if good.all() else np.nan,
            MAE_K=float(g.error_from_output_K.abs().mean()) if good.all() else np.nan,
            mean_valid_fraction=float(g.valid_fraction.mean())))
    bysystem=pd.DataFrame(systems);bysystem.to_csv(out/'per_mixture_scores.csv',index=False)
    for (role,partition,model),g in points.groupby(['role','partition','model'],sort=True):
        ss=bysystem[bysystem.role.eq(role)&bysystem.partition.eq(partition)&bysystem.model.eq(model)]
        complete=ss[ss.complete]
        widths=g.predictive_upper_95_K-g.predictive_lower_95_K
        record=dict(role=role,partition=partition,model=model,n_mixtures=g.system.nunique(),n_points=len(g),eligible_points=int(g.eligible_prediction.sum()),complete_mixtures=len(complete),
            macro_RMSE_K=complete.RMSE_K.mean(),median_mixture_RMSE_K=complete.RMSE_K.median(),macro_MAE_K=complete.MAE_K.mean(),
            mean_valid_fraction=g.valid_fraction.mean(),mean_predictive_width_95_K=widths[np.isfinite(widths)].mean(),
            NLPD=g.negative_log_predictive_density[np.isfinite(g.negative_log_predictive_density)].mean(),
            CRPS_K=g.CRPS_K[np.isfinite(g.CRPS_K)].mean(),finite_NLPD_points=int(np.isfinite(g.negative_log_predictive_density).sum()),finite_CRPS_points=int(np.isfinite(g.CRPS_K).sum()))
        for level in [50,90,95]:
            col='covered_'+str(level)
            record['coverage_'+str(level)]=float((truth(g[col])&g.eligible_prediction).sum()/len(g))
        rows.append(record)
    summary=pd.DataFrame(rows);summary.to_csv(out/'summary_scores.csv',index=False)
    matched=[]
    for (role,partition),g in bysystem.groupby(['role','partition']):
        common=set(g.system)
        for model in MODELS:common&=set(g[g.model.eq(model)&g.complete].system)
        for model,a in g[g.system.isin(common)].groupby('model'):
            matched.append(dict(role=role,partition=partition,model=model,matched_mixtures=len(common),macro_RMSE_K=a.RMSE_K.mean(),macro_MAE_K=a.MAE_K.mean()))
    matched=pd.DataFrame(matched);matched.to_csv(out/'matched_complete_mixture_scores.csv',index=False)
    diag=diagnostics.copy()
    if 'success' in diag:diag['success']=truth(diag.success)
    costs=[]
    for model,g in diag.groupby('model'):
        row=dict(model=model,models=len(g),optimizer_success_fraction=float(g.success.mean()) if 'success' in g else np.nan)
        for c in ['runtime_seconds','fit_seconds','prediction_seconds','data_rank','n_parameters','n_observations','posterior_condition_number','posterior_clipping_fraction','n_pure_latents']:
            if c in g:
                v=pd.to_numeric(g[c],errors='coerce');row['mean_'+c]=v.mean();row['max_'+c]=v.max()
        if {'data_rank','n_parameters'}<=set(g):row['data_rank_below_parameter_dimension_fraction']=float((g.data_rank<g.n_parameters).mean())
        costs.append(row)
    cost=pd.DataFrame(costs);cost.to_csv(out/'cost_and_identifiability_summary.csv',index=False)
    return points,summary,bysystem,matched,cost


def phase_figures(out,points,curves,observations,excluded,diagnostics):
    folder=out/'phase_diagrams';folder.mkdir(exist_ok=True);links=[]
    for system,g in curves.groupby('system',sort=True):
        actual=points[points.system.eq(system)];raw=observations[observations.system.eq(system)];om=excluded[excluded.system.eq(system)]
        fitting=actual[actual.partition.eq('sparse_train')][['source_row','x1','observed_T_K']].drop_duplicates('source_row')
        heldout=actual[actual.partition.eq('composition_test')][['source_row','x1','observed_T_K']].drop_duplicates('source_row')
        span=np.r_[raw.T_K.to_numpy(),om.T_K.to_numpy()];margin=max(10.,.07*(span.max()-span.min()))
        for zoom in [False,True]:
            fig,axes=plt.subplots(2,3,figsize=(17,10),layout='constrained',sharex=True,sharey=True)
            for ax,(model,(label,color)) in zip(axes.ravel(),MODELS.items()):
                a=g[g.model.eq(model)].sort_values('x1');p=actual[actual.model.eq(model)]
                if len(a):
                    ax.plot(a.x1,a.central_T_K,color=color,ls='--',lw=1,alpha=.75,label='Central parameters')
                    ax.plot(a.x1,a.predicted_T_K,color=color,lw=1.8,label='Propagated median liquidus')
                    valid=np.isfinite(a.lower_95_K)&np.isfinite(a.upper_95_K)&a.valid_fraction.ge(VALID_FRACTION)
                    ax.fill_between(a.x1,a.lower_95_K,a.upper_95_K,where=valid,color=color,alpha=.16,label='95% latent liquidus interval')
                    for field in ['branch0_median_K','branch1_median_K']:
                        if field in a:ax.plot(a.x1,a[field],color=color,ls=':',lw=.8,alpha=.45)
                ax.scatter(fitting.x1,fitting.observed_T_K,c='black',s=29,zorder=8,label='Sparse fitting observations')
                ax.scatter(heldout.x1,heldout.observed_T_K,c='red',marker='^',s=39,zorder=9,label='Held-out compositions')
                ax.scatter(om.x1,om.T_K,marker='X',c='gray',s=49,zorder=8,label='Excluded unassigned minimum')
                fit=diagnostics[diagnostics.system.eq(system)&diagnostics.model.eq(model)]
                notice=''
                if len(fit) and 'success' in fit and not truth(fit.success).all():notice+='\nOptimizer not converged; inspect diagnostics'
                eligible=np.isfinite(p.predicted_T_K)&p.valid_fraction.ge(VALID_FRACTION)
                test=p.partition.eq('composition_test');n=int(test.sum());nvalid=int((test&eligible).sum())
                err=p.loc[test,'predicted_T_K']-p.loc[test,'observed_T_K']
                score=f'{np.sqrt(np.mean(err**2)):.2f} K' if n==nvalid and n else 'incomplete'
                ax.set(title=label+f'\nHeld-out RMSE: {score}; valid points {nvalid}/{n}'+notice,xlabel='Stored component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
                ax.grid(alpha=.2);ax.legend(fontsize=6.7,loc='best')
                if zoom:ax.set_ylim(span.min()-margin,span.max()+margin)
            role=actual.role.iloc[0] if len(actual) else 'unknown'
            view='Observed-temperature zoom; outlying curves/bands may extend outside this view' if zoom else 'Full finite model range; extreme predictions are retained'
            fig.suptitle(system+' — '+role+'\nIdentical sparse fitting and held-out composition rows for all six models\n'+view,fontsize=12)
            fig.supxlabel('Prediction solves for unknown temperature; held-out temperatures are used only for scoring. Bands are approximate local latent uncertainty, not future-observation intervals.',fontsize=9)
            name=slug(system)+('_observed_zoom' if zoom else '_full')+'.png';fig.savefig(folder/name,dpi=125);plt.close(fig);links.append((system+' — '+('observed-temperature zoom' if zoom else 'full range'),name))
        print('HYBRID PHASE',system,flush=True)
    page(folder/'index.html','Matched local liquidus predictions','Sparse training points, held-out compositions, source-inclusive local uncertainty and explicit failed-prediction counts. Both full and observed-temperature views are available.',links)


def energy_figures(out,energy,observations):
    folder=out/'interaction_functions';folder.mkdir(exist_ok=True);links=[]
    if energy.empty:
        page(folder/'index.html','Interaction-energy functions','No energy-function records were exported.',[]);return
    for system,g in energy.groupby('system',sort=True):
        fig,axes=plt.subplots(1,3,figsize=(18,5.5),layout='constrained')
        train=observations[observations.system.eq(system)&observations.sparse_train]
        for direction in [12,21]:
            ax=axes[0 if direction==12 else 1]
            for model,(label,color) in MODELS.items():
                a=g[g.model.eq(model)].sort_values('T_K')
                field='energy'+str(direction)
                if a.empty or field+'_mean' not in a:continue
                ax.plot(a.T_K,a[field+'_mean'],color=color,lw=1.7,label=label)
                ax.fill_between(a.T_K,a[field+'_lower95'],a[field+'_upper95'],color=color,alpha=.13)
            if len(train):ax.axvspan(train.T_K.min(),train.T_K.max(),color='gray',alpha=.1,label='Sparse training T span')
            ax.set(xlabel='Temperature / K',ylabel=f'Delta g{direction} / (J/mol)',title=f'Ordered interaction energy {direction}');ax.grid(alpha=.2);ax.legend(fontsize=6.8)
        for model,(label,color) in MODELS.items():
            a=g[g.model.eq(model)].sort_values('T_K')
            if len(a) and 'energy_direction_correlation' in a:axes[2].plot(a.T_K,a.energy_direction_correlation,color=color,label=label)
        axes[2].axhline(0,color='gray',lw=.7);axes[2].set(xlabel='Temperature / K',ylabel='Directional energy correlation',ylim=(-1.05,1.05),title='Local uncertainty correlation');axes[2].grid(alpha=.2);axes[2].legend(fontsize=6.8)
        fig.suptitle(system+'\nConstant interaction energy is the hybrid prior mean; posterior energies are not independently measured quantities',fontsize=11)
        fig.supxlabel('Intervals condition on the specified finite GP basis, fixed kernel settings, local posterior approximation and source-property assumptions.',fontsize=9)
        name=slug(system)+'.png';fig.savefig(folder/name,dpi=135);plt.close(fig);links.append((system,name))
    page(folder/'index.html','Interaction-energy functions and identifiability','Ordered directions, the constant-energy baseline and local directional correlation. Training support is marked; outside-support interpretation is prior dependent.',links)


def diagnostic_figures(out,summary,thermo,cost):
    folder=out/'diagnostic_figures';folder.mkdir(exist_ok=True);links=[]
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    for ax,role in zip(axes,['train','validation']):
        a=summary[summary.role.eq(role)&summary.partition.eq('composition_test')]
        for model,(label,color) in MODELS.items():
            g=a[a.model.eq(model)]
            if len(g):ax.plot([.5,.9,.95],[g['coverage_'+str(k)].iloc[0] for k in [50,90,95]],'-o',color=color,label=label)
        ax.plot([.45,1],[.45,1],'k:',lw=1);ax.set(xlabel='Nominal predictive interval probability',ylabel='Empirical coverage',xlim=(.45,1),ylim=(0,1.03),title=role+' systems: held-out compositions');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Predictive coverage includes source observation noise; invalid predictions count as uncovered',fontsize=12)
    fig.savefig(folder/'predictive_coverage.png',dpi=140);plt.close(fig);links.append(('Predictive calibration','predictive_coverage.png'))
    thermos=[]
    if len(thermo):
        for model,g in thermo.groupby('model'):
            thermos.append(dict(model=model,grid_records=len(g),maximum_abs_Gibbs_Duhem_residual=g.max_abs_Gibbs_Duhem_residual.max(),median_abs_Gibbs_Duhem_residual=g.max_abs_Gibbs_Duhem_residual.median(),minimum_gmix_curvature=g.min_gmix_curvature.min(),mean_finite_gamma_fraction=g.finite_gamma_fraction.mean()))
    ts=pd.DataFrame(thermos);ts.to_csv(out/'thermodynamic_summary.csv',index=False)
    if len(ts):
        fig,axes=plt.subplots(1,3,figsize=(16,5.5),layout='constrained')
        order=[m for m in MODELS if m in set(ts.model)];t=ts.set_index('model').loc[order]
        colors=[MODELS[m][1] for m in order];labels=[MODELS[m][0].replace(': ','\n') for m in order]
        axes[0].bar(range(len(t)),np.maximum(t.maximum_abs_Gibbs_Duhem_residual,1e-16),color=colors);axes[0].set_yscale('log');axes[0].set_ylabel('Maximum absolute Gibbs--Duhem residual')
        axes[1].bar(range(len(t)),t.minimum_gmix_curvature,color=colors);axes[1].axhline(0,c='black',lw=.7);axes[1].set_ylabel('Minimum liquid mixing curvature (stored units)')
        axes[2].bar(range(len(t)),t.mean_finite_gamma_fraction,color=colors);axes[2].set_ylabel('Finite activity fraction');axes[2].set_ylim(0,1.05)
        for ax in axes:ax.set_xticks(range(len(t)),labels,rotation=45,ha='right',fontsize=7);ax.grid(axis='y',alpha=.2)
        fig.suptitle('Mathematical thermodynamic diagnostics on the exported grid\nNegative liquid curvature can indicate a phase-instability region; it is not itself a Gibbs--Duhem violation.',fontsize=11)
        fig.savefig(folder/'thermodynamic_diagnostics.png',dpi=135);plt.close(fig);links.append(('Thermodynamic diagnostics','thermodynamic_diagnostics.png'))
    if len(cost):
        fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained');a=cost.set_index('model')
        order=[m for m in MODELS if m in a.index];colors=[MODELS[m][1] for m in order];labels=[MODELS[m][0] for m in order]
        for ax,field,title in [(axes[0],'mean_fit_seconds','Mean fitting time / s'),(axes[1],'mean_prediction_seconds','Mean prediction time / s')]:
            if field in a:ax.barh(range(len(order)),a.loc[order,field],color=colors)
            ax.set_yticks(range(len(order)),labels,fontsize=8);ax.set_xlabel(title);ax.grid(axis='x',alpha=.2)
        fig.suptitle('Measured computation cost in this run; model and root-solver costs are included as recorded',fontsize=11)
        fig.savefig(folder/'computational_cost.png',dpi=135);plt.close(fig);links.append(('Computation cost','computational_cost.png'))
    page(folder/'index.html','Calibration, thermodynamics and computation','Finite local approximation; coverage is descriptive on a small retrospective panel, not a population calibration guarantee.',links)
    return ts


def write_report(out,points,summary,matched,cost,thermo,diagnostics,observations,excluded,protocol):
    test=summary[summary.partition.eq('composition_test')]
    identcols=[c for c in ['model','models','optimizer_success_fraction','mean_data_rank','mean_n_parameters','mean_n_observations','mean_n_pure_latents','max_posterior_condition_number','max_posterior_clipping_fraction','mean_fit_seconds','mean_prediction_seconds'] if c in cost]
    meta=json.loads((out/'inputs/metadata.json').read_text())
    ntrain=int((observations.role.eq('train')&observations.sparse_train).sum());ntest=int((observations.role.eq('train')&~observations.sparse_train).sum())
    text='# Stage 1: temperature-dependent Gaussian-process NRTL interaction energies\n\n'
    text+=f'This stage uses identical sparse training and composition-heldout data for six models in {observations[observations.stage1_use].system.nunique()} development mixtures. The 14 frozen training systems contribute {ntrain} fitting observations and {ntest} composition-heldout observations; three validation systems contribute 12 and 13 respectively. The four primary outer mixtures and separate challenges remain outside this stage. A local validation-mixture fit consumes its sparse target-mixture labels and is not zero-shot chemical-system validation.\n\n'
    text+='## Model and fitting methodology\n\nThe hybrid defines two ordered interaction energies, delta_g12(T) and delta_g21(T), with constant-interaction-energy NRTL as the prior mean and tau_ij(T)=delta_g_ij(T)/(R*T). The mean energies are jointly fitted latent quantities, not known physical constants. The initial finite-rank RBF GP has six basis nodes, fixed amplitude 2000 J/mol and fixed temperature length 100 K. Standard NRTL activity equations are appropriate here because the interaction energies depend on temperature but not composition. Pure melting properties with supported source spreads enter as local binary-mixture nuisance variables; their effects couple the two branches. Refer to protocol.json for the exact kernel, prior, parameter bounds, finite representation, scaling and optimizer configuration.\n\n'
    text+='Baselines are constant-tau NRTL, constant-interaction-energy NRTL, temperature-dependent NRTL with quadratic interaction energies (seven parameters including alpha), and independently modeled direct ln-gamma GP(x) and GP(x,T). The direct GP baselines are newly fitted on the matched rows using the finite-rank construction; they are not copies of earlier all-data exact GP fits. Differences therefore concern the declared architectures and priors, not an exact replay of every historical software implementation. Existing Code 11, prior NRTL fits and GP outputs remain preserved.\n\n'
    text+='The nonlinear likelihood uses a Kelvin-scaled SLE chemical-potential residual with the scale frozen as R*Tobs^2/Hsource on training observations. It does not include dln(gamma)/dT in that scaling, so it is a temperature-residual proxy rather than an exact likelihood of solved liquidus temperatures. This approximation can matter particularly when interaction functions vary strongly with T; calibration is assessed on temperatures obtained by solving the SLE equations, not on the proxy residual alone. Priors regularize the otherwise weakly identified functions and nuisance properties. No held-out T enters fitting, kernel scaling, the prediction query or root selection.\n\n'
    text+='Prediction solves for unknown temperature from composition, the trained functions and given pure properties. A direct GP(x,T) is evaluated inside that root solve, not at the observed held-out temperature. The stored central curve evaluates central parameters; the propagated median and intervals are nonlinear transforms of local draws and may differ. Multi-root and finite-draw diagnostics must accompany phase accuracy. Lower liquidus continuations are not evidence of an additional stable phase.\n\n'
    text+='## Uncertainty assumptions\n\nThere are 64 local Gauss--Newton/Laplace-approximation draws per model, jointly propagating latent interaction functions and eligible pure-property variables within each binary fit. Source-supported mixture-temperature scales are used, with the preserved conservative u(T)<1 K to Gaussian SD=1 K proxy and the separate 0.1 K numerical floor. No arbitrary 2 K variance is added. Missing physical SD stays unassigned and conditionally fixed. Some selected fusion properties are SLE-derived; source flags and citations remain in inputs/pure_properties.csv. Tm/fusion covariance and source-wide measurement covariance are unavailable. Local mixture posteriors are not a global joint cross-mixture pure-property posterior.\n\n'
    text+='Latent phase envelopes condition on the finite GP representation and fixed kernel settings. Predictive intervals additionally include the observation-noise treatment recorded in the runner, so coverage comparisons use predictive rather than latent intervals. Hyperparameter uncertainty, model discrepancy and nonlocal posterior modes are not fully represented. Clipped local Gaussian draws can distort intervals near bounds. No MCMC or variational inference is used. Coverage and proper scores are descriptive on a small historically exposed panel; these are not validated posterior credible intervals or population calibration guarantees.\n\n'
    text+='## Matched predictive accuracy and calibration\n\nThe next table separates chemical-system role and information partition. Metrics use identical observations across models. Complete-mixture macro errors require every prediction to be finite with at least 90% valid draws. Coverage denominators include all held-out points, with invalid predictions counted as uncovered. NLPD/CRPS availability is reported; no failure receives a zero error.\n\n'+table(test)+'\n\n'
    text+='The matched complete-mixture subset below uses the intersection of eligible systems across all six models within each role/partition; it must be read alongside completeness rather than replacing the full failure counts.\n\n'+table(matched[matched.partition.eq('composition_test')])+'\n\n'
    text+='## Identifiability and computational cost\n\n'+table(cost[identcols])+'\n\n'
    text+='Each mixture has only four sparse SLE fitting observations. Two free interaction-energy functions cannot be uniquely recovered from such observations without strong prior information, even when predicted liquidus temperatures are close. Data rank is compared with the full local parameter dimension, which may include pure-property nuisance variables. Prior curvature can make the posterior numerically invertible without adding independent experimental information. Directional interaction correlations, prior-supported extrapolation, Hessian condition and draw clipping identify these limitations but do not establish physical uniqueness. Jointly fitting a constant-energy mean also allows confounding between that mean and a slowly varying GP residual.\n\n'
    text+='Measured fitting and prediction times are implementation- and hardware-specific. Reported times include the finite representation and nonlinear root calculations as recorded, not merely a kernel evaluation. A faster or narrower model is not necessarily more accurate or better calibrated.\n\n'
    text+='## Thermodynamic consistency\n\n'+table(thermo)+'\n\n'
    text+='At fixed T the NRTL models with T-only interactions derive from a common excess Gibbs energy and retain the conventional Gibbs--Duhem identity and pure limits. Independent direct activity GPs need not satisfy that identity. Numerical thermodynamic diagnostics do not prove physical correctness, stable liquid free energy or unique SLE roots. Negative liquid mixing curvature can be a liquid-instability signal and is distinct from a Gibbs--Duhem violation. Composition-dependent interactions will require differentiating the full excess Gibbs energy, including the interaction-function composition derivatives; directly inserting GP(x) energies into conventional activity formulas is not the next-stage construction.\n\n'
    text+='## Scope, limitations and next stage\n\nThe sparse split preserves the historical two observations nearest each branch-composition midpoint. Historical branch assignments and quality screening used full literature data, so this is a retrospective within-mixture feasibility comparison. The 30 latest minimum observations remain excluded, with no invented solid assignment; those for the displayed mixtures are contextual gray crosses. Held-out chemical systems remain unopened for this stage. Good composition-heldout performance is not evidence of generalization to unseen mixtures, and the local models contain no molecular descriptors.\n\n'
    text+='Read STAGE_DECISION.md before extending the architecture. The main methodological priorities are valid solved-temperature predictions, calibration under a justified temperature likelihood, and evidence about identifiability. A richer model should not be selected solely for smaller gamma residuals or more attractive in-sample curves. Literature novelty and cross-mixture claims are separate questions documented in the stage-zero review.\n\n'
    text+='[Liquidus figures](phase_diagrams/index.html) | [Interaction functions](interaction_functions/index.html) | [Calibration and computation](diagnostic_figures/index.html) | [Point predictions](point_predictions.csv) | [Diagnostics](model_diagnostics.csv) | [Protocol](protocol.json)\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    # Stage recommendations are based only on development composition-heldout rows.
    g=test[test.role.eq('train')&test.model.eq('gp_T')]
    b=test[test.role.eq('train')&test.model.eq('constant_energy')]
    ready=False;reason='Required model summary is unavailable.'
    if len(g) and len(b):
        gg=g.iloc[0];bb=b.iloc[0]
        finite=gg.mean_valid_fraction>=.95 and gg.complete_mixtures>=.9*gg.n_mixtures
        accuracy=np.isfinite(gg.macro_RMSE_K) and np.isfinite(bb.macro_RMSE_K) and gg.macro_RMSE_K<=1.25*bb.macro_RMSE_K
        calibration=gg.coverage_95>=.70
        ready=bool(finite and accuracy and calibration)
        reason=f'Hybrid development macro RMSE={gg.macro_RMSE_K:.4g} K; constant-energy={bb.macro_RMSE_K:.4g} K; mean valid fraction={gg.mean_valid_fraction:.4g}; complete mixtures={int(gg.complete_mixtures)}/{int(gg.n_mixtures)}; 95% predictive coverage={gg.coverage_95:.4g}.'
    decision='# Stage 1 decision and stage 2 prerequisites\n\n'
    decision+=('**Proceed only to a small, separately documented composition-dependent excess-Gibbs pilot.**' if ready else '**Resolve the stage-one prediction/calibration limitations before treating a richer composition/descriptor model as an improvement.**')+'\n\n'+reason+'\n\n'
    decision+='The transparent screening rule for this report is: at least 95% mean valid draws, at least 90% complete development mixtures, hybrid macro RMSE no more than 1.25 times the constant-energy baseline, and at least 70% empirical coverage for the nominal 95% predictive interval. These thresholds are descriptive triage, not tuned scientific acceptance criteria or evidence of correct calibration. They do not select a final model, and no outer-system score is used.\n\n'
    decision+='The temperature-only model is scientifically implementable, but four points per mixture leave its directional functions prior dependent. Before any performance claim, examine interaction correlation, rank, prior sensitivity and root choices, and assess whether the Kelvin-scaled equilibrium residual should be replaced by a likelihood on solved temperatures with the correct temperature sensitivity. Correct kernel amplitude/length choices must be made without looking at outer test outcomes.\n\n'
    decision+='The next mathematical construction is f(x,T)=G^E/(RT), followed by ln(gamma1)=f+(1-x)*df/dx and ln(gamma2)=f-x*df/dx. All GP composition derivatives must be included. Use ordered target/partner descriptors with component-order consistency; begin with identity-only and descriptor alternatives on the same frozen data. A limited feasibility pilot may still be justified when this triage fails, but it must be labeled exploratory and cannot repair stage-one calibration evidence by assumption.\n\n'
    decision+='Descriptor transfer development must retain the 14 training / 3 validation chemical-system roles. Only after architecture/configuration is locked may train+validation be refitted and the four primary retrospective outer systems evaluated. The cold-component, conditional-property and legacy challenges stay separate. No claim of unseen-mixture generalization is supported by the present stage.\n'
    (out/'STAGE_DECISION.md').write_text(decision,encoding='utf-8')
    return ready


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT);args=parser.parse_args();out=args.output.resolve()
    if ROOT not in out.parents:raise ValueError('Hybrid figures must stay inside Eutectics')
    points=pd.read_csv(out/'point_predictions.csv');curves=pd.read_csv(out/'curves.csv');diagnostics=pd.read_csv(out/'model_diagnostics.csv')
    energy=pd.read_csv(out/'interaction_functions.csv');thermo=pd.read_csv(out/'thermodynamic_diagnostics.csv')
    observations=pd.read_csv(out/'inputs/observations.csv');excluded=pd.read_csv(out/'inputs/excluded_minima.csv')
    observations['sparse_train']=truth(observations.sparse_train);observations['stage1_use']=truth(observations.stage1_use)
    protocol=json.loads((out/'protocol.json').read_text()) if (out/'protocol.json').exists() else {}
    if not set(points.model)<=set(MODELS):raise ValueError('Unknown model in results')
    if set(points.system)-set(observations[observations.stage1_use].system):raise ValueError('An outer chemical system entered stage-one predictions')
    points,summary,bysystem,matched,cost=score_tables(out,points,diagnostics)
    phase_figures(out,points,curves,observations,excluded,diagnostics)
    energy_figures(out,energy,observations)
    ts=diagnostic_figures(out,summary,thermo,cost)
    ready=write_report(out,points,summary,matched,cost,ts,diagnostics,observations,excluded,protocol)
    page(out/'index.html','Stage 1: GP(T) interaction-energy NRTL','Matched sparse fits and held-out compositions in development systems. No descriptor transfer claim or outer-system model selection.',[
        ('Liquidus phase diagrams: full and observed-temperature views','phase_diagrams/index.html'),('Interaction-energy functions and directional correlation','interaction_functions/index.html'),
        ('Calibration, thermodynamics and computation','diagnostic_figures/index.html'),('Methodology, results and limitations','REPORT.md'),('Stage decision and prerequisites','STAGE_DECISION.md'),
        ('All accuracy and calibration summaries','summary_scores.csv'),('Matched complete-mixture scores','matched_complete_mixture_scores.csv'),('Cost and identifiability','cost_and_identifiability_summary.csv'),
        ('Per-observation predictions','point_predictions.csv'),('Per-model diagnostics','model_diagnostics.csv'),('Authoritative numerical protocol','protocol.json')])
    (out/'PLOTS_COMPLETED.json').write_text(json.dumps(dict(phase_figures=len(list((out/'phase_diagrams').glob('*.png'))),energy_figures=len(list((out/'interaction_functions').glob('*.png'))),diagnostic_figures=len(list((out/'diagnostic_figures').glob('*.png'))),stage_gate_ready_for_limited_pilot=ready),indent=2),encoding='utf-8')
    print(summary[summary.partition.eq('composition_test')].to_string(index=False),flush=True);print('STAGE ONE PLOTS COMPLETE',out,flush=True)


if __name__=='__main__':main()
