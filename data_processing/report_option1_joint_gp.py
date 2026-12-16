"""Figures, exact log-Gaussian property marginals and controlled update assessment."""
import argparse,json,pickle,sys,warnings,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.joint_pure_activity_gp import JointPureActivityGP,condition_log_property
from models.hybrid_sle_prediction import solve_liquidus
from data_processing.run_partner_sharing_study import slug,write_index
from data_processing.run_mixture_generalization_assessment import md_table
COLORS={'A_no_feedback':'tab:blue','B_joint_direct':'tab:orange','B_joint_GE':'tab:green'}
LABELS={'A_no_feedback':'A: no feedback (linear-response control)','B_joint_direct':'B: joint direct-activity GP','B_joint_GE':'B: joint GE/NRTL GP'}
def dump(p,v):p.write_text(json.dumps(v,indent=2,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a)))
def moments(model):
    n=model.latent_count;mu=model.pure_log_mean+model.pure_L@model.map[n:];C=model.pure_L@model.covariance[n:,n:]@model.pure_L.T
    return mu,(C+C.T)/2

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();out=args.output.resolve()
    if ROOT not in out.parents:raise ValueError('Output must remain inside Eutectics')
    figs=out/'figures';figs.mkdir(exist_ok=True);phasefolder=figs/'phase_diagrams';phasefolder.mkdir(exist_ok=True)
    frame=pd.read_csv(out/'inputs/mixture_observations.csv');audit=pd.read_csv(out/'inputs/pure_source_audit.csv');points=pd.read_csv(out/'points.csv');curves=pd.read_csv(out/'curves.csv');models={};property_rows=[];diagnostics=[]
    for name in COLORS:
        with (out/name/'model.pkl').open('rb') as f:m=pickle.load(f)
        models[name]=m;mu,C=moments(m);np.save(out/name/'pure_log_posterior_covariance.npy',C)
        d=m.record;diagnostics.append(dict(model=name,success=d['success'],objective=d['objective'],nfev=d['nfev'],n_parameters=len(m.map),data_rank=np.linalg.matrix_rank(m.data_jacobian),fit_seconds=d.get('fit_seconds',np.nan),prediction_seconds=d.get('prediction_seconds',np.nan),maximum_absolute_whitened_pure_MAP=float(abs(m.map[m.latent_count:]).max()),uncertainty=d['uncertainty_method']))
        for i,key in enumerate(m.keys):
            for t,prop in enumerate(['Tm_K','Hfus_J_per_mol']):
                j=2*i+t;sd=np.sqrt(max(0,C[j,j]));q=np.exp(mu[j]+np.array([-1.95996398454,0,1.95996398454])*sd)
                truth=audit[(audit.primary_key.eq(key))&audit.task.eq(t)&audit.reason.eq('withheld_urea_property_for_recovery_assessment')]
                property_rows.append(dict(model=name,primary_key=key,property=prop,prior_median=float(np.exp(m.pure_log_mean[j])),posterior_median=q[1],lower95=q[0],upper95=q[2],heldout_source_mean=truth.value.mean() if len(truth) else np.nan,heldout_source_SD=truth.value.std(ddof=1) if len(truth)>1 else np.nan,n_heldout_source_records=len(truth),covered_source_mean=bool(q[0]<=truth.value.mean()<=q[2]) if len(truth) else None,absolute_error_source_mean=abs(q[1]-truth.value.mean()) if len(truth) else np.nan))
    pd.DataFrame(diagnostics).to_csv(out/'model_diagnostics.csv',index=False);properties=pd.DataFrame(property_rows);properties.to_csv(out/'pure_property_predictions.csv',index=False)
    for name in COLORS:properties[properties.model.eq(name)].to_csv(out/name/'pure_property_predictions.csv',index=False)
    scores=[];per=[]
    for (name,part),g in points.groupby(['model','partition']):
        rr=[]
        for system,a in g.groupby('system'):
            error=a.error_K.to_numpy();complete=np.isfinite(error).all();rmse=float(np.sqrt(np.mean(error**2))) if complete else np.nan;rr.append(rmse)
            per.append(dict(model=name,partition=part,system=system,RMSE_K=rmse,n_points=len(a),complete=complete,coverage95=a.covered95.mean()))
        scores.append(dict(model=name,partition=part,n_mixtures=len(rr),n_complete_mixtures=int(np.isfinite(rr).sum()),n_points=len(g),macro_RMSE_K=float(np.mean(rr)) if np.isfinite(rr).all() else np.nan,coverage95=g.covered95.mean(),mean_valid_fraction=g.valid_fraction.mean(),MAE_K=g.error_K.abs().mean(),mean_interval_width_K=(g.upper95_K-g.lower95_K).mean()))
    scores=pd.DataFrame(scores);scores.to_csv(out/'scores.csv',index=False);pd.DataFrame(per).to_csv(out/'per_mixture_scores.csv',index=False)
    links=[];focused_links=[];excluded=pd.read_csv(ROOT/'data/benchmarks/sle_v1/inputs/excluded_minima.csv')
    for system,g in curves.groupby('system'):
        fig,ax=plt.subplots(figsize=(12,7),layout='constrained')
        for name,a in g.groupby('model'):
            a=a.sort_values('x1');ax.plot(a.x1,a.median_K,c=COLORS[name],label=LABELS[name]);ax.fill_between(a.x1,a.lower95_K,a.upper95_K,color=COLORS[name],alpha=.12)
        obs=points[(points.system.eq(system))&points.model.eq('B_joint_direct')]
        for part,marker,color,label in [('sparse_training','o','black','Training SLE observations'),('heldout_composition','^','red','Held-out compositions'),('zero_shot_validation','x','black','Unseen validation mixture')]:
            a=obs[obs.partition.eq(part)]
            if len(a):ax.scatter(a.x1,a.T_observed_K,marker=marker,c=color,s=35,zorder=10,label=label)
        e=excluded[excluded.system.eq(system)];ax.scatter(e.x1,e.T_K,marker='X',color='gray',s=45,label='Excluded minimum (not fitted)')
        ax.set(title=system+'\nCorrelated MTGPR pure-property prior; urea pure targets withheld',xlabel='Component-1 mole fraction',ylabel='Temperature / K',xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.supxlabel('Medians and approximate central 95% model intervals; no independent pure values from this mixture are used as pseudo-observations.',fontsize=8)
        name=slug(system)+'.png';fig.savefig(phasefolder/name,dpi=140);links.append((system+' (full uncertainty range)',name))
        # Retain the full-range plot and provide a clearly marked data-range view.
        low=float(obs.T_observed_K.min());high=float(obs.T_observed_K.max());pad=max(15.,.25*(high-low))
        ax.set_ylim(low-pad,high+pad);ax.set_title(system+'\nData-range view: uncertainty extending outside these axes is clipped')
        focused='focused_'+name;fig.savefig(phasefolder/focused,dpi=140);plt.close(fig);focused_links.append((system+' (data-range view)',focused))
    write_index(phasefolder/'index.html','Option 1 joint pure/activity phase diagrams','Same mixture training/test rows for all three methods; curves include joint property and mixture-function uncertainty. Data-range views clip intervals at the axes; full-range views retain them.',focused_links+links)
    urea=properties[properties.n_heldout_source_records.gt(0)];ureakey=urea.primary_key.iloc[0]
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for t,(prop,unit,factor) in enumerate([('Tm_K','K',1.),('Hfus_J_per_mol','kJ/mol',.001)]):
        ax=axes[t];g=urea[urea.property.eq(prop)].set_index('model');mean=g.heldout_source_mean.iloc[0]*factor;sd=g.heldout_source_SD.iloc[0]*factor
        ax.axhline(mean,c='black',ls='--',label='Withheld-source mean');ax.axhspan(mean-sd,mean+sd,color='gray',alpha=.2,label='Between-source SD (not CI of mean)')
        for i,name in enumerate(COLORS):
            a=g.loc[name];ax.errorbar([i],[a.posterior_median*factor],yerr=np.array([[a.posterior_median-a.lower95],[a.upper95-a.posterior_median]])*factor,fmt='o',color=COLORS[name],capsize=4)
        ax.set_xticks(range(3),['A: no feedback','B: direct GP','B: GE GP']);ax.set(ylabel=prop+' / '+unit,title='Urea: all pure targets hidden during fitting');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.savefig(figs/'urea_pure_property_recovery.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for ax,(name,m) in zip(axes,models.items()):
        _,C=moments(m);s=np.sqrt(np.diag(C));corr=C/np.maximum(s[:,None]*s[None,:],1e-20);im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');ax.set(title=LABELS[name],xlabel='Interleaved compound Tm/Hfus index',ylabel='Interleaved compound Tm/Hfus index');fig.colorbar(im,ax=ax)
    fig.savefig(figs/'joint_property_correlations.png',dpi=140);plt.close(fig)
    # Save reproducible complete posterior states for one-SLE and one-pure update.
    updates=out/'updates';updates.mkdir(exist_ok=True);m0=models['B_joint_direct'];train=m0.frame.copy();actions=json.loads((out/'update_actions.json').read_text());act=actions['SLE_action'];initial=train[~(train.system.eq(act['system'])&train.source_row.eq(act['source_row']))]
    prior=np.load(out/'pure_prior.npz');mu=prior['mean_log'];C=prior['cov_log'];keys=prior['keys'].tolist();pairs=m0.pairs
    new=actions['pure_Tm_action'];j=2*keys.index(ureakey);mu2,C2=condition_log_property(mu,C,j,new['value'],new['source_sd'] if new['source_sd'] is not None else np.nan,.1)
    update_models={}
    for name,training,mm,CC in [('before_new_SLE',initial,mu,C),('after_new_SLE',train,mu,C),('after_one_new_pure_Tm',train,mu2,C2)]:
        path=updates/(name+'.pkl')
        if path.exists():
            with path.open('rb') as f:m=pickle.load(f)
        elif name=='after_new_SLE':m=m0
        else:m=JointPureActivityGP(training,keys,mm,CC,pairs,True).fit(max_nfev=350)
        with path.open('wb') as f:pickle.dump(m,f)
        update_models[name]=m
    urows=[]
    for name,m in update_models.items():
        mm,CC=moments(m);idx=2*keys.index(ureakey)
        row=dict(stage=name,n_mixture_observations=len(m.frame),urea_Tm_median=np.exp(mm[idx]),urea_Hfus_median=np.exp(mm[idx+1]),urea_Tm_log_variance=CC[idx,idx],urea_Hfus_log_variance=CC[idx+1,idx+1],total_pure_log_covariance_trace=np.trace(CC),success=m.record['success'])
        for field,k in [('Tm',idx),('Hfus',idx+1)]:row['urea_'+field+'_lower95']=np.exp(mm[k]-1.95996398454*np.sqrt(CC[k,k]));row['urea_'+field+'_upper95']=np.exp(mm[k]+1.95996398454*np.sqrt(CC[k,k]))
        urows.append(row)
    updates_table=pd.DataFrame(urows);updates_table.to_csv(out/'update_demo.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,field,factor in [(axes[0],'Tm',1.),(axes[1],'Hfus',.001)]:
        y=updates_table['urea_'+field+'_median'].to_numpy()*factor;lo=updates_table['urea_'+field+'_lower95'].to_numpy()*factor;hi=updates_table['urea_'+field+'_upper95'].to_numpy()*factor
        ax.errorbar(range(3),y,yerr=[y-lo,hi-y],fmt='o-',capsize=4);ax.set_xticks(range(3),['Before SLE','+ one SLE','+ one pure Tm']);ax.set(ylabel='Urea '+field+(' / K' if field=='Tm' else ' / (kJ/mol)'),title='One observation updates the coupled posterior');ax.grid(alpha=.2)
    fig.savefig(figs/'single_observation_update.png',dpi=150);plt.close(fig)
    system=act['system'];target=frame[frame.system.eq(system)];x=np.unique(np.r_[np.linspace(0,1,61),target.x1]);fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
    for name,m in update_models.items():
        pp=solve_liquidus(m.view(system),x,m.sample(32,20261216),m.frame.T_K.to_numpy())['sample_stable']
        with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);q=np.nanquantile(pp,[.025,.5,.975],axis=0)
        good=np.isfinite(pp).mean(0)>=.9;ax.plot(x,np.where(good,q[1],np.nan),label=name);ax.fill_between(x,q[0],q[2],where=good,alpha=.1)
    ax.scatter(target.x1,target.T_K,c='black',marker='x',label='Mixture observations (fit/evaluation roles in main figure)');ax.scatter([act['x1']],[act['T_K']],c='red',s=75,marker='*',label='The one added SLE observation');ax.set(title=system+'\nControlled posterior updates; no acquisition algorithm or test-row selection',xlabel='Component-1 mole fraction',ylabel='Temperature / K');ax.grid(alpha=.2);ax.legend(fontsize=7);fig.savefig(figs/'single_observation_phase_update.png',dpi=150);plt.close(fig)
    thermo=pd.read_csv(out/'thermodynamics.csv').groupby('model').agg(max_GD_residual=('max_abs_Gibbs_Duhem_residual','max'),minimum_liquid_curvature=('min_gmix_curvature','min')).reset_index();thermo.to_csv(out/'thermodynamic_summary.csv',index=False)
    report='# Option 1: joint pure-property MTGPR and activity GP\n\n'
    report+='Reproduce the complete assessment from the Eutectics root with `python data_processing/run_option1_joint_gp.py --output data/output/20261216/option1_joint_gp --draws 32`. Existing cached fit states are reused. Regenerate figures and tables with `python data_processing/report_option1_joint_gp.py --output data/output/20261216/option1_joint_gp`. No unit-test suite was run.\n\n'
    report+='## Scope and implementation\n\nThis is a new joint hierarchical prototype, separate from the preserved legacy models. The pure layer is an exact two-task GP for log melting temperature [K] and log fusion enthalpy [J/mol], with a learned correlated task kernel and normalized Morgan count fingerprints. Formation enthalpy is absent. Original pure-source records are audited; explicit SLE-derived/inferred/estimated values are conservatively excluded from pure training. All urea pure records are withheld to assess whether mixture feedback recovers independent property information. Training uses 53 eligible pure records from 23 compounds. Missing reported SD remains unassigned; the pure GP also learns statistical task residual noise, explicitly distinct from supplied physical source uncertainty. Source correlations beyond the task/chemical kernel are not modeled.\n\n'
    report+='The full correlated pure posterior over the 17 active compounds is whitened and used once as the prior in the mixture model. Each compound property is shared across every partner. Joint inference adjusts both this property vector and activity-function values using SLE observations. No mixture-inferred property is added back as a pure measurement. Units are converted once to J/mol. Positive properties use exponentiated Gaussian log variables; posterior samples are not clipped. Hyperparameters of the pure GP are learned from permitted pure data only and frozen during mixture inference. Mixture kernel settings remain fixed.\n\n'
    report+='Three matched modes are shown: A_no_feedback preserves the MTGPR pure marginal while propagating a linearized conditional activity response; B_joint_direct infers pure values and a shared direct activity GP together; B_joint_GE infers pure values and composition-dependent NRTL energies whose complete excess Gibbs energy is differentiated. The direct model uses lnGamma=(1-own_x)^2*GP to enforce gamma=1 and zero first own-composition derivative at the pure limit. This boundary property alone does not enforce Gibbs-Duhem over the full mixture; the GE comparator does. This change in prior/boundary construction means older red-GP results are contextual rather than a matched numerical reproduction.\n\n'
    report+='## Frozen evaluation\n\nThe 14 training mixtures contribute 56 historical sparse observations (two per branch) and 63 held-out compositions; three unseen validation mixtures contribute 25 points. Every model uses identical rows. The four primary test systems remain untouched. Historical source properties and branch assignments were previously inspected, so this is retrospective evaluation. Urea recovery is a one-compound diagnostic, not broad validation of the pure predictor. Unknown liquidus temperatures are solved from compositions and posterior functions; observed test temperatures never enter prediction inputs. Minimum-temperature observations retain their previous exclusion.\n\n'+md_table(scores)+'\n\n'
    report+='## Pure-property recovery and identifiability\n\nIntervals below are analytic marginals of each approximate Gaussian log-property posterior; they are not noisy 32-draw property quantiles. The withheld source mean and between-source sample SD are reference summaries, not proven exact values or confidence intervals of a ground truth.\n\n'+md_table(urea.drop(columns=['primary_key']))+'\n\n'
    report+='The joint direct model improves liquidus predictions in this experiment but moves the hidden urea fusion enthalpy far below its withheld literature values. The GE model also underestimates it. Thus this run demonstrates computational feedback, not reliable recovery of physical properties. Better mixture fit cannot establish better pure-property inference. The endpoint can trade off against fusion slope and activity curvature where near-pure evidence is limited. Property uncertainty can become narrower around a biased explanation.\n\n'
    report+='## One-observation update demonstrations\n\n'+md_table(updates_table)+'\n\n'
    report+='The SLE action is a predetermined row from the original fitting partition, temporarily removed and then restored once; none of the 63 composition holdouts or 25 validation rows is acquired. The pure action supplies one withheld urea melting-temperature source, conditions the original pure-only prior, and refits the same raw SLE data once. Its unreported source SD uses only the explicit 0.1 K numerical tolerance for this demonstration, not a claimed experimental precision. Urea fusion enthalpy remains withheld. Saved update states allow reproducing both changes. Pure covariance comparisons use log-property coordinates; traces of whitened parameter covariance across changed priors are not comparable physical uncertainty measures.\n\n'
    report+='## Numerical and scientific limits\n\nThe SLE likelihood uses the inherited fixed-source Kelvin-scaled chemical-potential residual proxy, plus competing-solid undersaturation factors. It omits dlnGamma/dT and is not an exact likelihood on solved temperatures. The same approximation is used by all modes. Source mixture SDs and the 0.1 K numerical floor remain distinct; no extra 2 K physical variance is added. Bounds are removed from the new latent variables, so sampling does not silently clip a posterior at numerical limits; implausible values/root failures remain reportable.\n\n'
    report+='Joint uncertainty uses one-mode Gauss-Newton/Laplace approximation with fixed hyperparameters. The A control uses a linear-response cut approximation, which may be inaccurate for broad pure-property uncertainty; a nonlinear conditional-refit control is needed before a definitive superiority claim. Finite-rank mixture covariance Q omits k-Q uncertainty at new pairs. 32 phase samples provide preliminary intervals, not precise calibration estimates. No MCMC or variational inference is used. Source systematic errors, heat-capacity effects and unsupported solid phases are not modeled. Thermodynamic consistency alone does not enforce global phase stability.\n\n'+md_table(pd.DataFrame(diagnostics))+'\n\n'+md_table(thermo)+'\n\n'
    report+='## Recommendation\n\nOption 1 is now implemented and updates a shared distribution from either observation type. It is not ready to drive autonomous experiments: hidden fusion-enthalpy recovery fails and predictive intervals under-cover in key panels. Next assess an exact solved-temperature likelihood, stronger independently justified pure-property evidence, nonlinear conditional controls, and prior/identifiability sensitivity. Preserve the primary test panel until these issues are addressed. Do not change source observations to match inferred properties.\n\n'
    report+='[Phase diagrams](figures/phase_diagrams/index.html) | [Pure recovery](figures/urea_pure_property_recovery.png) | [Single-observation property update](figures/single_observation_update.png) | [Single-observation phase update](figures/single_observation_phase_update.png) | [Correlation matrices](figures/joint_property_correlations.png)\n'
    (out/'REPORT.md').write_text(report,encoding='utf-8');(out/'STAGE_DECISION.md').write_text('# Decision\n\nJoint Option 1 is implemented. Do not advance to autonomous acquisition or the reserved primary test panel: improved phase prediction is accompanied by incorrect hidden fusion-enthalpy inference and inadequate calibration. See REPORT.md for limits and next assessments.\n')
    write_index(out/'index.html','Option 1: joint pure-property and activity GP','New two-task MTGPR, matched feedback control, masked pure-property recovery and one-observation updates. Primary test panel untouched.',[('Methodology, results and recommendations','REPORT.md'),('All17 phase diagrams','figures/phase_diagrams/index.html'),('Hidden urea property recovery','figures/urea_pure_property_recovery.png'),('Single-observation property updates','figures/single_observation_update.png'),('Single-observation phase updates','figures/single_observation_phase_update.png'),('Joint property correlations','figures/joint_property_correlations.png'),('Prediction scores','scores.csv'),('Source audit','inputs/pure_source_audit.csv'),('Protocol','protocol.json'),('Stage decision','STAGE_DECISION.md')])
    dump(out/'COMPLETED.json',dict(option1_implemented=True,models=3,pure_targets=2,formation_included=False,phase_diagrams=len(links),sparse_mixture_training=56,heldout_compositions=63,zero_shot_validation=25,primary_test_used=False,updates=['one additional SLE point','one additional pure Tm measurement'],unit_tests_run=False))
    snap=out/'source_snapshot';shutil_module=__import__('shutil');shutil_module.copy2(Path(__file__),snap/Path(__file__).name)
    print(scores.to_string(index=False));print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
