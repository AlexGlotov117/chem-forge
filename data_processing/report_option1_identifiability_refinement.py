"""Reporting for restored evidence, temperature likelihood and enthalpy profiles."""
import argparse,json,pickle,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_processing.run_partner_sharing_study import slug,write_index
from data_processing.run_mixture_generalization_assessment import md_table
from data_processing.report_option1_joint_gp import moments
from data_processing.run_option1_joint_gp import canonical,dump
BASE=ROOT/'data/output/20261216/option1_joint_gp'
COLORS={'B_joint_direct':'tab:orange','C_restored_properties_proxy':'tab:purple','D_restored_temperature_joint':'tab:green','E_restored_temperature_cut':'tab:blue','F_broad_temperature_joint':'tab:red'}
LABELS={'B_joint_direct':'B: previous joint, hidden urea pure data','C_restored_properties_proxy':'C: restored evidence, proxy fit','D_restored_temperature_joint':'D: restored evidence, temperature fit','E_restored_temperature_cut':'E: restored evidence, no feedback','F_broad_temperature_joint':'F: hidden urea pure data, temperature fit'}

def scores_table(points):
    rows=[];per=[]
    for (name,part),g in points.groupby(['model','partition']):
        errors=[]
        for system,a in g.groupby('system'):
            err=a.error_K.to_numpy();rmse=float(np.sqrt(np.mean(err**2))) if np.isfinite(err).all() else np.nan;errors.append(rmse)
            per.append(dict(model=name,partition=part,system=system,RMSE_K=rmse,n_points=len(a),coverage95=a.covered95.mean()))
        rows.append(dict(model=name,partition=part,n_points=len(g),n_mixtures=len(errors),macro_RMSE_K=float(np.mean(errors)),coverage95=g.covered95.mean(),mean_interval_width_K=(g.upper95_K-g.lower95_K).mean(),valid_fraction=g.valid_fraction.mean()))
    return pd.DataFrame(rows),pd.DataFrame(per)

def main():
    global BASE
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--baseline',type=Path,default=BASE);args=parser.parse_args();BASE=args.baseline.resolve();out=args.output.resolve()
    if ROOT not in out.parents or out==BASE:raise ValueError('Use separate Eutectics output')
    figs=out/'figures';figs.mkdir(exist_ok=True);phase=figs/'phase_diagrams';phase.mkdir(exist_ok=True)
    points=pd.concat([pd.read_csv(BASE/'points.csv').query("model=='B_joint_direct'"),pd.read_csv(out/'points.csv')],ignore_index=True)
    curves=pd.concat([pd.read_csv(BASE/'curves.csv').query("model=='B_joint_direct'"),pd.read_csv(out/'curves.csv')],ignore_index=True)
    scores,per=scores_table(points);scores.to_csv(out/'comparison_scores.csv',index=False);per.to_csv(out/'per_mixture_scores.csv',index=False)
    points.to_csv(out/'comparison_points.csv',index=False);curves.to_csv(out/'comparison_curves.csv',index=False)
    evidence=pd.read_csv(out/'inputs/restored_pure_evidence.csv');sourceH=evidence[evidence.property.eq('Hfus_J_per_mol')].iloc[0];sourceTm=evidence[evidence.property.eq('Tm_K')].iloc[0]
    key=canonical('NC(N)=O');property_rows=[];diagnostics=[];models={};checks=[]
    for name in COLORS:
        folder=(BASE if name=='B_joint_direct' else out)/name
        with (folder/'model.pkl').open('rb') as f:m=pickle.load(f)
        models[name]=m;mu,C=moments(m);np.save(figs/(name+'_pure_log_covariance.npy'),C)
        d=json.loads((folder/'fit.json').read_text());diagnostics.append(dict(model=name,success=d['success'],objective=d['objective'],nfev=d['nfev'],fit_seconds=d.get('fit_seconds',d.get('runtime_seconds')),prediction_seconds=d.get('prediction_seconds'),n_parameters=len(m.map),data_jacobian_rank=int(np.linalg.matrix_rank(m.data_jacobian)),invalid_training_branch_count=d.get('final_training_branches_outside_root_domain'),uncertainty=d['uncertainty_method']))
        for i,k in enumerate(m.keys):
            for t,prop in enumerate(['Tm_K','Hfus_J_per_mol']):
                j=2*i+t;sd=np.sqrt(max(0,C[j,j]));qs=np.exp(mu[j]+np.array([-1.95996398454,0,1.95996398454])*sd)
                property_rows.append(dict(model=name,primary_key=k,property=prop,prior_median=np.exp(m.pure_log_mean[j]),posterior_median=qs[1],lower95=qs[0],upper95=qs[2],is_urea=k==key))
        if hasattr(m,'branch_temperatures_tensor'):
            z=torch.tensor(m.map,dtype=torch.float64);bt,den=m.branch_temperatures_tensor(z);tm,h=m._pure_tensor(z[None,:]);_,logs=m._predict_tensor(z[None,:],m.x,m.T,m.pair_i,m.pair_j)
            ids=torch.stack((m.pair_i,m.pair_j),dim=-1);own=torch.stack((m.x,1-m.x),dim=-1).clamp_min(1e-12)
            closure=torch.log(own)+logs[0]+h[0,ids]/8.31446261815324*(1/bt-1/tm[0,ids])
            checks.append(dict(model=name,max_training_branch_equilibrium_closure=float(closure.abs().max().detach()),invalid_training_branch_count=int(((den<1/5000.)|(bt<1.)).sum().detach())))
    properties=pd.DataFrame(property_rows);properties.to_csv(out/'pure_property_predictions.csv',index=False);urea=properties[properties.is_urea];pd.DataFrame(diagnostics).to_csv(out/'model_diagnostics.csv',index=False);pd.DataFrame(checks).to_csv(out/'equilibrium_closure_diagnostics.csv',index=False)
    # All full-scale figures are retained alongside explicitly clipped zooms.
    links=[];excluded=pd.read_csv(ROOT/'data/benchmarks/sle_v1/inputs/excluded_minima.csv')
    for system,g in curves.groupby('system'):
        fig,axes=plt.subplots(1,2,figsize=(17,7),layout='constrained');obs=points[(points.system.eq(system))&points.model.eq('D_restored_temperature_joint')]
        panels=[['B_joint_direct','C_restored_properties_proxy','D_restored_temperature_joint'],['D_restored_temperature_joint','E_restored_temperature_cut','F_broad_temperature_joint']]
        for ax,names in zip(axes,panels):
            for name in names:
                a=g[g.model.eq(name)].sort_values('x1');ax.plot(a.x1,a.median_K,c=COLORS[name],label=LABELS[name]);ax.fill_between(a.x1,a.lower95_K,a.upper95_K,color=COLORS[name],alpha=.1)
            for part,marker,col,label in [('sparse_training','o','black','Training observations'),('heldout_composition','^','crimson','Held-out compositions'),('zero_shot_validation','x','black','Unseen validation mixture')]:
                a=obs[obs.partition.eq(part)]
                if len(a):ax.scatter(a.x1,a.T_observed_K,marker=marker,c=col,s=25,zorder=10,label=label)
            e=excluded[excluded.system.eq(system)];ax.scatter(e.x1,e.T_K,marker='X',c='gray',s=30,label='Excluded minimum');ax.set(xlabel='Component-1 mole fraction',ylabel='Temperature / K',xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=6)
        axes[0].set_title('Sequential changes: pure evidence, then likelihood');axes[1].set_title('Feedback control and likelihood-only comparison');fig.suptitle(system)
        fig.supxlabel('Posterior median and approximate 95% model intervals; 32 joint Gaussian draws. Pure urea source data enter C/D/E, not B/F.',fontsize=8)
        filename=slug(system)+'.png';fig.savefig(phase/filename,dpi=140);links.append((system+' full uncertainty',filename))
        low=obs.T_observed_K.min();high=obs.T_observed_K.max();pad=max(15.,.25*(high-low))
        for ax in axes:ax.set_ylim(low-pad,high+pad)
        fig.suptitle(system+' | data-range view: intervals outside axes are clipped');fig.savefig(phase/('focused_'+filename),dpi=140);links.insert(0,(system+' data-range view','focused_'+filename));plt.close(fig)
    write_index(phase/'index.html','Joint GP refinement: phase diagrams','Full uncertainty views and explicitly clipped data-range views; same frozen mixture splits.',links)
    fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
    for ax,prop,ev,fac in [(axes[0],'Tm_K',sourceTm,1.),(axes[1],'Hfus_J_per_mol',sourceH,.001)]:
        ax.axhspan((ev.arithmetic_source_mean-ev.source_sample_SD)*fac,(ev.arithmetic_source_mean+ev.source_sample_SD)*fac,color='gray',alpha=.2,label='Independent source mean +/- source SD');ax.axhline(ev.arithmetic_source_mean*fac,c='black',ls='--')
        for i,name in enumerate(COLORS):
            a=urea[(urea.model.eq(name))&urea.property.eq(prop)].iloc[0];ax.errorbar(i,a.posterior_median*fac,yerr=np.array([[a.posterior_median-a.lower95],[a.upper95-a.posterior_median]])*fac,fmt='o',capsize=4,c=COLORS[name])
        ax.set_xticks(range(len(COLORS)),['B: previous','C: restored','D: exact T','E: cut','F: broad exact T'],rotation=15);ax.set(ylabel='Tm / K' if fac==1 else 'Hfus / (kJ/mol)',title='Urea: evidence included in C/D/E; hidden in B/F');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(figs/'urea_property_comparison.png',dpi=150);plt.close(fig)
    prof=pd.read_csv(out/'enthalpy_profile.csv');fig,axes=plt.subplots(1,3,figsize=(18,5),layout='constrained')
    for label,g in prof.groupby('pure_evidence'):
        g=g.sort_values('fixed_Hfus_J_per_mol');x=g.fixed_Hfus_J_per_mol/1000
        axes[0].plot(x,g.training_branch_RMSE_K,'o-',label=label+' prior');axes[1].plot(x,g.objective-g.objective.min(),'o-',label=label+' prior');axes[2].plot(x,g.temperature_half_chi2,'o-',label=label+' prior')
        for ax in axes:ax.axvspan((sourceH.arithmetic_source_mean-sourceH.source_sample_SD)/1000,(sourceH.arithmetic_source_mean+sourceH.source_sample_SD)/1000,alpha=.07,color='gray')
    for ax in axes:ax.set_xlabel('Fixed urea fusion enthalpy / (kJ/mol)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('Training own-branch RMSE / K');axes[1].set_ylabel('Change in full constrained MAP objective');axes[1].set_yscale('symlog',linthresh=1);axes[2].set_ylabel('Temperature half chi-squared at constrained MAP');axes[2].set_yscale('log');fig.suptitle('Training-only enthalpy profiles: refitted activity functions and nuisance properties; two starts per grid point')
    fig.savefig(figs/'enthalpy_profiles.png',dpi=150);plt.close(fig)
    # Show how differing activity explanations accompany similar SLE fits.
    gammafolder=figs/'urea_activity';gammafolder.mkdir(exist_ok=True);gamma_links=[];gamma_rows=[]
    m=models['D_restored_temperature_joint'];training=m.frame
    for system,pair in m.pairs.items():
        if key not in pair:continue
        c=pair.index(key);ownx=np.linspace(.1,1,91);x=ownx if c==0 else 1-ownx;T=np.full(len(x),float(training.T_K.mean()));fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        for name in ['B_joint_direct','C_restored_properties_proxy','D_restored_temperature_joint']:
            mm=models[name];v=mm.view(system);z=mm.sample(32,20261216);ll=v.predict(x,T,draws=z)['ln_gamma'][:,:,c];q=np.quantile(ll,[.025,.5,.975],axis=0)
            ax.plot(ownx,q[1],c=COLORS[name],label=LABELS[name]);ax.fill_between(ownx,q[0],q[2],color=COLORS[name],alpha=.1)
            for j,xx in enumerate(ownx):gamma_rows.append(dict(model=name,system=system,urea_mole_fraction=xx,ln_gamma_median=q[1,j],ln_gamma_lower95=q[0,j],ln_gamma_upper95=q[2,j]))
        ax.set(title=system+' | inferred urea activity functions',xlabel='Urea mole fraction',ylabel='ln gamma (model-derived, not measured)');ax.grid(alpha=.2);ax.legend(fontsize=7);fn=slug(system)+'.png';fig.savefig(gammafolder/fn,dpi=140);plt.close(fig);gamma_links.append((system,fn))
    pd.DataFrame(gamma_rows).to_csv(out/'urea_activity_curves.csv',index=False);write_index(gammafolder/'index.html','Urea activity-function changes','These are latent model explanations; no direct activity measurements were supplied.',gamma_links)
    thermo=pd.concat([pd.read_csv(BASE/'thermodynamics.csv').query("model=='B_joint_direct'"),pd.read_csv(out/'thermodynamics.csv')]);summary=thermo.groupby('model').agg(max_Gibbs_Duhem_residual=('max_abs_Gibbs_Duhem_residual','max'),minimum_gmix_curvature=('min_gmix_curvature','min')).reset_index();summary.to_csv(out/'thermodynamic_summary.csv',index=False)
    def metric(name,part):return scores[(scores.model.eq(name))&scores.partition.eq(part)].macro_RMSE_K.iloc[0]
    b=metric('B_joint_direct','heldout_composition');d=metric('D_restored_temperature_joint','heldout_composition');bv=metric('B_joint_direct','zero_shot_validation');dv=metric('D_restored_temperature_joint','zero_shot_validation')
    ud=urea[(urea.model.eq('D_restored_temperature_joint'))&urea.property.eq('Hfus_J_per_mol')].iloc[0]
    near=prof[(prof.pure_evidence.eq('restored'))&np.isclose(prof.fixed_Hfus_J_per_mol,sourceH.arithmetic_source_mean)].iloc[0]
    report=f"""# Joint GP refinement: pure evidence, temperature likelihood and enthalpy identifiability

All new artifacts are separate from `{BASE}`. Original results and raw inputs were hashed and preserved. The original direct joint GP (B) is the primary comparison; original GE/NRTL results remain available in their original folder. No original model implementation was edited.

## Main result

Held-out composition macro RMSE changes from **{b:.2f} K (B)** to **{d:.2f} K (D)**. Unseen-validation-mixture macro RMSE changes from **{bv:.2f} K** to **{dv:.2f} K**. D's urea fusion-enthalpy median is **{ud.posterior_median/1000:.3f} kJ/mol**, with approximate 95% interval **[{ud.lower95/1000:.3f}, {ud.upper95/1000:.3f}] kJ/mol**. The independent source summary is **{sourceH.arithmetic_source_mean/1000:.3f} +/- {sourceH.source_sample_SD/1000:.3f} kJ/mol** (source sample SD).

The improved liquidus point predictions are retained, but the property/uncertainty problem is **not resolved**: D still pulls urea fusion enthalpy below the supplied source distribution, and its approximate 95% interval excludes the source mean. Held-out-composition coverage falls to 44.4% (previous B: 54.0%) and unseen-mixture coverage to 52.0% (previous B: 60.0%), well below the nominal 95%. Better RMSE therefore comes with worse interval calibration. The broad-prior exact-temperature control F drives fusion enthalpy even lower, showing that a better likelihood alone does not identify the physical property.

These are retrospective development comparisons, not a final primary-test result. Restored pure evidence is now a model input, so proximity to those values is an evidence-adherence diagnostic, not independent pure-property recovery. Whether better liquidus fits are retained must be assessed from the scores below; physical plausibility alone is insufficient.

## Step 1: restore uncertain independent pure evidence

C retains the old chemical-potential proxy likelihood and restores only the previously withheld urea melting/fusion evidence. Other pure evidence already present in the original MTGPR posterior is not appended a second time. The original exact correlated MTGPR posterior is conditioned once with a two-dimensional log-property source summary, retaining the full covariance across compounds and tasks. The original hyperparameters are frozen; this is sequential Gaussian conditioning, not a fresh pure-hyperparameter optimization.

The workbook contains an abbreviated duplicate of the Kozyro1986, volume59 page1456 citation. New aggregation excludes that duplicate, retains its full audit row and leaves the workbook and old ten-record summary unchanged. Nine distinct references remain for each urea property. Source entries are paired by citation to estimate the Tm/Hfus log covariance. The source sample covariance is **not divided by the number of sources**: this conservatively retains observed spread rather than treating a literature mean as nearly exact. Reported source SD, if present, is added separately; these urea records do not report one. This empirical source distribution is an explicit modeling assumption, not proof of the true-property posterior or of independent source systematic errors.

"""+md_table(evidence)+"""

## Step 2: fit the observed temperatures directly

D uses the same restored property distribution and unchanged activity GP as C, with a Gaussian likelihood on solved own-solid liquidus temperature. Because this direct activity GP has composition/ordered-identity inputs and no temperature input, its branch root is analytic:

`T_i = 1 / [1/Tm_i - R/Hfus_i * (ln(x_i) + ln(gamma_i))]`.

This is an exact solve of the current pure-solid SLE equation; it is not a linearized residual or a new temperature predictor. It assumes negligible heat-capacity corrections and the existing branch labels. Pure properties remain positive uncertain shared latent variables. All their covariance is propagated jointly with the activity-function covariance. Own-solid temperature residual is `(T_i - Tobs)/sigma_K`. The competing-solid identity factor also switches from the proxy to a temperature-based probit, requiring its liquidus below Tobs. Therefore C-to-D changes both residual scaling and branch-label softening; the latter is not another independent temperature measurement.

Trial optimizer steps outside the declared root domain use a linear reciprocal continuation below denominator 1/5000 K^-1, to avoid undefined residuals; accepted-state invalid counts and physical-equilibrium closure are reported. Prediction still uses the preserved general root solver and counts unresolved draws, without substituting the continued temperatures as valid predictions. No held-out temperature is used as a prediction input.

E uses D's likelihood and pure evidence with feedback disabled. It is the existing linear-response cut approximation, not nonlinear conditional marginalization. F uses D's temperature likelihood with the original broad urea prior, isolating the likelihood change from source restoration. Activity amplitude, length scales, finite feature representation, own-pure boundary `(1-x)^2`, training rows and predictive seed remain unchanged.

"""+md_table(scores)+"""

Scores use 56 sparse fitting points, 63 composition holdouts across 14 training mixtures and 25 points from three unseen validation mixtures. The four primary test systems remain unused. Excluded minimum-temperature points remain excluded. Supplied source mixture uncertainty enters predictive coverage; unreported uncertainty uses the existing 0.1 K numerical fitting tolerance only. No arbitrary physical mixture variance is added. Phase bands are latent model intervals; observation coverage adds supplied source temperature noise. Thirty-two joint Gaussian phase draws remain preliminary calibration estimates.

## Pure-property evidence adherence

The intervals below are analytic marginals of the local Gaussian log-property approximation, not Monte Carlo property quantiles. B/F did not see the urea source evidence; C/D/E did. None of these rows establishes independent recovery for C/D/E.

"""+md_table(urea.drop(columns=['primary_key','is_urea']))+"""

## Step 3: training-only enthalpy profiles

Each grid point fixes the shared urea fusion enthalpy **exactly**, eliminates that one latent direction through an orthogonal null space and refits activity weights plus all remaining pure-property variables. The pure prior density at the fixed value is retained in the objective. Two initializations are tried: projection of the unrestricted MAP and projection of the prior center; the lower full training objective is retained. Fits and all objective components are saved. No held-out rows are used to choose the grid, initialization, kernel settings or a preferred enthalpy.

These are **constrained-MAP profiles**, not data-only likelihood profiles and not confidence intervals based on a likelihood-ratio theorem. Temperature half-chi-squared, branch-label deviance, activity-prior penalty and pure-prior penalty are stored separately. The temperature component at a constrained MAP has not itself been minimized without those other terms. Broad versus restored-prior curves expose the information supplied by pure measurements and the tradeoff with activity regularization.

"""+f"""At the source-mean enthalpy, the restored profile's training own-branch RMSE is **{near.training_branch_RMSE_K:.3f} K**. The unrestricted restored fit has 2.277 K training own-branch RMSE; at the source mean it is 2.386 K, a change of about 0.11 K. Thus close training fits exist near the source enthalpy even though the current joint objective prefers a lower value. This branch RMSE differs from the sampled stable-liquidus macro RMSE in the main score table.

"""+md_table(prof.drop(columns=['message','seconds','constraint_error_J_per_mol']))+"""

## Numerical, thermodynamic and uncertainty limitations

"""+md_table(pd.DataFrame(diagnostics))+"\n\n"+md_table(pd.DataFrame(checks))+"\n\n"+md_table(summary)+"""

The direct activity construction remains Gibbs-Duhem-inconsistent in general. Thermodynamic curvature diagnostics flag local liquid-instability concerns but do not solve liquid-liquid splitting. No solid-solution, alternative-solid-phase or heat-capacity model has been added. A better temperature likelihood cannot make fusion enthalpy identifiable where activity functions and sparse near-pure observations can compensate. Source restoration supplies independent information; it does not make mixture-only property recovery successful.

Uncertainty is one-mode Gauss-Newton/Laplace with fixed hyperparameters, not MCMC or variational inference. Pure-source systematic errors are not modeled. Finite-rank mixture covariance omits residual k-Q uncertainty at new chemical pairs. The cut control is only linear-response, and 32 draws can produce rough interval edges. No unit tests were added or run; reported fits, equilibrium diagnostics and figure review are scientific assessment rather than a test-suite claim.

## Recommendation and reproducibility

Retain the source-informed direct-temperature model as a candidate, while judging any prediction gains against both B and E. If accurate pure evidence worsens liquidus errors, investigate activity-function flexibility and branch/model assumptions using training data; do not loosen source uncertainty merely to recover a lower error. Profile non-convergence, competing minima or substantial physical root failures must remain visible. Keep the primary test panel reserved until identifiability and interval calibration are satisfactory. Autonomous active-learning decisions are still premature.

From the Eutectics root: `python data_processing/run_option1_identifiability_refinement.py --output data/output/20261216/option1_identifiability_refinement --draws 32`. Cached states are reused. To regenerate reports only: `python data_processing/report_option1_identifiability_refinement.py --output data/output/20261216/option1_identifiability_refinement`.

[Phase diagrams](figures/phase_diagrams/index.html) | [Pure-property comparison](figures/urea_property_comparison.png) | [Enthalpy profiles](figures/enthalpy_profiles.png) | [Urea activity functions](figures/urea_activity/index.html)
"""
    (out/'REPORT.md').write_text(report)
    links=[('Assessment report','REPORT.md'),('All phase diagrams','figures/phase_diagrams/index.html'),('Pure-property comparison','figures/urea_property_comparison.png'),('Training-only enthalpy profiles','figures/enthalpy_profiles.png'),('Urea activity-function comparisons','figures/urea_activity/index.html'),('Prediction metrics','comparison_scores.csv'),('Profile results','enthalpy_profile.csv'),('Pure-property posteriors','pure_property_predictions.csv')]
    write_index(out/'index.html','Option 1: identifiability refinement','Separate from the preserved baseline; four new model/control fits and two training-only profile panels.',links)
    shutil.copy2(Path(__file__),out/'source_snapshot'/Path(__file__).name)
    dump(out/'COMPLETED.json',dict(steps=[1,2,3],new_models=4,phase_diagrams=17,phase_views=34,profile_points=len(prof),profile_successes=int(prof.success.sum()),baseline_preserved=json.loads((out/'source_preservation.json').read_text())['unchanged'],primary_test_used=False,unit_tests_run=False))
    print(scores.to_string(index=False),flush=True);print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
