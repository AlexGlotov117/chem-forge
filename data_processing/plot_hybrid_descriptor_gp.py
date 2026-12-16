"""Report the exploratory descriptor GP--NRTL validation pilot."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_processing.run_partner_sharing_study import slug,write_index
from data_processing.run_mixture_generalization_assessment import md_table

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();out=args.output.resolve()
    points=pd.read_csv(out/'point_predictions.csv');curves=pd.read_csv(out/'curves.csv');diag=pd.read_csv(out/'model_diagnostics.csv');thermo=pd.read_csv(out/'thermodynamic_diagnostics.csv');gamma=pd.read_csv(out/'gamma_predictions.csv')
    methods=list(diag.model);colors=dict(zip(methods,plt.get_cmap('tab10').colors));rows=[];individual=[]
    for (role,method),g in points.groupby(['role','model']):
        errors=[]
        for system,a in g.groupby('system'):
            complete=np.isfinite(a.error_K).all();rmse=float(np.sqrt(np.mean(a.error_K**2))) if complete else np.nan
            individual.append(dict(role=role,model=method,system=system,n_points=len(a),complete=complete,RMSE_K=rmse,coverage95=a.covered_95.mean(),minimum_valid_fraction=a.valid_fraction.min()))
            errors.append(rmse)
        rows.append(dict(role=role,model=method,mixtures=len(errors),complete_mixtures=int(np.isfinite(errors).sum()),macro_RMSE_K=float(np.mean(errors)) if np.isfinite(errors).all() else np.nan,MAE_K=g.absolute_error_K.mean(),coverage50=g.covered_50.mean(),coverage90=g.covered_90.mean(),coverage95=g.covered_95.mean(),mean_valid_fraction=g.valid_fraction.mean(),NLPD=g.negative_log_predictive_density.mean(),CRPS_K=g.CRPS_K.mean()))
    summary=pd.DataFrame(rows);summary.to_csv(out/'summary.csv',index=False);individual=pd.DataFrame(individual);individual.to_csv(out/'per_mixture_scores.csv',index=False)
    folder=out/'figures';folder.mkdir(exist_ok=True);links=[]
    for system,g in curves[curves.role.eq('validation')].groupby('system'):
        fig,ax=plt.subplots(figsize=(12,7),layout='constrained')
        for method,a in g.groupby('model'):
            a=a.sort_values('x1');ax.plot(a.x1,a.predicted_T_K,color=colors[method],label=method);ax.fill_between(a.x1,a.lower_95_K,a.upper_95_K,color=colors[method],alpha=.1)
        obs=points[(points.system.eq(system))&(points.model.eq(methods[0]))];ax.scatter(obs.x1,obs.observed_T_K,color='black',marker='x',label='Unseen validation observations')
        ax.set(xlabel='Component-1 mole fraction',ylabel='Temperature / K',title=system+'\nZero-shot validation: no mixture temperatures used in fitting or prediction inputs');ax.legend(fontsize=7);ax.grid(alpha=.2)
        name=slug(system)+'_phase.png';fig.savefig(folder/name,dpi=140);plt.close(fig);links.append((system+' liquidus',name))
        fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
        for c,ax in enumerate(axes):
            gg=gamma[(gamma.system.eq(system))&gamma.component_index.eq(c)]
            for method,a in gg.groupby('model'):
                ax.errorbar(a.own_x,a.gamma_median,yerr=np.maximum(0,np.array([a.gamma_median-a.gamma_lower_95,a.gamma_upper_95-a.gamma_median])),fmt='o',ls='none',capsize=2,color=colors[method],label=method)
            a=gg[gg.model.eq(methods[0])];ax.errorbar(a.own_x,a.direct_source_gamma_median,yerr=np.maximum(0,np.array([a.direct_source_gamma_median-a.direct_source_gamma_lower_95,a.direct_source_gamma_upper_95-a.direct_source_gamma_median])),fmt='x',ls='none',color='black',label='Direct SLE at observed T (diagnostic only)')
            ax.set(xlabel='Own-component mole fraction',ylabel='Activity coefficient',yscale='log',title='Component '+str(c+1));ax.legend(fontsize=6);ax.grid(alpha=.2)
        fig.suptitle(system+'\nPredicted gamma evaluated at solved liquidus T; direct references use observed T only after prediction')
        name=slug(system)+'_gamma.png';fig.savefig(folder/name,dpi=140);plt.close(fig);links.append((system+' discrete activities',name))
    energies=pd.read_csv(out/'interaction_functions.csv')
    for system,g in energies[energies.role.eq('validation')].groupby('system'):
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained');T=sorted(g.T_K.unique())[len(g.T_K.unique())//2]
        for method,a in g[np.isclose(g.T_K,T)].groupby('model'):
            for c,ax in enumerate(axes):
                stem='energy'+('12' if c==0 else '21');ax.plot(a.x1,a[stem+'_median_J_mol'],color=colors[method],label=method);ax.fill_between(a.x1,a[stem+'_lower95_J_mol'],a[stem+'_upper95_J_mol'],color=colors[method],alpha=.12);ax.set(xlabel='Component-1 mole fraction',ylabel='Interaction energy / (J/mol)',title=stem);ax.legend(fontsize=6);ax.grid(alpha=.2)
        fig.suptitle(system+f' at fixed T={T:.1f} K; effective model energies, not measured pair energies');name=slug(system)+'_energies.png';fig.savefig(folder/name,dpi=140);plt.close(fig);links.append((system+' interaction energies',name))
    val=summary[summary.role.eq('validation')].set_index('model');d=diag.set_index('model');passed=[]
    baseline=min(val.loc['energy_descriptor','macro_RMSE_K'],val.loc['direct_activity_descriptor','macro_RMSE_K'])
    for method in ['composition_descriptor','composition_temperature_descriptor']:
        a=individual[(individual.role.eq('validation'))&individual.model.eq(method)];s=val.loc[method]
        if bool(d.loc[method,'success']) and a.complete.all() and (a.minimum_valid_fraction>=.9).all() and s.macro_RMSE_K<=baseline and s.coverage95>=.70:passed.append(method)
    status='Candidate eligible for separately reviewed final testing' if passed else 'Do not advance to the primary test panel'
    decision='# Stage 2 decision\n\n**'+status+'.**\n\n'
    decision+='The predeclared descriptive triage requires successful MAP optimization, all three validation mixtures complete with at least90% valid draws at every observed composition, RMSE no worse than both constant-energy-descriptor and direct-activity-descriptor baselines, and at least70% empirical coverage of nominal95% intervals. These are screening criteria, not statistical validation.\n\n'
    decision+='Eligible candidates: '+(', '.join(passed) if passed else 'none')+'. The four primary test mixtures were not evaluated. Fix observation likelihood, uncertainty approximation, identifiability and optimization limitations before consuming them.\n'
    (out/'STAGE_DECISION.md').write_text(decision)
    if passed:(out/'LOCKED_CONFIG.json').write_text(json.dumps(dict(selected=min(passed,key=lambda m:val.loc[m,'macro_RMSE_K']),primary_evaluated=False),indent=2))
    report='# Hybrid GP–NRTL: composition/descriptor feasibility pilot\n\n'
    report+='All119 retained observations from14 training mixtures fit every method. Three different validation mixtures (25 observations) are predicted without target-mixture SLE labels. The four primary test mixtures remain reserved. Within-mixture composition holdouts from stage1 reenter this dense training dataset intentionally; the generalization question changes to unseen mixtures. Roles and historical quality selection remain retrospective.\n\n'
    report+='One universal ordered GP receives both normalized Morgan count fingerprints, with optional own composition and temperature. Energy models use a shared uncertain constant-energy mean plus a finite-rank Gaussian residual. For composition-dependent energies, activities are derivatives of the complete NRTL excess Gibbs potential: h=gE/(RT), lnγ1=h+(1-x)h_x and lnγ2=h-xh_x, including all GP chain-rule terms. Direct activity GP controls do not enforce Gibbs–Duhem.\n\n'
    report+='All models use the same approximate Kelvin-scaled chemical-potential equilibrium likelihood and competing-solid undersaturation factors. This proxy omits dlnγ/dT and is not an exact solved-temperature likelihood. Source-only pure-property priors are shared once per compound globally; unsupported spreads remain unassigned. Source mixture uncertainty plus a separate0.1K numerical tolerance enters fitting. No arbitrary2K variance, MCMC or variational inference is used. Numerical tolerance is not physically sampled.\n\n'
    report+='Intervals are one-mode local Gauss–Newton Gaussian propagation, with bounded parameter draws. Finite-rank Q omits k-Q uncertainty and can understate unseen-pair variance. Hyperparameters were fixed before validation. Root prediction never receives observed validation temperature. Direct-SLE references use observed T after prediction solely as diagnostics. Gibbs–Duhem does not guarantee liquid stability or correct phase selection; local curvature and root diagnostics are retained.\n\n'
    report+='## Accuracy and calibration\n\n'+md_table(summary)+'\n\nInvalid predictions count as uncovered. Incomplete-mixture macroRMSE is unavailable rather than silently dropping failures. Calibration denominators include all validation observations; NLPD/CRPS availability should be read with valid fractions.\n\n'
    report+='## Cost and identifiability\n\n'+md_table(diag)+'\n\nData-Jacobian rank includes inequality information from branch labels; these are not additional independent temperature observations. Covariance conditioning and direction-energy plots cannot establish unique physical interaction energies.\n\n'
    report+='## Thermodynamic consistency at fixed temperature\n\n'+md_table(thermo.groupby('model').agg(max_GD_residual=('max_abs_Gibbs_Duhem_residual','max'),minimum_liquid_curvature=('min_gmix_curvature','min')).reset_index())+'\n\n'
    report+='Conventional per-mixture NRTL fits cannot predict a wholly unseen pair without a sharing rule. The energy_descriptor model is the matched shared constant-energy control. The per-mixture constant-tau, constant-energy and quadratic comparisons belong to stage1 and are not ranked as zero-shot competitors.\n\n'+decision+'\n[Figures](figures/index.html) | [Protocol](protocol.json) | [Point predictions](point_predictions.csv)\n'
    (out/'REPORT.md').write_text(report);write_index(folder/'index.html','Descriptor GP–NRTL validation figures','Zero-shot validation, with root failures and propagated uncertainty retained.',links)
    write_index(out/'index.html','Hybrid descriptor GP–NRTL pilot',status,[('Figures','figures/index.html'),('Methodology and results','REPORT.md'),('Stage decision','STAGE_DECISION.md'),('Scores','summary.csv'),('Protocol','protocol.json')])
    print(summary.to_string(index=False));print(status,flush=True)
if __name__=='__main__':main()
