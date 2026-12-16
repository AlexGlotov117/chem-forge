"""Compact, paired comparison of source-only uncertainty ablations."""
import argparse,json,sys,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_processing.run_partner_sharing_study import slug
from data_processing.run_mixture_generalization_assessment import md_table
from data_processing.refit_nrtl_without_minima import setup
BASE=ROOT/'data/output/20261202'
CASES=[('baseline','Baseline: +2 K, prior pure inference',BASE/'nrtl_without_minimum',BASE/'nrtl_discrete_activity_coefficients',BASE/'local_and_global_activity_gps_pure_anchors'),
    ('01_remove_extra_mixture_noise','Remove +2 K only',None,None,None),
    ('02_source_only_uncertainty','Source-only mixture and pure inputs',None,None,None)]
LAWS=[('01_constant_tau','constant_tau'),('02_constant_energy','energy_over_RT')]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--summary-only',action='store_true');args=parser.parse_args()
    out=args.output.resolve();figures=out/'figures';figures.mkdir(exist_ok=True)
    cases=[CASES[0]]+[(key,label,out/key/'nrtl',out/key/'gamma',out/key/'gp') for key,label,*_ in CASES[1:]]
    phase=[];gamma=[];pairgamma=[];gps=[];gpwidth=[];pure=[];optim=[];directchecks=[];pure_bounds=[]
    baseline_gamma=pd.read_csv(cases[0][3]/'activity_coefficients_at_observed_T.csv')
    baseline_gp=pd.read_csv(cases[0][4]/'all_gp_curves.csv')
    all_gamma={}
    for key,label,nrtl,activity,gproot in cases:
        for name,law in LAWS:
            table=pd.read_csv(nrtl/name/'fit_and_excluded_point_scores.csv')
            table['case']=key;table['case_label']=label;table['law']=law;phase.append(table)
            properties=pd.read_csv(nrtl/name/'fitted_pure_properties.csv')
            properties['case']=key;properties['law']=law;properties['MAP_to_source_ratio']=properties.MAP_value/properties.source_value;pure.append(properties)
            _,_,model,_=setup(law,2. if key=='baseline' else 0.,'source_only' if key=='02_source_only_uncertainty' else 'legacy')
            state=np.load(nrtl/name/'nrtl_posterior.npz')
            for chemical,specs in model.property_specs.items():
                for prop,spec in specs.items():
                    index=spec['index']
                    z=None if index is None else float(state['map'][index])
                    bounds=None if index is None else model.bounds[index]
                    at_bound=False if index is None else min(abs(z-float(v)) for v in bounds)<1e-5
                    pure_bounds.append(dict(case=key,law=law,compound=model.properties[chemical]['component_name'],property=prop,
                        inference_policy=spec['policy'],latent_coordinate=z,latent_is_supported_source_prior=index in model.source_indices if index is not None else False,
                        MAP_at_numerical_bound=at_bound))
            fit=json.loads((nrtl/name/'fit.json').read_text())
            optim.append(dict(case=key,law=law,selected_optimizer_success=fit['selected_optimizer_success'],
                objective=fit['objective'],information_floored_eigenvalues=fit['information_floored_eigenvalues']))
        data=pd.read_csv(activity/'activity_coefficients_at_observed_T.csv');all_gamma[key]=data
        for (method,system,c),g in data.groupby(['method','system','component_index']):
            w=np.log(g.gamma_upper_95/g.gamma_lower_95)
            gamma.append(dict(case=key,method=method,system=system,component_index=c,
                mean_log95_span=float(w.mean()),median_log95_span=float(w.median())))
        direct=data[data.method.eq('Direct SLE')]
        merged=direct.merge(baseline_gamma[baseline_gamma.method.eq('Direct SLE')],on=['system','source_row','component_index'],suffixes=('_new','_old'))
        directchecks.append(dict(case=key,n_points=len(merged),
            max_gamma_median_change=float((merged.gamma_median_new-merged.gamma_median_old).abs().max()),
            max_gamma_lower_change=float((merged.gamma_lower_95_new-merged.gamma_lower_95_old).abs().max()),
            max_gamma_upper_change=float((merged.gamma_upper_95_new-merged.gamma_upper_95_old).abs().max())))
        for method in ['NRTL: constant tau','NRTL: constant energy']:
            pair=data[data.method.eq(method)].merge(direct,on=['system','source_row','component_index'],suffixes=('_nrtl','_direct'))
            for (system,c),g in pair.groupby(['system','component_index']):
                e=np.log(g.gamma_median_nrtl/g.gamma_median_direct)
                pairgamma.append(dict(case=key,method=method,system=system,component_index=c,
                    RMS_difference_ln_gamma=float(np.sqrt(np.mean(e**2)))))
        fit=pd.read_csv(gproot/'in_sample_fit_diagnostics.csv');fit['case']=key;gps.append(fit)
        curves=pd.read_csv(gproot/'all_gp_curves.csv')
        source_points=data.groupby(['system','component_index','method']).own_x.max()
        widths=[]
        for (stage,method,system,c),g in curves.groupby(['stage','method','system','component_index']):
            observed_max=source_points.loc[(system,c,method)]
            q=g[g.own_x.le(observed_max+1e-10)]
            widths.append(dict(case=key,stage=stage,method=method,system=system,component_index=c,
                mean_GP_log95_span=float((2*1.95996398454*q.ln_gamma_SD).mean())))
        gpwidth.extend(widths)
        # Direct targets/noise are unchanged; compare the actual GP curves as well.
        paired=curves[curves.method.eq('Direct SLE')].merge(baseline_gp[baseline_gp.method.eq('Direct SLE')],
            on=['stage','method','system','component_index','own_x'],suffixes=('_new','_old'))
        directchecks[-1]['direct_GP_max_ln_gamma_mean_change']=float((paired.ln_gamma_mean_new-paired.ln_gamma_mean_old).abs().max())
    phase=pd.concat(phase,ignore_index=True);gamma=pd.DataFrame(gamma);pairgamma=pd.DataFrame(pairgamma)
    gps=pd.concat(gps,ignore_index=True);gpwidth=pd.DataFrame(gpwidth);pure=pd.concat(pure,ignore_index=True)
    phase.to_csv(out/'SLE_mixture_level_comparison.csv',index=False)
    gamma.to_csv(out/'gamma_interval_widths_by_branch.csv',index=False);pairgamma.to_csv(out/'NRTL_direct_agreement_by_branch.csv',index=False)
    gps.to_csv(out/'GP_fit_diagnostics_all_cases.csv',index=False);gpwidth.to_csv(out/'GP_interval_widths_by_branch.csv',index=False)
    pure=pure.merge(pd.DataFrame(pure_bounds),on=['case','law','compound','property'],validate='one_to_one',suffixes=('','_model'))
    pure.to_csv(out/'pure_property_MAP_shifts.csv',index=False)
    pd.DataFrame(directchecks).to_csv(out/'direct_SLE_invariance.csv',index=False)
    pd.DataFrame(optim).to_csv(out/'joint_optimizer_status.csv',index=False)
    ps=phase.groupby(['case','law','group']).agg(mixtures=('system','size'),macro_RMSE_K=('RMSE_K',lambda x:float(x.mean()) if x.notna().all() else np.nan),failed_mixtures=('RMSE_K',lambda x:int(x.isna().sum())),
        median_mixture_RMSE_K=('RMSE_K','median'),max_mixture_RMSE_K=('RMSE_K','max'),
        mixtures_RMSE_le_3K=('RMSE_K',lambda x:int((x<=3).sum())),n_finite=('n_finite','sum'),n_points=('n_points','sum')).reset_index()
    ps.to_csv(out/'SLE_summary.csv',index=False)
    gs=gamma.groupby(['case','method']).mean_log95_span.mean().reset_index()
    gs['typical_gamma_95_upper_lower_factor']=np.exp(gs.mean_log95_span)
    a=pairgamma.groupby(['case','method']).RMS_difference_ln_gamma.mean().reset_index()
    gs=gs.merge(a,on=['case','method'],how='left');gs.to_csv(out/'gamma_summary.csv',index=False)
    gp=gps.groupby(['case','stage','method']).agg(mean_branch_RMSE_ln_gamma=('in_sample_RMSE_ln_gamma','mean'),max_branch_RMSE_ln_gamma=('in_sample_RMSE_ln_gamma','max')).reset_index()
    width=gpwidth.groupby(['case','stage','method']).mean_GP_log95_span.mean().reset_index()
    gp=gp.merge(width,on=['case','stage','method']);gp.to_csv(out/'GP_summary.csv',index=False)
    # Compact uncertainty/accuracy dashboard; no conflation of SLE error and smoothing error.
    order=[v[0] for v in cases];labels=[v[1] for v in cases];colors=['gray','#0072B2','#D55E00']
    fig,axes=plt.subplots(2,2,figsize=(15,9),layout='constrained')
    for j,law in enumerate(['constant_tau','energy_over_RT']):
        d=ps[ps.law.eq(law)&ps.group.eq('retained_fit_observations')].set_index('case').loc[order]
        axes[0,j].bar(labels,d.macro_RMSE_K,color=colors);axes[0,j].set(title=law+' — measured liquidus reconstruction',ylabel='Mean mixture RMSE / K')
        name='NRTL: constant tau' if j==0 else 'NRTL: constant energy'
        d=gs[gs.method.eq(name)].set_index('case').loc[order]
        axes[1,j].bar(labels,d.mean_log95_span,color=colors)
        axes[1,j].set(title=name+' — reported activity interval breadth',ylabel='Mean ln(upper95 / lower95)')
    for ax in axes.flat:
        ax.tick_params(axis='x',labelsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Removing assumed uncertainty: narrower intervals do not by themselves establish better fits')
    fig.savefig(figures/'uncertainty_vs_SLE_accuracy.png',dpi=145);plt.close(fig)
    # Pairwise phase plots for every mixture: all results remain visible.
    raw=pd.read_csv(BASE/'nrtl_discrete_activity_coefficients/inputs/branch_assigned_observations.csv')
    omitted=pd.read_csv(out/'inputs/unchanged_excluded_minima.csv');plotlinks=[]
    systems=sorted(phase.system.unique())
    for system in systems:
        image=slug(system)+'_phase_comparison.png'
        if args.summary_only and (figures/image).exists():
            plotlinks.append((system,'figures/'+image));continue
        fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
        obs=raw[raw.system.eq(system)];minimum=omitted[omitted.system.eq(system)]
        for ax,(name,law) in zip(axes,LAWS):
            for (key,label,nrtl,activity,gproot),color in zip(cases,colors):
                curve=pd.read_csv(nrtl/name/'curves'/(slug(system)+'_phase.csv'))
                ax.plot(curve.x1,curve.stable_liquidus_K,c=color,label=label,lw=1.8)
            ax.scatter(obs.x1,obs.T_K,c='black',s=22,zorder=8,label='Retained mixture observations')
            ax.scatter(minimum.x1,minimum.T_K,marker='X',c='red',s=50,zorder=9,label='Excluded minimum')
            ax.set(title=law,xlabel='Stored component-1 mole fraction',ylabel='Temperature / K',xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.suptitle(system+'\nSame observations and minimum exclusions; stable liquidus only.')
        image=slug(system)+'_phase_comparison.png';fig.savefig(figures/image,dpi=130);plt.close(fig);plotlinks.append((system,'figures/'+image))
    # A concise methods-first conclusion with the actual paired results.
    retained=ps[ps.group.eq('retained_fit_observations')]
    text='# Source-only uncertainty: what changes and what looks promising?\n\n'
    text+='## Main interpretation\n\nThe direct-SLE points already propagated only supplied pure-property spread at fixed measured temperatures. Their values, intervals and composition-GP predictions are checked in direct_SLE_invariance.csv. Removing the artificial 2 K mixture term does not change that route. The main changes occur in NRTL parameter estimation, its local covariance, and the GPs smoothing the refitted NRTL labels.\n\n'
    text+='Three cases are compared: the existing +2 K model; removal of that term while preserving prior pure inference; and the requested stricter source-only model. In the third case, only supplied pure-property spreads create latent prior variables. Pure values lacking SD are fixed conditionally, including SLE-derived estimates. Source spreads involving estimates remain estimates, not independent calorimetric measurements. Comparing the first two cases isolates the added mixture-noise term; the third additionally changes the pure-property inference policy.\n\n'
    text+='## Mixture uncertainty audit\n\nOf the 253 retained mixture observations, 190 have a reported upper bound u(T)<1 K and 63 have no reported uncertainty. The existing conservative representation of the bound as Gaussian SD=1 K is retained and explicitly marked as a proxy, not a reported SD. All 30 currently modeled mixtures have only one independent literature source in the workbook, so no between-source mixture-temperature spread can be estimated at matching composition. Variation over the liquidus composition range is not a repeatability estimate.\n\n'
    text+='As explicitly requested, the 63 missing-uncertainty temperatures receive no physical variance and enter with only the .1 K numerical tolerance. Their likelihood weight increases by about 401 relative to the previous sqrt(4+.01) K scale, versus about 4.96 for reported-uncertainty points. This is a substantial relative reweighting toward unreported-uncertainty data, not merely cosmetic narrowing of error bars. That numerical tolerance must not be described as measured precision. The 1 K phase-label inequality softness, parameter priors and numerical bounds remain model settings, not experimental variance.\n\n'
    text+='## Fit to measured SLE temperatures\n\n'+md_table(retained[['case','law','macro_RMSE_K','median_mixture_RMSE_K','max_mixture_RMSE_K','mixtures_RMSE_le_3K','failed_mixtures','n_finite','n_points']])+'\n\n'
    for law in ['constant_tau','energy_over_RT']:
        old=retained[retained.case.eq('baseline')&retained.law.eq(law)].iloc[0]
        strict=retained[retained.case.eq('02_source_only_uncertainty')&retained.law.eq(law)].iloc[0]
        text+=law+': baseline mean mixture RMSE '+str(round(old.macro_RMSE_K,2))+' K; strict source-only '+str(round(strict.macro_RMSE_K,2))+' K. '
        text+='The stricter assumption improves this descriptive temperature-error metric.\n\n' if strict.macro_RMSE_K<old.macro_RMSE_K else 'The stricter assumption does not improve this descriptive temperature-error metric.\n\n'
    text+='The excluded-minimum errors are exported separately. They are useful diagnostics but are not independent blind validation: source estimates and historical branch assignments have already used these datasets. Failures and optimizer statuses are retained.\n\n'
    sample=pure[pure.compound.eq('tetrabutylammonium chloride')&pure.property.eq('Hfus')]
    text+='## Pure-property dependence and parameter boundaries\n\n'+md_table(sample[['case','law','source_value','MAP_value','MAP_to_source_ratio','MAP_at_numerical_bound']])+'\n\n'
    text+='This representative fusion property illustrates a confound in the old visual comparison: close NRTL phase fits could use effective fusion enthalpies far from the source-selected value. Source-only priors restrict that compensation. A source-prior variable at its numerical limit or a free inferred enthalpy at its upper cap is flagged; convergence of the optimizer does not establish physical plausibility. The full table includes every compound and flags whether a latent coordinate represents a supported source prior or an unregularized derived-property adjustment.\n\n'
    text+='## Activity intervals and agreement with direct inversion\n\n'+md_table(gs)+'\n\n'
    text+='RMS_difference_ln_gamma compares inferred NRTL activities against direct inversion at the same observed x,T; direct inversion is not ground truth. Smaller gaps can arise simply because both methods now use more similar pure properties. Much smaller activity intervals with appreciable SLE residuals indicate conditional model confidence in an inadequate description; they do not demonstrate physical accuracy. Gaussian local curvature ignores structural discrepancy and alternative modes.\n\n'
    text+='## GP smoothing, not external predictive validation\n\n'+md_table(gp)+'\n\n'
    text+='These GP errors measure reconstruction of inferred labels, not prediction of independent experimental activities. NRTL creates structured, low-dimensional labels before the GP sees them. Easier GP fitting therefore cannot by itself show that NRTL-derived activities are more accurate. The separate GP(x) and one-global-GP-per-method architectures, count fingerprints, full upstream covariance treatment, and gamma=1 virtual anchors are held fixed between cases. Only the NRTL-inferred point labels and covariance change. Temperature remains omitted from the GP, and these are observed-liquidus-path fits rather than isothermal activity surfaces.\n\n'
    text+='## What this evidence supports\n\nJudge the current workflow first by liquidus reconstruction under defensible pure inputs, then by stability of inferred activities to those inputs, and finally by held-out prediction under a separately frozen design. Attractive smooth curves or narrow bars alone are insufficient. The pure-property shift table exposes where the old fits relied on moving SLE-derived fusion estimates. Fixing an uncertain-but-unreported estimate does not make it physically accurate; it exposes dependence on the supplied value.\n\n'
    text+='The existing direct-SLE route should not be discarded on the basis of this noise removal: the removed term was never in its pointwise activity bars. Its GP behavior still depends on omitted temperature, the chemical kernel, sparse path coverage and pure-property uncertainty. No final model or training cohort is selected in this sensitivity study. No new experimental data, inferred missing SD, new holdout split, or independent calibration claim is introduced.\n\n'
    text+='## Artifacts\n\n[Compact dashboard](figures/uncertainty_vs_SLE_accuracy.png) · [Measured-temperature comparison](SLE_summary.csv) · [Gamma summary](gamma_summary.csv) · [GP summary](GP_summary.csv) · [Pure-property shifts](pure_property_MAP_shifts.csv) · [Direct-route invariance](direct_SLE_invariance.csv) · [Optimizer status](joint_optimizer_status.csv)\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    page='<!doctype html><html><head><meta charset="utf-8"><title>Source-only uncertainty comparison</title><style>body{font:16px sans-serif;max-width:1500px;margin:2rem auto}img{max-width:100%}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #ddd}</style></head><body><h1>Source-only uncertainty comparison</h1><p><a href="REPORT.md">Read the interpretation and results</a> | <a href="SLE_summary.csv">SLE scores</a> | <a href="gamma_summary.csv">Gamma uncertainty</a> | <a href="GP_summary.csv">GP smoothing scores</a></p><img src="figures/uncertainty_vs_SLE_accuracy.png"><h2>New runs</h2><table><tr><th>Case</th><th>NRTL phase fits</th><th>Gamma points</th><th>Partner comparisons</th><th>Anchored GP fits</th><th>Agreement ranking</th></tr>'
    for key,label,*_ in cases[1:]:
        page+='<tr><td>'+html.escape(label)+'</td>'+''.join('<td><a href="'+key+'/'+path+'/index.html">'+title+'</a></td>' for path,title in [('nrtl','Plots and parameters'),('gamma','Points and bars'),('gamma_across_partners','Across partners'),('gp','Separate and global'),('agreement_ranking','Ranking')])+'</tr>'
    page+='</table><h2>All mixture phase comparisons</h2><ul>'
    for label,path in plotlinks:page+='<li><a href="'+path+'">'+html.escape(label)+'</a></li>'
    (out/'index.html').write_text(page+'</ul></body></html>',encoding='utf-8')
    print(retained[['case','law','macro_RMSE_K','mixtures_RMSE_le_3K']].to_string(index=False))
    print(pd.DataFrame(directchecks).to_string(index=False))
    print('REPORT COMPLETE',out,flush=True)
if __name__=='__main__':main()
