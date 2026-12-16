"""Post-run provenance and numerical diagnostics; never fits or selects models."""
import argparse,ast,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.uncertain_nrtl_sle import R,log_gamma_own,TMIN,TMAX
from data_processing.run_mixture_generalization_assessment import get_properties,md_table,digest
from data_processing.run_mixture_temperature_noise import inputs
from data_processing.run_component_expert_study import BASELINE
from data_processing.run_partner_sharing_study import slug

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    assert (out/'COMPLETED.json').exists(),'Complete the assessment first'
    ctx,assignments,assigned,props=get_properties()
    protocol=json.loads((out/'protocol.json').read_text())
    lock=json.loads((out/'selection_lock.json').read_text())
    selected=list(dict.fromkeys(lock['selected_by_family'].values()))
    audit=out/'assessment_audit';audit.mkdir(exist_ok=True)
    flags=[]
    for (system,c),f in ctx['flags'].items():
        flags.append(dict(system=system,component_index=c,**f))
    flagtable=pd.DataFrame(flags);flagtable.to_csv(audit/'Code11_source_reliability_flags.csv',index=False)
    original=pd.read_csv(ctx['reference']/'code11_training_data.csv')
    original.to_csv(audit/'Code11_original_selected_observations_and_anchors.csv',index=False)
    pd.DataFrame([dict(record,system=s,source_row=row) for (s,row),record in inputs(ctx).items()]).to_csv(audit/'mixture_temperature_uncertainty_provenance.csv',index=False)
    srcfiles=[BASELINE/name for name in ['selected_properties_with_pure_property_SD.csv','melting_point_SD_eligibility.csv','fusion_enthalpy_SD_eligibility.csv']]
    srcfiles += [ctx['source']/'liquidus_branch_assignments.csv',ctx['source']/'selected_pure_properties.csv',
        ctx['reference']/'code11_training_data.csv',ctx['strict']/'strict_contour_metrics.csv']
    hashes=[]
    for i,p in enumerate(srcfiles):
        if not p.exists():continue
        dest=audit/'input_source_snapshots'/(str(i)+'_'+p.name);dest.parent.mkdir(exist_ok=True)
        shutil.copy2(p,dest)
        hashes.append(dict(source=str(p.relative_to(ROOT)),snapshot=str(dest.relative_to(out)),sha256=digest(p)))
    for p in sorted((out/'inputs').glob('*')):
        if p.is_file():hashes.append(dict(source=str(p.relative_to(ROOT)),snapshot='',sha256=digest(p)))
    pd.DataFrame(hashes).to_csv(audit/'input_contract_hashes.csv',index=False)
    per=pd.read_csv(out/'final/per_mixture_scores.csv')
    macro=pd.read_csv(out/'final/macro_scores.csv')
    curves=pd.read_csv(out/'final/curve_diagnostics.csv')
    selectedmacro=macro[macro.role.eq('primary_test')&macro.model.isin(selected+['Ideal_SLE','Code11_local_2pt_per_branch'])]
    selectedmacro.to_csv(audit/'selected_family_primary_scores.csv',index=False)
    mc=curves.groupby(['model','role']).agg(
        maximum_half_full_curve_change_K=('property_MC_half_vs_full_max_mean_change_K','max'),
        median_half_full_curve_change_K=('property_MC_half_vs_full_max_mean_change_K','median'),
        lowest_curve_valid_fraction=('minimum_curve_valid_fraction','min')).reset_index()
    mc.to_csv(audit/'Monte_Carlo_sensitivity.csv',index=False)
    boot=np.load(out/'primary_bootstrap_resamples.npz')
    names=boot['models'].tolist();samples=boot['macro_RMSE_samples']
    base=samples[names.index(lock['overall_validation_choice'])]
    paired=[]
    for i,name in enumerate(names):
        delta=samples[i]-base
        paired.append(dict(model=name,reference=lock['overall_validation_choice'],
            macro_RMSE_difference_K=float(delta.mean()),bootstrap_lower_difference_K=float(np.quantile(delta,.025)),
            bootstrap_upper_difference_K=float(np.quantile(delta,.975))))
    paired=pd.DataFrame(paired);paired.to_csv(audit/'paired_primary_system_bootstrap.csv',index=False)
    # Screen central root multiplicity only; this does not change the chosen root/predictions.
    projection=pd.read_csv(out/'final/NRTL_projection_diagnostics.csv')
    teachers=pd.read_csv(out/'final/NRTL_teacher_fit_summary.csv')
    scan=[]
    records=[]
    for row in projection[projection.property_draw.eq(-1)].itertuples(index=False):
        if not isinstance(row.parameters,str):continue
        records.append(('heldout_projection',row.system,row.model,'energy_over_RT' if 'energy_over_RT' in row.model else 'constant_tau',ast.literal_eval(row.parameters)))
    for row in teachers.itertuples(index=False):
        records.append(('training_teacher',row.system,row.law,row.law,ast.literal_eval(row.parameters)))
    temp=np.geomspace(TMIN,TMAX,1001);xx=np.linspace(.05,.95,31)
    for source,system,model,law,par in records:
        if law!='energy_over_RT':continue
        for c in [0,1]:
            p=props[ctx['metadata'][(system,c)]['primary_key']]
            f=np.log(xx[:,None])+log_gamma_own(xx[:,None],temp[None,:],par[c],par[1-c],.3,law)+p['Hfus_J_per_mol']/R*(1/temp[None,:]-1/p['Tm_K'])
            counts=(f[:,:-1]*f[:,1:]<0).sum(axis=1)
            for x,count in zip(xx,counts):
                scan.append(dict(source=source,system=system,model=model,component_index=c,own_x=float(x),sign_crossing_roots=int(count)))
    scan=pd.DataFrame(scan);scan.to_csv(audit/'central_NRTL_root_multiplicity_screen.csv',index=False)
    # Own branch melting-depression assumptions can conflict with broad supplied Tm draws.
    draws=pd.read_csv(out/'inputs/shared_property_draws.csv')
    conflicts=[]
    finalsystems=set(json.loads((out/'final/fit_data_audit.json').read_text())['training_systems'])
    for key,g in assigned[assigned.system.isin(finalsystems)].groupby('primary_key'):
        dd=draws[draws.primary_key.eq(key)&draws.property.eq('Tm_K')]
        conflicts.append(dict(compound=props[key]['component_name'],central_Tm_K=props[key]['Tm_K'],
            largest_assigned_training_T_K=float(g.T_K.max()),
            supplied_Tm_draw_fraction_below_largest_training_T=float((dd.value<g.T_K.max()).mean())))
    conflicts=pd.DataFrame(conflicts);conflicts.to_csv(audit/'pure_temperature_vs_training_span.csv',index=False)
    # Full-domain diagnostics supplement the predeclared observed-span score.
    globalshape=[]
    for system in protocol['primary_test']:
        for model in per[per.system.eq(system)&per.information.eq('zero_mixture_labels')].model:
            t=pd.read_csv(out/'final/predictions'/(slug(system)+'_'+model+'_curve.csv'))
            for c in [0,1]:
                y=t['branch_'+str(c)+'_K'].to_numpy()
                if c==1:y=y[::-1]
                y=y[np.isfinite(y)]
                globalshape.append(dict(system=system,model=model,component_index=c,
                    full_domain_own_branch_downward_excursion_K=float(np.max(np.maximum.accumulate(y)-y)),
                    first_stable_grid_step_K=float(t.stable_liquidus_K.iloc[1]-t.stable_liquidus_K.iloc[0]),
                    last_stable_grid_step_K=float(t.stable_liquidus_K.iloc[-1]-t.stable_liquidus_K.iloc[-2])))
    pd.DataFrame(globalshape).to_csv(audit/'full_domain_extrapolation_shape.csv',index=False)
    systemflags=flagtable.groupby('system').agg(any_Code11_optimizer_warning=('code11_optimizer_warning','any'),
        any_fragile_Code11_reference=('numerically_fragile_reference','any')).reset_index()
    stratified=per[per.role.eq('primary_test')].merge(systemflags,on='system')
    strata=stratified.groupby(['model','any_Code11_optimizer_warning']).agg(mixtures=('system','size'),macro_RMSE_K=('RMSE_K','mean')).reset_index()
    strata.to_csv(audit/'primary_scores_by_Code11_warning.csv',index=False)
    # One overview uses the selected families; all other candidates remain in the original gallery.
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    methods=['Ideal_SLE']+selected
    colors=['black','tab:blue','tab:orange','tab:purple']
    for ax,system in zip(axes.flat,protocol['primary_test']):
        for method,color in zip(methods,colors):
            t=pd.read_csv(out/'final/predictions'/(slug(system)+'_'+method+'_curve.csv'))
            ax.plot(t.x1,t.stable_liquidus_K,c=color,label=method,lw=1.6)
            if method==lock['overall_validation_choice']:
                ax.fill_between(t.x1,t.stable_lower_95_K,t.stable_upper_95_K,color=color,alpha=.13)
        t=pd.read_csv(out/'final/predictions'/(slug(system)+'_Code11_local_curve.csv'))
        ax.plot(t.x1,t.stable_liquidus_K,c='gray',ls='--',label='Code 11: local labels')
        raw=ctx['raw'][system];ax.scatter(raw.x1,raw.T_K,s=23,c='black',zorder=7,label='Withheld SLE')
        ax.set(title=system.replace(' + ',' +\n'),xlabel='Component-1 mole fraction',ylabel='Temperature / K',xlim=(0,1))
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle('Primary held-out mixtures: validation-selected methods\nShading: approximate latent envelope of the selected temperature GP',fontsize=12)
    fig.savefig(out/'figures/primary_panel.png',dpi=150);plt.close(fig)
    # Numerical specification clarifies an inaccurate prose-only protocol grid description.
    spec=dict(projection_grid_own_x=[.1,.95],projection_grid_points_per_component=18,
        projection_alpha=.3,projection_parameter_bounds=[-10,10],
        root_domain_K=[TMIN,TMAX],root_screen_temperature_grid=1001,root_screen_own_x_points=31,
        root_screen_note='Central values only; sign crossings miss tangent roots. No predictions altered by this diagnostic.',
        protocol_prose_grid_erratum='protocol.json bounds text says .02..1, while implementation consistently uses .1..95. Preserve protocol hash; this records the actual numerical grid.',
        implementation_errata=['implementation_errata/minimum_noise/ERRATUM.md','implementation_errata/projection_composition_order/ERRATUM.md'])
    (audit/'numerical_specification.json').write_text(json.dumps(spec,indent=2))
    conclusion=selectedmacro[['model','information','macro_RMSE_K','macro_MAE_K','coverage_95','mean_interval_width_K']]
    chosen=selectedmacro[selectedmacro.model.eq(lock['overall_validation_choice'])].iloc[0]
    chapter='## Findings and interpretation\n\n'
    chapter+=md_table(conclusion)+'\n\n'
    chapter+='The validation-selected temperature expert has primary macro RMSE '+str(round(chosen.macro_RMSE_K,2))+' K. Its approximate 95% observed-temperature intervals cover '+str(round(100*chosen.coverage_95,1))+'% of the held-out points, with mean width '+str(round(chosen.mean_interval_width_K,1))+' K. Coverage together with broad intervals supports caution about confidence, even when a mean curve looks smooth. These four mixtures do not establish calibrated uncertainty.\n\n'
    chapter+='The direct activity-GP and projected-NRTL choices are the validation winners within their families. They must be assessed with both accuracy and width: a broad activity distribution can cover observations while producing a poor mean under the nonlinear SLE transformation. The NRTL route has two potential bottlenecks, local-teacher bias and projection of two separately learned branch activities into a single coupled parameter pair. Agreement with a teacher does not validate the inferred activities.\n\n'
    chapter+='The descriptor GP with the smallest test error is descriptive only; it did not win the validation rule. The original validation-selected choice remains the method decision for this panel. The fully pooled descriptor candidate can produce large rebounds and poor transfer, and is retained as a failure case. Local curve quality and high-confidence interpolation within a known mixture are different from new-pair prediction.\n\n'
    chapter+='### Pure spread and Monte Carlo sensitivity\n\n'
    chapter+=md_table(mc[mc.role.eq('primary_test')&mc.model.isin(selected+['Ideal_SLE'])])+'\n\n'
    chapter+='Half-versus-full changes compare 32 and 64 property draws, each with paired GP paths. They are a convergence warning, not an error bound. Large changes, especially for nonlinear activity reconstruction, mean quantitative tail estimates and fine rankings need more integration draws. Hyperparameter and covariance approximations are additional uncertainty limitations. In the constant-mean temperature model, pure Hfus has no direct role; Tm spread is propagated. Ideal-mean and activity/NRTL routes use both inputs.\n\n'
    chapter+='Large source spreads are treated as supplied compound-level distributions, not automatically as independent measurement error or guaranteed normal sampling uncertainty. Some Tm draws fall below the highest assigned training temperature. That conflicts with an assumed monotone melting-depression curve for those draws; it is not by itself proof of thermodynamic impossibility for every nonideal system. No such draws were silently removed or updated using test data. See the saved temperature-span diagnostic. Missing source SD means fixed conditional input, not known exact physics.\n\n'
    chapter+='### Numerical and evaluation limits\n\n'
    flagged=scan[scan.sign_crossing_roots.gt(1)]
    chapter+='The central energy-dependent NRTL sign-crossing screen flagged '+str(len(flagged))+' composition/component cases with multiple roots in 1–5000 K. It uses 31 own-composition values and 1001 log-spaced temperatures, is not exhaustive, and does not examine all propagated draws. The main solver starts near the ideal root and uses a highest-sign-crossing bracket fallback when unresolved. A small root residual does not prove global phase stability. Pure crystalline solids, one liquid phase, no solid solutions, and omitted heat-capacity corrections are the working SLE assumptions; no liquid-liquid or competing-polymorph stability analysis is supplied.\n\n'
    chapter+='Code 11 is preserved with original local labels, property settings, optimizer warnings and covariance fragility flags. It is a historical reference with different information and property treatment, not a controlled zero-label uncertainty comparison. Warning cases remain visible in the dedicated audit CSV. The legacy holdout has no current local full-data GP fit; its eligibility diagnostics should not be interpreted as proof of bad experimental data.\n\n'
    chapter+='Two implementation corrections were made: uniform 2 K minimum-point likelihood noise and increasing own-composition interpolation in NRTL projection. The latter was caught after initial outer-score inspection. Previous outputs, code, and preliminary selection locks are archived with dated errata. Corrected validation and final predictions were regenerated without changing split, candidates, or priors. The assessment should therefore be described as a retrospectively corrected computational benchmark, not untouched prospective validation.\n\n'
    chapter+='The branch-shape selection diagnostic is restricted to the observed assigned branch spans. It does not certify smooth monotonic behavior over the whole composition domain. These Matern transfer candidates do not implement the earlier hard monotone, limited-curvature parameterization. Dilute-branch temperature extrapolation, particularly for a constant mean, remains unconstrained except that the absent branch is removed at exact zero own fraction. Endpoint steps, rebounds outside observed branch spans, and uncertainty-driven curvature are retained in the full-domain diagnostic and figures. They are model limitations, not evidence of observed phase anomalies.\n\n'
    chapter+='The reported mean liquidus is the average of the maximum of the two branches for each propagated curve. It can differ from the maximum of the two branch means and can round the eutectic corner. Dotted branch means and the solid mean-liquidus line therefore need not meet exactly. Neither activity-GP reconstruction nor these direct-temperature GPs alone establishes Gibbs-Duhem consistency. The NRTL projection imposes its coupled equation structure at the cost of possible distortion.\n\n'
    chapter+='Primary results are also stratified by historical Code 11 optimizer warnings in the audit CSV. Those flags concern the local benchmark fit; they do not independently establish experimental reliability. The two warning-free and two warning-containing systems are very small subgroups.\n\n'
    chapter+='### Evidence available for a paper\n\n'
    chapter+='This panel supports comparing these specified workflows under given, uncertain pure inputs. It favors investigating direct component-temperature experts further; it does not establish universal superiority, transferable chemical activity coefficients, or validated prediction for unseen borohydride compounds. A defensible next confirmation would freeze the final specification and collect external mixtures or new experimental data, retaining the uncertainty and failure analyses here. Avoid treating the locally conditioned Code 11 error as an attainable zero-shot target.\n\n'
    chapter+='[Primary comparison figure](figures/primary_panel.png) · [Selected-family scores](assessment_audit/selected_family_primary_scores.csv) · [Numerical specification](assessment_audit/numerical_specification.json) · [Composition-order correction](implementation_errata/projection_composition_order/ERRATUM.md) · [Minimum-noise correction](implementation_errata/minimum_noise/ERRATUM.md)\n\n'
    report=out/'REPORT.md';text=report.read_text()
    marker='## Findings and interpretation'
    if marker in text:text=text[:text.index(marker)]+text[text.index('## Scope and decision rule'):]
    # Put findings before the complete methods while preserving the generated report.
    title,rest=text.split('\n',1)
    rest=rest.replace('frozen before final refitting/test scoring','selected by validation before each final refit, with the implementation-correction history described above')
    rest=rest.replace('Its historical optimizer/covariance flags remain in the input context.','Its historical optimizer/covariance flags are exported to assessment_audit/Code11_source_reliability_flags.csv.')
    report.write_text(title+'\n\n'+chapter+rest,encoding='utf-8')
    (out/'REPRODUCE.md').write_text(
        '# Reproduce this assessment\n\n'
        'Requires the Eutectics repository and its historical data/output inputs, not only this output directory. This is not a self-contained portable archive. Use the source_snapshot versions in a separate matching checkout if the working code has changed. Input hashes, snapshots and environment.json identify the data and dependencies.\n\n'
        'From /home/alexa/Scripts/Eutectics in WSL, run:\n\n'
        '    /home/alexa/miniconda3/envs/eutectics/bin/python -B -u data_processing/run_mixture_generalization_assessment.py --output data/output/20261201/mixture_generalization_191815 --workers 2\n'
        '    /home/alexa/miniconda3/envs/eutectics/bin/python -B data_processing/report_mixture_generalization_audit.py --output data/output/20261201/mixture_generalization_191815\n\n'
        'The existing frozen protocol, inputs, selection lock, and fit caches are reused. Prediction CSVs, scores and reports are regenerated in that directory. For an independent output copy, first copy protocol.json, protocol.sha256 and inputs/ to a new directory and give that path to both commands; omit caches and the selection lock to refit and reapply the unchanged validation rule. Do not choose a different split or method after viewing primary outcomes.\n',
        encoding='utf-8')
    gallery=out/'figures/index.html';html=gallery.read_text()
    if 'primary_panel.png' not in html:
        gallery.write_text(html.replace('</body>','<p><a href="primary_panel.png">Primary four-mixture comparison panel</a></p></body>'))
    landing=out/'index.html';html=landing.read_text()
    if 'REPRODUCE.md' not in html:
        landing.write_text(html.replace('</body>','<p><a href="REPRODUCE.md">Reproduction instructions</a> | <a href="assessment_audit/">Provenance and numerical diagnostics</a></p></body>'))
    snapshot=out/'source_snapshot/data_processing'/Path(__file__).name
    shutil.copy2(Path(__file__),snapshot)
    (audit/'audit_script_sha256.txt').write_text(digest(snapshot)+'\n')
    hashesfile=out/'source_snapshot/hashes.json';versions=json.loads(hashesfile.read_text())
    versions['data_processing/'+Path(__file__).name]=digest(snapshot)
    hashesfile.write_text(json.dumps(versions,indent=2))
    print(conclusion.to_string(index=False))
    print('Root multiplicity flags:',len(flagged))
    print('AUDIT COMPLETE',audit)

if __name__=='__main__':main()
