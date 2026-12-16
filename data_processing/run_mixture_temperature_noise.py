"""Repeat the three compound-expert cases with explicit mixture-T noise.

Uses the existing Eutectics research repository read-only for data/helpers/models,
with generic optional factor-noise support. Run with the same eutectics Python
environment. All model code, inputs and new outputs remain inside Eutectics. Source paths, hashes, source snapshots and environment are recorded.
"""
import argparse
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
boot=argparse.ArgumentParser(add_help=False)
boot.add_argument('--source-repository',type=Path,default=Path('/home/alexa/Scripts/Eutectics'))
SOURCE=boot.parse_known_args()[0].source_repository.resolve()
sys.path.insert(0,str(SOURCE))
import hashlib
import json
import shutil
import multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import ndtr
from models.mixture_temperature_noise import MixtureTemperatureExpert,MixtureTemperatureCollection
from models.component_liquidus_experts import CoordinatedExperts,REGULARIZATION_K
from data_processing.run_component_expert_study import prepare,coordinate,request
from data_processing.repeat_step1_with_pure_temperatures import endpoint_policy
from data_processing.run_partner_sharing_study import context,slug,dump,write_index,HOLDOUT,reference_curve
from data_processing.melting_point_std_inputs import source_hashes
CASES=[('01_soft_monotonicity','constant'),('02_ideal_mean','ideal'),('03_van_laar_mean','van_laar')]
REGIMES=[('01_reported_uncertainty',0.),('02_reported_plus_2K_SD',2.)]
BASE=SOURCE/'data/output/20261201/monotonic_mean_comparison'
LEGACY_FILES=['models/component_liquidus_experts.py','models/thermodynamic_mean_experts.py',
 'models/pure_endpoint_training_expert.py','data_processing/run_component_expert_study.py',
 'data_processing/repeat_step1_with_pure_temperatures.py','data_processing/report_component_experts.py',
 'data_processing/run_partner_sharing_study.py','data_processing/melting_point_std_inputs.py']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inputs(ctx):
    workbook=ROOT/'data/input/mixture_literature.xlsx'
    data=pd.read_excel(workbook,sheet_name='SLE Temperature')
    rows={}
    for i,row in data.iterrows():
        system=str(row['Mixture Name']);raw=row['Value Uncertainty'];unit=str(row['Uncertainty Unit'])
        if pd.isna(raw):
            scale=None;kind='missing';interpretation='Unreported; no reported variance contribution, not a measured zero'
        elif str(raw).strip()=='<1' and unit=='K':
            scale=1.;kind='reported_upper_bound'
            interpretation='u(T)<1 K conservatively represented by Gaussian SD=1 K; bound-to-scale modeling approximation'
        elif isinstance(raw,(int,float)) and float(raw)>0 and unit=='K':
            scale=float(raw);kind='reported_numeric_unspecified_coverage'
            interpretation='Reported magnitude treated as Gaussian SD; coverage assumption because workbook does not specify it'
        else:
            raise ValueError('Uninterpreted literature T uncertainty: '+str(raw)+' '+unit)
        rows[(system,i+2)]=dict(system=system,source_row=i+2,T_K=float(row['Value']),
            reported_uncertainty_raw=None if pd.isna(raw) else str(raw),reported_unit=None if pd.isna(raw) else unit,
            reported_model_sd_K=scale,reported_uncertainty_kind=kind,interpretation=interpretation,
            source=str(row['Value Source']),source_workbook=str(workbook),source_sheet='SLE Temperature')
    for system,raw in ctx['raw'].items():
        for r in raw.itertuples(index=False,name=None):
            x,t,index=r
            found=rows[(system,int(index))]
            if not np.isclose(t,found['T_K'],rtol=0,atol=1e-6):
                raise ValueError('Temperature/source-row mismatch; do not change study observations')
    return rows

def soften_factors(factors,noise_rows,assumed):
    result=[]
    for f in factors:
        f=dict(f)
        if f['kind'] in ('upper_bound','unassigned_liquidus'):
            n=noise_rows[(f['system'],int(f['source_row']))]
            reported=n['reported_model_sd_K'] or 0.
            variance=reported**2+assumed**2
            f.update(reported_temperature_scale_K=reported,assumed_extra_SD_K=assumed,
                mixture_variance_K2=variance,reported_scale_interpretation=n['interpretation'])
            if f['kind']=='upper_bound':
                f['softness_K']=float(np.sqrt(1.+variance))
                f['origin']+='; model tolerance and mixture-noise scales combined in quadrature'
            else:
                f['observation_sd_K']=float(np.sqrt(REGULARIZATION_K**2+variance))
        result.append(f)
    return result

def fit_mode(payload):
    output,regime,assumed,mode=payload
    torch.set_num_threads(1)
    ctx=context(2);assignments,assigned,properties=prepare(ctx)
    properties=endpoint_policy(ctx,assigned,properties)
    training=assigned[~assigned.heldout_system].copy();noise_rows=inputs(ctx)
    coefficients=pd.read_csv(BASE/'03_van_laar_mean'/mode/'van_laar_training_pair_parameters.csv')
    pairs={r['system']:r for r in coefficients.to_dict('records')}
    collections=[]
    for name,kind in CASES:
        case=output/name/regime/mode;case.mkdir(parents=True,exist_ok=True)
        models=case/'models';models.mkdir(exist_ok=True)
        training.to_csv(case/'assigned_training_observations.csv',index=False)
        experts={};fits=[];noise_tables=[]
        for key,group in training.groupby('primary_key'):
            expert=MixtureTemperatureExpert(group,properties[key],mode=='descriptor',kind,pairs,noise_rows,assumed)
            path=models/slug(expert.name)
            if path.with_suffix('.pt').exists():
                state=torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)
                if not torch.equal(state['train_y'],expert.ty) or not torch.equal(state['train_x'],expert.x):
                    raise ValueError('Checkpoint data differ: '+str(path))
                expert.set_vector(state['parameter_vector'].numpy())
                expert.fit_record=json.loads(path.with_suffix('.json').read_text())['fit']
                for p in expert.kernel.parameters():
                    p.requires_grad_(False)
                print('REUSED',name,regime,mode,expert.name,flush=True)
            else:
                print('FIT',name,regime,mode,expert.name,flush=True)
                expert.fit()
            expert.save(path);experts[key]=expert
            pd.DataFrame(expert.observation_rows).to_csv(path.with_suffix('.observations.csv'),index=False)
            nt=pd.DataFrame(expert.mixture_noise_rows);nt['compound']=expert.name;noise_tables.append(nt)
            fits.append(dict(compound=expert.name,**expert.fit_record))
        pd.DataFrame(fits).to_csv(case/'fit_summary.csv',index=False)
        pd.concat(noise_tables,ignore_index=True).to_csv(case/'mixture_noise_observations.csv',index=False)
        if kind=='van_laar':
            coefficients.to_csv(case/'van_laar_training_pair_parameters.csv',index=False)
        base=MixtureTemperatureCollection(experts)
        print('CONSTRAIN',name,regime,mode,flush=True)
        if (case/'MODELS_COMPLETED.json').exists():
            collection=CoordinatedExperts.from_saved(base,case)
        else:
            collection=coordinate(ctx,base,assignments,assigned,case,monotonicity=True,
                factor_transform=lambda factors:soften_factors(factors,noise_rows,assumed))
        collection.experts=experts
        dump(case/'MODELS_COMPLETED.json',dict(ep_converged=collection.ep_converged,experts=len(experts),assumed_extra_SD_K=assumed))
        dump(case/'base_model_reference.json',dict(models='models',mean_kind=kind,assumed_extra_SD_K=assumed,
            van_laar_coefficients='Frozen training-only coefficients from retained zero-mixture-noise benchmark',
            remaining_issue='GP rebounds and between-site slope reversals remain unresolved; shape prior is soft'))
        collections.append(collection)
        print('CONSTRAINED',name,regime,mode,'converged',collection.ep_converged,flush=True)
    # Fixed configurations and all three fits for this regime are frozen before held-out predictions.
    import data_processing.report_component_experts as reporting
    for (name,kind),collection in zip(CASES,collections):
        case=output/name/regime/mode
        reporting.STAGES[3]=name
        label=kind+' mean, '+('reported u(T)' if assumed==0 else 'reported + 2 K assumed SD')
        reporting.report_stage(output,case,ctx,collection,assignments,assigned,properties,4,mode,
            endpoint_records=properties,comparison_label=label)
        diagnostics=[]
        for (system,c),meta in sorted(ctx['metadata'].items()):
            grid=np.linspace(.05,1.,151)
            req=[request(ctx,system,c,x) for x in grid]
            dreq=[dict(r,op=1) for r in req]
            mean,var,_=collection.predict(req,full_cov=False)
            slope,svar,_=collection.predict(dreq,full_cov=False)
            curvature=np.gradient(slope,grid)
            group=assigned[assigned.system.eq(system)&assigned.component_index.eq(c)]
            inside=(grid>=group.x_i.min())&(grid<=group.x_i.max())
            for scope,mask in [('x_0.05_to_1',np.ones(len(grid),dtype=bool)),('observed_branch_span',inside)]:
                yy=mean[mask];ss=slope[mask];xx=grid[mask];cc=curvature[mask]
                diagnostics.append(dict(system=system,component_index=c,solid_name=meta['solid_name'],
                    heldout_system=system==HOLDOUT,scope=scope,n_grid_points=len(xx),
                    negative_slope_points=int((ss<0).sum()),
                    slope_sign_changes=int((ss[1:]*ss[:-1]<0).sum()),
                    max_downward_excursion_K=float(np.max(np.maximum.accumulate(yy)-yy)) if len(yy) else None,
                    integrated_squared_curvature=float(np.trapz(cc**2,xx)) if len(xx)>1 else None))
        pd.DataFrame(diagnostics).to_csv(case/'smoothness_diagnostics.csv',index=False)
        # Expose mixture-noise and optimizer status next to the inherited reports.
        page=case/'index.html'
        extra='<p>Mixture temperature noise: '+label+'. Values unchanged. <a href="mixture_noise_observations.csv">Pointwise reported and assumed scales</a>. <a href="smoothness_diagnostics.csv">Smoothness and remaining rebounds</a>. <a href="fit_summary.csv">Optimizer status</a>. Joint fit converged: '+str(collection.ep_converged)+'.</p>'
        page.write_text(page.read_text().replace('</body>',extra+'</body>'))
        print('REPORTED',name,regime,mode,flush=True)
    return regime,mode

def finish(output):
    torch.set_num_threads(1);ctx=context(2);noise_rows=inputs(ctx)
    summaries=[];smooth=[];numerical=[];root_links=[]
    for name,kind in CASES:
        stage_links=[]
        for regime,assumed in REGIMES:
            links=[]
            for mode in ('identity','descriptor'):
                case=output/name/regime/mode
                for file,collector in [('liquidus_summary.csv',summaries),('smoothness_diagnostics.csv',smooth)]:
                    table=pd.read_csv(case/file);table['mean_case']=name;table['noise_regime']=regime;table['partner_mode']=mode;collector.append(table)
                info=json.loads((case/'coordination_numerics.json').read_text())
                numerical.append(dict(mean_case=name,noise_regime=regime,partner_mode=mode,**info))
                links.append((mode+' phase diagrams, temperature-gap maps and expert curves',mode+'/index.html'))
            write_index(output/name/regime/'index.html',kind+' mean: '+regime,
                'Reported u(T)<1 K represented conservatively by a Gaussian 1 K scale. Missing reported uncertainty remains unassigned. Additional assumed SD = '+str(assumed)+' K; variance = '+str(assumed**2)+' K2. Observations and held-out split unchanged.',links)
            stage_links.append((regime,regime+'/index.html'))
        write_index(output/name/'index.html',name,
            'Two mixture-temperature likelihood comparisons, retaining the same compound experts, pure-property spread, soft monotonicity and phase factors. GP rebounds remain an unresolved issue.',stage_links)
        root_links.append((name,name+'/index.html'))
    scores=pd.concat(summaries,ignore_index=True);scores.to_csv(output/'liquidus_summary.csv',index=False)
    pd.concat(smooth,ignore_index=True).to_csv(output/'smoothness_diagnostics.csv',index=False)
    pd.DataFrame(numerical).to_csv(output/'constraint_numerics.csv',index=False)
    overlays=output/'noise_comparison_phase_diagrams';overlays.mkdir(exist_ok=True);links=[]
    for mode in ('identity','descriptor'):
        for system in sorted({s for s,c in ctx['metadata']}):
            fig,axes=plt.subplots(1,3,figsize=(17,5.5),layout='constrained',sharey=True)
            raw=ctx['raw'][system]
            scales=np.array([noise_rows[(system,int(r))]['reported_model_sd_K'] or 0. for r in raw['Source Row']])
            for ax,(name,kind) in zip(axes,CASES):
                old=pd.read_csv(BASE/name/mode/'plots'/(slug(system)+'_phase_curve.csv'))
                ax.plot(old.x1,old.stable_liquidus_K,c='gray',ls='--',label='Retained: no mixture-T noise')
                for (regime,assumed),color in zip(REGIMES,['tab:blue','tab:orange']):
                    curve=pd.read_csv(output/name/regime/mode/'plots'/(slug(system)+'_phase_curve.csv'))
                    ax.plot(curve.x1,curve.stable_liquidus_K,color=color,lw=2,
                        label='Reported scales' if assumed==0 else 'Reported + assumed 2 K SD')
                    ax.fill_between(curve.x1,curve.stable_lower_95_K,curve.stable_upper_95_K,color=color,alpha=.08)
                    for c in (0,1):
                        ax.plot(curve.x1,curve['branch_'+str(c)+'_K'],color=color,lw=.7,alpha=.5)
                ref=reference_curve(ctx,system)
                ax.plot(ref.x1,ref.stable_liquidus_K,'k:',lw=1,label='Code 11 sparse reference')
                ax.errorbar(raw.x1,raw.T_K,yerr=scales,fmt='o',ms=3,c='black',elinewidth=.7,capsize=2,
                    label='Observed; bars use reported scales where available')
                ax.set(title=kind+' mean',xlabel='Stored component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
                ax.grid(alpha=.2);ax.legend(fontsize=6)
            fig.suptitle(system+' — '+mode+(' — held-out system' if system==HOLDOUT else '')+
                '\nThin lines show both solid branches. Bands are latent-function uncertainty. Assumed extra noise is a sensitivity setting.',fontsize=10)
            image=slug(system)+'_'+mode+'.png';fig.savefig(overlays/image,dpi=125);plt.close(fig)
            links.append((system+' — '+mode,image))
    write_index(overlays/'index.html','Mixture-temperature noise: all three mean cases',
        'Each panel compares the retained zero-mixture-noise fit, reported uncertainty and reported plus an assumed 2 K SD. Reported bounds are not exact SD measurements. Code 11 uses sparse local data; training budgets differ. No hold-out tuning.',links)
    # Record the prior benchmark scores without changing its outputs.
    old=pd.read_csv(BASE/'liquidus_summary.csv');old.to_csv(output/'retained_zero_mixture_noise_scores.csv',index=False)
    notes='Mixture-temperature uncertainty is now part of the likelihood, with separate reported and assumed variance components. Pure-property spread and the .1 K numerical nugget remain separate. No recorded central temperatures, branch labels or data splits were changed. Rebounds and between-site reversals remain unresolved; added noise is not a monotonicity guarantee. All noise settings were fixed before held-out evaluation. Literature coverage and assumptions are in inputs/temperature_uncertainty_provenance.csv. van Laar coefficient uncertainty is not included and held-out pairs retain the ideal fallback.'
    write_index(output/'index.html','Mixture-temperature noise comparisons',notes,
        root_links+[('Before/after phase diagrams: all three means','noise_comparison_phase_diagrams/index.html'),
            ('Liquidus scores','liquidus_summary.csv'),('Retained zero-noise scores','retained_zero_mixture_noise_scores.csv'),
            ('Smoothness and remaining rebounds','smoothness_diagnostics.csv'),('Joint-fit convergence','constraint_numerics.csv'),
            ('Reported uncertainty provenance','inputs/temperature_uncertainty_provenance.csv'),
            ('Assumptions and reproducibility','run_manifest.json')])
    inventory=dict(mean_cases=3,noise_regimes=2,partner_modes=2,mixtures_per_fit=31,
        phase_plots=len(list(output.glob('0*/0*/*/plots/*_phase_comparison.png'))),
        temperature_gap_maps=len(list(output.glob('0*/0*/*/plots/*_temperature_gap_contours.png'))),
        expert_plots=len(list(output.glob('0*/0*/*/plots/expert_*.png'))),
        overlay_plots=len(list(overlays.glob('*.png'))),
        converged_joint_fits=sum(bool(r['ep_converged']) for r in numerical),joint_fits=len(numerical))
    dump(output/'COMPLETED.json',inventory);print('COMPLETED',json.dumps(inventory),flush=True)

def main():
    parser=argparse.ArgumentParser(parents=[boot]);parser.add_argument('--output',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    output=args.output or ROOT/'data/output/20261201'/('mixture_temperature_noise_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S'))
    output=output.resolve();output.mkdir(parents=True,exist_ok=True);print('OUTPUT',output,flush=True)
    torch.set_num_threads(1);ctx=context(2);noise_rows=inputs(ctx)
    assignments,assigned,props=prepare(ctx);props=endpoint_policy(ctx,assigned,props)
    inp=output/'inputs';inp.mkdir(exist_ok=True)
    table=pd.DataFrame(noise_rows.values());table['in_benchmark']=table.system.isin({s for s,c in ctx['metadata']})
    table['heldout_system']=table.system.eq(HOLDOUT);table.to_csv(inp/'temperature_uncertainty_provenance.csv',index=False)
    assigned.to_csv(inp/'unchanged_assigned_observations.csv',index=False)
    assignments.to_csv(inp/'unchanged_branch_assignments.csv',index=False)
    pd.DataFrame(props.values()).to_csv(inp/'pure_property_policy.csv',index=False)
    source_files=[SOURCE/'data/input/mixture_literature.xlsx',
        SOURCE/'data/input/pure_component_literature.xlsx',SOURCE/'data/input/pure_component_literature_averaged.xlsx']
    before={str(p):digest(p) for p in source_files}
    if (output/'run_manifest.json').exists():
        old=json.loads((output/'run_manifest.json').read_text())
        if old['source_hashes']!=before:
            raise ValueError('Source workbooks changed; start a new output directory')
    manifest=dict(date='2026-12-01',source_repository=str(SOURCE),baseline_study=str(BASE),source_hashes=before,
        cases=CASES,noise_regimes=REGIMES,heldout_system=HOLDOUT,
        model='Same symmetric component experts and direct branch-T targets; kernel hyperparameters refitted per noise regime',
        variance='Independent pointwise reported scale squared + assumed extra SD squared + separate numerical nugget squared',
        literature_policy='u(T)<1 K conservatively mapped to Gaussian SD=1 K; explicitly an approximation to a reported bound, not an exact measured SD',
        missing_uncertainty='Missing remains unassigned. Reported-only fit has no added measurement variance at those points; numerical regularization retained.',
        assumed_noise='Additional Gaussian 2 K SD, variance 4 K2, independent of reported scales; sensitivity assumption, not measured variance',
        factor_noise='Other-branch bound combines original 1 K model softness with mixture variance. Unknown-minimum max likelihood uses pointwise mixture variance and numerical nugget. Intersection/derivative factors unchanged.',
        pure_properties='Prior supported Tm/Hfus spreads, explicit pure endpoints and linearized joint property conditioning unchanged; no added mixture noise on pure endpoints',
        van_laar='Training-only mean coefficients frozen from retained baseline across noise regimes to isolate noise effect; not fit to held-out data',
        residual_noise='No random jitter or source-value edits; observations are noisy likelihood targets',
        unresolved='Remaining GP rebounds and oscillations require further model work; soft monotonicity does not prohibit local reversals',
        evaluation='Same 31-system benchmark, dense training set and held-out chemical system; no held-out tuning. Code 11 is an unequal sparse-data-budget reference.',
        tests='No tests added or run; requested scientific fits and reporting only')
    dump(output/'run_manifest.json',manifest)
    snap=output/'source_snapshot'
    for f in LEGACY_FILES:
        dest=snap/'legacy'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(SOURCE/f,dest)
    for f in ['models/mixture_temperature_noise.py','data_processing/run_mixture_temperature_noise.py']:
        dest=snap/'Eutectics'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
    for p in source_files:
        dest=inp/'Eutectics_'/p.name
        dest.parent.mkdir(exist_ok=True);shutil.copy2(p,dest)
    shutil.copy2(BASE/'run_manifest.json',inp/'retained_baseline_manifest.json')
    baseline_snapshot=inp/'retained_baseline';baseline_snapshot.mkdir(exist_ok=True)
    for name,kind in CASES:
        for mode in ('identity','descriptor'):
            dest=baseline_snapshot/name/mode;dest.mkdir(parents=True,exist_ok=True)
            for file in ['liquidus_summary.csv','branch_fit_summary.csv','van_laar_training_pair_parameters.csv']:
                src=BASE/name/mode/file
                if src.exists():
                    shutil.copy2(src,dest/file)
    environment=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__)
    dump(output/'environment.json',environment)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        tasks=[(output,regime,assumed,mode) for regime,assumed in REGIMES for mode in ('identity','descriptor')]
        for future in as_completed([executor.submit(fit_mode,t) for t in tasks]):
            print('REGIME/MODE COMPLETE',future.result(),flush=True)
    finish(output)
    after={str(p):digest(p) for p in source_files}
    dump(output/'source_preservation.json',dict(before=before,after=after,workbooks_unchanged=before==after))
    print('OUTPUT COMPLETE',output,flush=True)

if __name__=='__main__':
    main()
