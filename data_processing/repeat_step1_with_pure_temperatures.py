"""Step-1 repeat: pure melting values in fitting data, with supported source SD."""
import argparse
import hashlib
import json
import multiprocessing
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from models.pure_endpoint_training_expert import PureEndpointTrainingExpert,PureEndpointCollection
from data_processing.run_component_expert_study import prepare,BASELINE
from data_processing.run_partner_sharing_study import context,slug,dump,write_index,HOLDOUT,reference_curve
from data_processing.report_component_experts import report_stage
from data_processing.melting_point_std_inputs import source_hashes

ORIGINAL=ROOT/'data/output/20261201/component_expert_study_130346_617003'
FILES=['models/pure_endpoint_training_expert.py','data_processing/repeat_step1_with_pure_temperatures.py',
    'models/PURE_TEMPERATURE_TRAINING.md','models/component_liquidus_experts.py',
    'data_processing/report_component_experts.py','data_processing/run_component_expert_study.py',
    'data_processing/run_partner_sharing_study.py','data_processing/melting_point_std_inputs.py']


def endpoint_policy(ctx,assigned,properties):
    table=pd.read_csv(BASELINE/'selected_properties_with_pure_property_SD.csv')
    result={}
    for primary,group in assigned.groupby('primary_key'):
        record=dict(properties[primary])
        matches=[table[(table.system==r.system)&(table.component_index==r.component_index)].iloc[0]
            for r in group[['system','component_index']].drop_duplicates().itertuples(index=False)]
        consistent=all(np.isclose(p.Tm_K,record['Tm_K'],rtol=0,atol=1e-6) and p.Tm_source_type=='literature' for p in matches)
        eligible=bool(record['Tm_source_type']=='literature' and consistent and np.isfinite(record['Tm_K']) and record['Tm_K']>0)
        record.update(endpoint_training_eligible=eligible,
            endpoint_source_SD_applied=bool(eligible and record['Tm_prior_eligible']),
            endpoint_policy='Included literature pure-Tm observation' if eligible else 'Excluded SLE-derived or inconsistent endpoint',
            missing_source_SD_policy='Keep SD unassigned and central value fixed for conditional fit; retain common statistical nugget')
        result[primary]=record
    return result


def paired_phase(ctx,system,original,new,policy,path,mode):
    teacher=reference_curve(ctx,system);raw=ctx['raw'][system]
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    ax.plot(teacher.x1,teacher.stable_liquidus_K,c='black',ls=':',lw=1.7,label='Code 11 sparse 2-point reference')
    ax.plot(original.x1,original.stable_liquidus_K,c='tab:gray',ls='--',lw=2,label='Original step 1: SLE data only')
    ax.plot(new.x1,new.stable_liquidus_K,c='tab:purple',lw=2,label='Repeat step 1: SLE + pure-Tm fitting data')
    ax.fill_between(original.x1,original.stable_lower_95_K,original.stable_upper_95_K,color='gray',alpha=.08)
    ax.fill_between(new.x1,new.stable_lower_95_K,new.stable_upper_95_K,color='tab:purple',alpha=.16,label='Repeat: latent-function 95% envelope')
    ax.scatter(raw.x1,raw.T_K,c='black',s=23,label='Observed mixture SLE',zorder=6)
    labels=set()
    for c in (0,1):
        p=policy[ctx['metadata'][(system,c)]['primary_key']];x=1. if c==0 else 0.
        if p['endpoint_training_eligible']:
            with_sd=p['endpoint_source_SD_applied']
            label=('Pure-Tm training value' if system!=HOLDOUT else 'Pure-Tm reference; task held out')+(' +/-1 source SD' if with_sd else '; source SD unassigned')
            display=label if label not in labels else None
            if with_sd:
                ax.errorbar([x],[p['Tm_K']],yerr=[p['Tm_std_K']],fmt='D',mfc='white',mec='black',ecolor='black',capsize=4,label=display,zorder=8,clip_on=False)
            else:
                ax.scatter([x],[p['Tm_K']],marker='D',s=45,facecolors='white',edgecolors='black',label=display,zorder=8,clip_on=False)
        else:
            label='SLE-extrapolated endpoint excluded';display=label if label not in labels else None
            ax.scatter([x],[p['Tm_K']],marker='x',c='gray',s=40,label=display,zorder=8,clip_on=False)
        labels.add(label)
    notice='Held-out mixture: no mixture rows or endpoint task copies fitted' if system==HOLDOUT else 'Same dense branch data, same GP kernel, additional pure endpoints'
    ax.set(title=system+' — '+mode+'\n'+notice,xlabel='Stored component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
    ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(path,dpi=135);plt.close(fig)


def run_mode(payload):
    root,mode=payload;torch.set_num_threads(1)
    ctx=context(2);assignments,assigned,properties=prepare(ctx)
    policy=endpoint_policy(ctx,assigned,properties)
    training=assigned[~assigned.heldout_system].copy()
    case=root/mode;case.mkdir(exist_ok=True)
    if (case/'ENDPOINT_REPEAT_COMPLETED.json').exists():
        return mode
    modeldir=case/'models';modeldir.mkdir(exist_ok=True)
    training.to_csv(case/'assigned_training_observations.csv',index=False)
    experts={};fits=[];all_rows=[];pure_rows=[];residuals=[]
    for key,group in training.groupby('primary_key'):
        expert=PureEndpointTrainingExpert(group,policy[key],mode=='descriptor')
        path=modeldir/slug(expert.name)
        if path.with_suffix('.pt').exists() and path.with_suffix('.json').exists():
            state=torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)
            if not torch.equal(state['train_x'],expert.x) or not torch.equal(state['train_y'],expert.ty):
                raise ValueError('Pure-endpoint checkpoint inputs differ')
            expert.set_vector(state['parameter_vector'].numpy())
            expert.fit_record=json.loads(path.with_suffix('.json').read_text())['fit']
            for parameter in expert.kernel.parameters():
                parameter.requires_grad_(False)
        else:
            print('FIT PURE ENDPOINT',mode,expert.name,'SLE',len(group),'pure',expert.n_endpoint_rows,flush=True)
            expert.fit()
        expert.save(path);experts[key]=expert
        fits.append(dict(compound=expert.name,n_SLE_rows=len(group),n_pure_endpoint_rows=expert.n_endpoint_rows,
            source_SD_applied=expert.endpoint_SD_applied,**expert.fit_record))
        rows=pd.DataFrame(expert.observation_rows);rows['expert_compound']=expert.name;rows['primary_key']=key
        rows.to_csv(path.with_suffix('.observations.csv'),index=False);all_rows.append(rows)
        pure=rows[rows.role.eq('pure_melting_training_observation')].copy();pure_rows.append(pure)
        for row in pure.itertuples(index=False):
            query=expert.pack_query([1.],row.partner_key,row.descriptor)
            mu,var,_=expert.predict_packed(query,full_cov=False)
            residuals.append(dict(compound=expert.name,primary_key=key,partner_key=row.partner_key,
                Tm_source_K=row.target,source_SD_K=row.source_SD_K,source_SD_applied=row.source_SD_applied,
                fitted_endpoint_K=float(mu[0]),posterior_SD_K=float(np.sqrt(max(0,var[0]))),
                endpoint_residual_K=float(mu[0]-row.target)))
    pd.DataFrame(fits).to_csv(case/'fit_summary.csv',index=False)
    pd.concat(all_rows,ignore_index=True).to_csv(case/'all_fitting_observations.csv',index=False)
    pd.concat(pure_rows,ignore_index=True).to_csv(case/'pure_endpoint_training_observations.csv',index=False)
    pd.DataFrame(residuals).to_csv(case/'pure_endpoint_training_residuals.csv',index=False)
    # All fits are frozen before any held-out comparisons are read.
    collection=PureEndpointCollection(experts)
    report_stage(root,case,ctx,collection,assignments,assigned,policy,1,mode,endpoint_records=policy)
    boundary=pd.read_csv(case/'pure_boundary_posteriors.csv')
    before=pd.read_csv(ORIGINAL/'01_dense_component_branches'/mode/'pure_boundary_posteriors.csv')
    boundary=boundary.merge(before[['system','component_index','predicted_pure_T_K','predicted_pure_SD_K']].rename(
        columns=dict(predicted_pure_T_K='original_step1_pure_T_K',predicted_pure_SD_K='original_step1_pure_SD_K')),
        on=['system','component_index'],validate='one_to_one')
    for column in ('source_Tm_K','source_SD_K','endpoint_training_in_this_task','source_SD_applied'):
        boundary[column]=np.nan if column.endswith('_K') else False
    for i,row in boundary.iterrows():
        p=policy[ctx['metadata'][(row.system,int(row.component_index))]['primary_key']]
        boundary.loc[i,'source_Tm_K']=p['Tm_K']
        boundary.loc[i,'source_SD_K']=p['Tm_std_K'] if p['endpoint_source_SD_applied'] else np.nan
        boundary.loc[i,'endpoint_training_in_this_task']=bool(p['endpoint_training_eligible'] and row.system!=HOLDOUT)
        boundary.loc[i,'source_SD_applied']=p['endpoint_source_SD_applied']
    boundary.to_csv(case/'pure_endpoint_before_after.csv',index=False)
    comparison=case/'before_after';comparison.mkdir(exist_ok=True);links=[]
    for system in sorted({s for s,c in ctx['metadata']}):
        old=pd.read_csv(ORIGINAL/'01_dense_component_branches'/mode/'plots'/(slug(system)+'_phase_curve.csv'))
        new=pd.read_csv(case/'plots'/(slug(system)+'_phase_curve.csv'))
        image=slug(system)+'_pure_endpoint_comparison.png'
        paired_phase(ctx,system,old,new,policy,comparison/image,mode);links.append((system,image))
    write_index(comparison/'index.html','Step 1 before/after pure-temperature training: '+mode,
        'The original step-1 model is unchanged. The repeat adds literature pure-Tm data at the appropriate own-compound endpoint and refits the same covariance. Recorded source spread is common across partner copies. Missing SD remains unassigned. No slope prior or phase-coordination factor is added.',links)
    page=case/'index.html';html=page.read_text()
    html=html.replace('Step 1: 01_dense_component_branches','Step 1 repeat: pure-Tm fitting observations')
    intro='<p><strong>Pure melting temperatures are in the fitting observation vector.</strong> Literature endpoints without source SD are held fixed for this conditional fit; their physical uncertainty remains unassigned. The SLE-extrapolated TMA bromide value is excluded. Endpoint error bars show one supported between-source SD. No slope prior or phase coordination is applied.</p>'
    extra='<li><a href="before_after/index.html">Original step 1 versus pure-endpoint repeat</a></li><li><a href="all_fitting_observations.csv">All observations entering the optimizer</a></li><li><a href="pure_endpoint_training_observations.csv">Pure endpoint training rows</a></li><li><a href="pure_endpoint_training_residuals.csv">Pure endpoint fit and source SD</a></li><li><a href="pure_endpoint_before_after.csv">Pure endpoint posterior before/after</a></li>'
    html=html.replace('<ul>',intro+'<ul>'+extra,1);page.write_text(html)
    dump(case/'ENDPOINT_REPEAT_COMPLETED.json',dict(experts=len(experts),SLE_rows=len(training),
        pure_endpoint_rows=sum(e.n_endpoint_rows for e in experts.values()),
        literature_compounds=sum(p['endpoint_training_eligible'] for p in policy.values()),
        compounds_with_supported_SD=sum(p['endpoint_source_SD_applied'] for p in policy.values())))
    return mode


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=args.output or ROOT/'data/output/20261201'/('step1_pure_Tm_training_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=args.resume);print('OUTPUT',root,flush=True)
    torch.set_num_threads(1);ctx=context(2);assignments,assigned,properties=prepare(ctx)
    policy=endpoint_policy(ctx,assigned,properties);before=source_hashes()
    inputs=root/'inputs';inputs.mkdir(exist_ok=True)
    pd.DataFrame(policy.values()).to_csv(inputs/'pure_endpoint_policy.csv',index=False)
    assigned.to_csv(inputs/'assigned_SLE_observations.csv',index=False)
    assignments.to_csv(inputs/'unchanged_branch_assignments.csv',index=False)
    for name in ('selected_properties_with_pure_property_SD.csv','melting_point_SD_eligibility.csv'):
        shutil.copy2(BASELINE/name,inputs/name)
    manifest=dict(date='2026-12-01',original_step1=str((ORIGINAL/'01_dense_component_branches').relative_to(ROOT)),
        source_hashes_before=before,input_contract='One expert per compound; own x_i, other-compound identity/descriptor, own-solid branch T.',
        change='Explicit literature pure-Tm fitting observations at own x_i=1 for every training partner task. Same dense mixture rows and same step-1 covariance/mean/scaling/optimizer starts.',
        endpoint_eligibility='Literature source, positive finite value, consistent selected mean across partner tasks; the inherited SLE-extrapolated TMA bromide value is excluded.',
        uncertainty='Use only supported recorded multi-source Tm SD. Common pure-Tm source covariance across every partner copy; no sqrt(n) reduction. No new mixture-temperature uncertainty.',
        missing_SD='No SD is invented. Literature means without supported SD are fixed only in this conditional fit. The existing 0.1 K statistical/numerical nugget does not stand in for an unknown source SD.',
        Gaussian_interpretation='A GP observation with source variance is mathematically equivalent to soft boundary conditioning. Relative to old step 2, this repeat includes all 18 eligible literature compounds rather than only the five with supported SD.',
        exclusions='No fusion enthalpy, slope observations, phase-coordination constraints or unassigned-minimum likelihood. Original 30 minimum labels remain unassigned and unfitted.',
        holdout='Same designated system excluded from mixture fitting and endpoint task copies. Pure data from training partner tasks may transfer through the expert covariance; unseen-task endpoints remain predictions.',
        reported_uncertainty='Conditional latent-function posterior plus exact fixed-hyperparameter error budgets for process, numerical regularization and pure-Tm endpoint-source contribution. Source SD itself is unchanged.',
        tests='No test suite added or run; requested fits and scientific reporting executed.')
    if args.resume and (root/'run_manifest.json').exists():
        previous=json.loads((root/'run_manifest.json').read_text())
        if previous['source_hashes_before']!=before:
            raise ValueError('Workbook hashes changed; use a new output folder')
    dump(root/'run_manifest.json',manifest)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(run_mode,(root,m)) for m in ('identity','descriptor')]):
            print('MODE COMPLETED',future.result(),flush=True)
    finish(root,manifest)
    after=source_hashes();dump(root/'source_preservation.json',dict(before=before,after=after,workbooks_unchanged=before==after))
    hashes=[]
    for relative in FILES:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target);hashes.append(dict(file=relative,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    pd.DataFrame(hashes).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    dump(root/'COMPLETED.json',dict(modes=2,mixtures=31,literature_endpoint_compounds=18,supported_source_SD_compounds=5,workbooks_unchanged=before==after))
    print('COMPLETED',root,flush=True)


def finish(root,manifest):
    summary_rows=[];own_rows=[];endpoint=[]
    for mode in ('identity','descriptor'):
        new=root/mode;old=ORIGINAL/'01_dense_component_branches'/mode
        for label,directory in [('Original step 1',old),('Step 1 + pure Tm',new)]:
            frame=pd.read_csv(directory/'liquidus_predictions.csv')
            frame=frame[frame.model.eq('Dense component experts')]
            for group,g in frame.groupby('evaluation_group'):
                summary_rows.append(dict(partner_mode=mode,model=label,evaluation_group=group,n_points=len(g),
                    RMSE_K=float(np.sqrt(np.mean(g.error_K**2)))))
            branches=pd.read_csv(directory/'branch_fit_summary.csv')
            for row in branches.itertuples(index=False):
                own_rows.append(dict(partner_mode=mode,model=label,heldout_system=bool(row.heldout_system),
                    own_branch_RMSE_K=row.own_branch_RMSE_K,n_points=row.n_points,
                    competing_branch_violations_over_1_K=row.n_competing_branch_violations_over_1_K))
        refs=pd.read_csv(new/'liquidus_predictions.csv')
        for (label,group),g in refs[refs.model.ne('Dense component experts')].groupby(['model','evaluation_group']):
            summary_rows.append(dict(partner_mode=mode,model=label,evaluation_group=group,n_points=len(g),
                RMSE_K=float(np.sqrt(np.mean(g.error_K**2)))))
        e=pd.read_csv(new/'pure_endpoint_before_after.csv');e['partner_mode']=mode;endpoint.append(e)
    summary=pd.DataFrame(summary_rows);summary.to_csv(root/'before_after_liquidus_scores.csv',index=False)
    own=pd.DataFrame(own_rows);own.to_csv(root/'before_after_own_branch_scores.csv',index=False)
    pd.concat(endpoint,ignore_index=True).to_csv(root/'pure_endpoint_before_after.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    groups=['training_assigned_branch','training_unassigned_minimum','heldout_system']
    for row,mode in enumerate(('identity','descriptor')):
        for col,group in enumerate(groups):
            ax=axes[row,col]
            selected=summary[(summary.partner_mode==mode)&summary.evaluation_group.eq(group)]
            labels=['Original step 1','Step 1 + pure Tm','Code 11 sparse 2-point','Activity GP sparse 2-point']
            values=[float(selected[selected.model.eq(label)].RMSE_K.iloc[0]) for label in labels]
            bars=ax.bar(np.arange(4),values,color=['gray','tab:purple','black','tab:blue'])
            ax.bar_label(bars,labels=[format(v,'.2f') for v in values],padding=3,fontsize=8)
            ax.set_xticks(np.arange(4),['Original step 1','+ pure-Tm data','Code 11 (sparse)','Activity GP (sparse)'],rotation=20,ha='right',fontsize=8)
            ax.set(title=mode+'\n'+group.replace('_',' '),ylabel='Stable-liquidus RMSE / K')
            ax.margins(y=.2);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Step 1 repeated with pure melting temperatures in the fitting data\n'+
        'Same dense SLE rows; five supported source SDs, other literature endpoints held fixed conditionally. Sparse reference budgets differ.',fontsize=11)
    fig.savefig(root/'before_after_comparison.png',dpi=135);plt.close(fig)
    write_index(root/'index.html','Step 1 + pure melting temperatures as fitting observations',
        'Nineteen symmetric compound experts retain the original step-1 structure. Eighteen have literature pure-Tm fitting data; five carry supported source spread. Missing SD is unassigned, not invented. The inherited SLE-extrapolated TMA bromide endpoint is excluded. All mixture splits and original results are unchanged. Pure-property uncertainties are common across partner copies, and plots distinguish source spread from latent GP uncertainty.',
        [('Identity: fits, phase diagrams, contours and pure error bars','identity/index.html'),
         ('Descriptor: fits, phase diagrams, contours and pure error bars','descriptor/index.html'),
         ('Before/after error figure','before_after_comparison.png'),('Before/after liquidus scores','before_after_liquidus_scores.csv'),
         ('Own-branch fit scores','before_after_own_branch_scores.csv'),('Pure endpoints before/after','pure_endpoint_before_after.csv'),
         ('Endpoint inclusion and missing-SD policy','inputs/pure_endpoint_policy.csv'),
         ('Original four-step study','../'+ORIGINAL.name+'/index.html'),('Assumptions','run_manifest.json'),
         ('Source preservation','source_preservation.json'),('Method','source_snapshot/models/PURE_TEMPERATURE_TRAINING.md')],
        summary.to_html(index=False))


if __name__=='__main__':
    main()
