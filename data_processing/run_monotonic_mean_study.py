"""Soft monotonic compound experts, followed by two thermodynamic mean comparisons."""
import argparse
import hashlib
import json
import shutil
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import ndtr
from models.component_liquidus_experts import ExpertCollection,CoordinatedExperts
from models.thermodynamic_mean_experts import ThermodynamicMeanExpert,fit_van_laar
from data_processing.run_component_expert_study import prepare,coordinate,request
from data_processing.repeat_step1_with_pure_temperatures import endpoint_policy
from data_processing.run_partner_sharing_study import context,slug,dump,write_index,HOLDOUT,snapshot,reference_curve
from data_processing.melting_point_std_inputs import source_hashes
CASES=[('01_soft_monotonicity','constant'),('02_ideal_mean','ideal'),('03_van_laar_mean','van_laar')]
FILES=['models/component_liquidus_experts.py','models/pure_endpoint_training_expert.py',
 'models/thermodynamic_mean_experts.py','data_processing/run_monotonic_mean_study.py',
 'data_processing/run_component_expert_study.py','data_processing/report_component_experts.py',
 'data_processing/repeat_step1_with_pure_temperatures.py','data_processing/run_partner_sharing_study.py',
 'data_processing/melting_point_std_inputs.py','models/MONOTONIC_MEAN_STUDY.md']

def fit_mode(payload):
    root,mode=payload
    torch.set_num_threads(1)
    ctx=context(2);assignments,assigned,properties=prepare(ctx)
    properties=endpoint_policy(ctx,assigned,properties)
    training=assigned[~assigned.heldout_system].copy()
    pairs=fit_van_laar(training,properties)
    collections=[]
    for name,kind in CASES:
        case=root/name/mode;case.mkdir(parents=True,exist_ok=True)
        modeldir=case/'models';modeldir.mkdir(exist_ok=True)
        training.to_csv(case/'assigned_training_observations.csv',index=False)
        if kind=='van_laar':
            pd.DataFrame(pairs.values()).to_csv(case/'van_laar_training_pair_parameters.csv',index=False)
        experts={}
        for key,frame in training.groupby('primary_key'):
            expert=ThermodynamicMeanExpert(frame,properties[key],mode=='descriptor',kind,pairs)
            stem=modeldir/slug(expert.name)
            if stem.with_suffix('.pt').exists():
                state=torch.load(stem.with_suffix('.pt'),map_location='cpu',weights_only=True)
                if not torch.equal(state['train_x'],expert.x) or not torch.equal(state['train_y'],expert.ty):
                    raise ValueError('Checkpoint data differ: '+str(stem))
                expert.set_vector(state['parameter_vector'].numpy())
                expert.fit_record=json.loads(stem.with_suffix('.json').read_text())['fit']
                for parameter in expert.kernel.parameters():
                    parameter.requires_grad_(False)
                print('REUSED',name,mode,expert.name,flush=True)
            else:
                print('FIT',name,mode,expert.name,flush=True)
                expert.fit()
            expert.save(stem)
            pd.DataFrame(expert.observation_rows).to_csv(stem.with_suffix('.observations.csv'),index=False)
            experts[key]=expert
        pd.DataFrame([dict(compound=e.name,**e.fit_record) for e in experts.values()]).to_csv(case/'fit_summary.csv',index=False)
        print('COORDINATE',name,mode,flush=True)
        if (case/'MODELS_COMPLETED.json').exists() and (case/'coordination_posterior.npz').exists():
            collection=CoordinatedExperts.from_saved(ExpertCollection(experts),case)
        else:
            collection=coordinate(ctx,ExpertCollection(experts),assignments,assigned,case,monotonicity=True)
        dump(case/'base_model_reference.json',dict(base_models='models',mean_kind=kind,
             soft_monotonicity='Five fixed own-fraction derivative sites per training branch; dT/dx_i >=0 with probit softness 10 K per unit fraction'))
        collections.append(collection)
        dump(case/'MODELS_COMPLETED.json',dict(experts=len(experts),ep_converged=collection.ep_converged))
        print('FITTED',name,mode,'EP',collection.ep_converged,len(collection.iteration_records),flush=True)
    # No held-out predictions until all model configurations for this mode are frozen.
    import data_processing.report_component_experts as reporting
    for (name,kind),collection in zip(CASES,collections):
        case=root/name/mode
        reporting.STAGES[3]=name
        reporting.report_stage(root,case,ctx,collection,assignments,assigned,properties,4,mode,endpoint_records=properties,comparison_label=kind+" mean + soft monotonicity")
        rows=[]
        for (system,c),meta in sorted(ctx['metadata'].items()):
            grid=np.linspace(.01,1.,101)
            req=[dict(request(ctx,system,c,x),op=1) for x in grid]
            mean,var,_=collection.predict(req,full_cov=False)
            sd=np.sqrt(np.maximum(var,0.))
            for x,m,s in zip(grid,mean,sd):
                rows.append(dict(system=system,component_index=c,solid_name=meta['solid_name'],x_i=x,
                    slope_K_per_fraction=m,slope_SD_K_per_fraction=s,
                    probability_negative_slope=float(ndtr(-m/max(s,1e-12))),
                    negative_mean_slope=bool(m<0),heldout_system=system==HOLDOUT,
                    constraint_grid='.05,.25,.5,.75,1; training partners only'))
        pd.DataFrame(rows).to_csv(case/'monotonicity_diagnostics.csv',index=False)
        # Correct inherited generic heading and expose new comparison-specific metadata.
        index=case/'index.html';text=index.read_text()
        text=text.replace('Step 4:',name+':')
        index.write_text(text)
        print('REPORTED',name,mode,flush=True)
    return mode

def finish(root):
    torch.set_num_threads(1);ctx=context(2)
    summaries=[];branches=[];monotonic=[];constraint_effects=[];numerics=[]
    for name,kind in CASES:
        links=[]
        for mode in ('identity','descriptor'):
            case=root/name/mode
            numerical=json.loads((case/'coordination_numerics.json').read_text())
            numerics.append(dict(comparison=name,partner_mode=mode,**numerical))
            candidates=pd.read_csv(case/'phase_candidate_requests.csv')
            posterior=np.load(case/'coordination_posterior.npz')
            for i,r in candidates[candidates.op.eq(1)].iterrows():
                constraint_effects.append(dict(comparison=name,partner_mode=mode,primary_key=r.primary_key,
                    partner_key=r.partner_key,x_i=r.x_i,initial_slope_K_per_fraction=posterior['initial_mean'][i],
                    final_slope_K_per_fraction=posterior['updated_mean'][i]))
            for file,output in [('liquidus_summary.csv',summaries),('branch_fit_summary.csv',branches)]:
                table=pd.read_csv(case/file);table['comparison']=name;table['partner_mode']=mode;output.append(table)
            d=pd.read_csv(case/'monotonicity_diagnostics.csv')
            for held,g in d.groupby('heldout_system'):
                monotonic.append(dict(comparison=name,partner_mode=mode,heldout_system=bool(held),
                    negative_mean_slope_points=int(g.negative_mean_slope.sum()),query_points=len(g),
                    max_negative_mean_slope_K_per_fraction=float(max(0.,-g.slope_K_per_fraction.min())),
                    mean_probability_negative_slope=float(g.probability_negative_slope.mean())))
            links.append((mode+' phase diagrams, temperature-gap maps and expert curves',mode+'/index.html'))
        write_index(root/name/'index.html',name,
            'Same dense training branches, explicit literature pure-Tm endpoints, soft monotonicity and phase coordination. Mean: '+kind+'. Sparse Code 11 and activity-GP references are preserved. These are temperature-gap maps, not activity-coefficient contours.',
            links+[('Configuration','stage_config.json')])
    summary=pd.concat(summaries,ignore_index=True);summary.to_csv(root/'liquidus_summary.csv',index=False)
    pd.concat(branches,ignore_index=True).to_csv(root/'branch_fit_summary.csv',index=False)
    pd.DataFrame(monotonic).to_csv(root/'monotonicity_summary.csv',index=False)
    pd.DataFrame(constraint_effects).to_csv(root/'slope_constraint_effects.csv',index=False)
    pd.DataFrame(numerics).to_csv(root/'constraint_numerics.csv',index=False)
    dense=summary[summary.model.eq('Dense component experts')]
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    for ax,group in zip(axes,['training_assigned_branch','training_unassigned_minimum','heldout_system']):
        for mode,color in [('identity','tab:blue'),('descriptor','tab:orange')]:
            rows=dense[dense.partner_mode.eq(mode)&dense.evaluation_group.eq(group)]
            vals=[float(rows[rows.comparison.eq(n)].RMSE_K.iloc[0]) for n,k in CASES]
            ax.plot(range(1,4),vals,'o-',color=color,label=mode)
        ax.set(title=group.replace('_',' '),xticks=[1,2,3],xticklabels=['Soft slope','Ideal mean','van Laar mean'],ylabel='RMSE / K')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Same dense data and soft constraints; training panels are in-sample diagnostics',fontsize=11)
    fig.savefig(root/'three_way_error_comparison.png',dpi=135);plt.close(fig)
    overlays=root/'three_way_phase_comparisons';overlays.mkdir(exist_ok=True);links=[]
    for mode in ('identity','descriptor'):
        for system in sorted(ctx['raw']):
            if (system,0) not in ctx['metadata']:
                continue
            fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
            for (name,kind),color in zip(CASES,['tab:blue','tab:orange','tab:purple']):
                path=root/name/mode/'plots'/(slug(system)+'_phase_curve.csv')
                curve=pd.read_csv(path)
                ax.plot(curve.x1,curve.stable_liquidus_K,color=color,label=kind+' mean + soft monotonicity',lw=1.8)
                ax.fill_between(curve.x1,curve.stable_lower_95_K,curve.stable_upper_95_K,color=color,alpha=.07)
            ref=reference_curve(ctx,system)
            ax.plot(ref.x1,ref.stable_liquidus_K,'k:',label='Code 11 sparse 2-point reference')
            raw=ctx['raw'][system];ax.scatter(raw.x1,raw.T_K,c='black',s=20,label='Observed SLE')
            ax.set(title=system+' — '+mode+(' — held-out system' if system==HOLDOUT else ''),
                xlabel='Stored component-1 mole fraction',ylabel='Temperature / K',xlim=(0,1))
            ax.legend(fontsize=8);ax.grid(alpha=.2)
            image=slug(system)+'_'+mode+'.png';fig.savefig(overlays/image,dpi=130);plt.close(fig)
            links.append((system+' — '+mode,image))
    write_index(overlays/'index.html','Three mean comparisons: phase diagrams',
        'All three variants retain the same soft shape and phase factors. Held-out van Laar pairs use an ideal fallback; Code 11 is a locally trained sparse reference.',links)
    write_index(root/'index.html','Soft monotonicity, ideal mean and van Laar mean',
        'Symmetric compound experts fitted directly to branch SLE temperatures. Each expert uses its own mole fraction and its partner identity/descriptor. All three use the same endpoint policy, data split, soft slope grid and phase coordination. No mixture-temperature measurement uncertainty is assigned. Source Tm/Hfus spread is propagated where available; missing SD stays unassigned. van Laar parameter uncertainty is not included. Training diagnostics are in-sample; held-out system evaluation is independent. Sparse benchmarks have unequal training-data budgets.',
        [(n,n+'/index.html') for n,k in CASES]+[
            ('All-three phase overlays','three_way_phase_comparisons/index.html'),
            ('Error comparison','three_way_error_comparison.png'),('Constraint convergence','constraint_numerics.csv'),('Before/after slope constraints','slope_constraint_effects.csv'),('Liquidus scores','liquidus_summary.csv'),('Branch fit and overtopping scores','branch_fit_summary.csv'),
            ('Soft monotonicity diagnostics','monotonicity_summary.csv'),
            ('Scientific assumptions','source_snapshot/models/MONOTONIC_MEAN_STUDY.md'),
            ('Run manifest','run_manifest.json')])
    dump(root/'COMPLETED.json',dict(comparisons=3,partner_modes=2,mixtures=31))

def refresh_captions(root):
    """Re-render saved numerical results only; no model fitting or tuning."""
    from data_processing.report_component_experts import draw_phase,draw_gap
    torch.set_num_threads(1);ctx=context(2)
    assignments,assigned,properties=prepare(ctx);properties=endpoint_policy(ctx,assigned,properties)
    for name,kind in CASES:
        for mode in ('identity','descriptor'):
            case=root/name/mode;plots=case/'plots'
            for system in sorted({s for s,c in ctx['metadata']}):
                stem=slug(system)
                table=pd.read_csv(plots/(stem+'_phase_curve.csv'))
                old=pd.read_csv(plots/(stem+'_sparse_activity_reference.csv'))
                teacher=pd.read_csv(plots/(stem+'_code11_reference.csv'))
                label=kind+' mean + soft monotonicity'
                draw_phase(ctx,system,table,old,teacher,assigned,ctx['raw'][system],
                    plots/(stem+'_phase_comparison.png'),4,mode,properties,label)
                draw_gap(ctx,system,table,old,teacher,ctx['raw'][system],
                    plots/(stem+'_temperature_gap_contours.png'),4,mode,label)
            boundary=pd.read_csv(case/'pure_boundary_posteriors.csv')
            boundary['Tm_prior_applied']=False
            boundary['slope_prior_applied']=False
            boundary['pure_endpoint_training_used']=[
                bool(properties[ctx['metadata'][(r.system,int(r.component_index))]['primary_key']]['endpoint_training_eligible'] and r.system!=HOLDOUT)
                for r in boundary.itertuples(index=False)]
            boundary['soft_monotonicity_used']=[r.system!=HOLDOUT for r in boundary.itertuples(index=False)]
            boundary.to_csv(case/'pure_boundary_posteriors.csv',index=False)
            page=case/'index.html';text=page.read_text()
            extra='<p>Mean: '+kind+'. Same soft monotonicity and phase factors across comparisons. See <a href="monotonicity_diagnostics.csv">slope diagnostics</a> and <a href="fit_summary.csv">optimizer status</a>.</p>'
            if kind=='van_laar':
                extra+='<p>Unseen binary pair: ideal fallback; van Laar coefficient uncertainty is not included. <a href="van_laar_training_pair_parameters.csv">Training pair coefficients and guards</a>.</p>'
            text=text.replace('</body>',extra+'</body>');page.write_text(text)
            print('REFRESHED CAPTIONS',name,mode,flush=True)
    for relative in FILES:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    pd.DataFrame([dict(file=f,sha256=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()) for f in FILES]).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    dump(root/'caption_refresh.json',dict(numerical_models_unchanged=True,
        changes='Explicit mean/monotonicity captions and pure-endpoint versus old functional-prior flags; numerical predictions unchanged'))

def publish_notes(root):
    """Publish convergence caveats and exact output inventory."""
    torch.set_num_threads(1);ctx=context(2)
    numerical=pd.read_csv(root/'constraint_numerics.csv')
    failed=numerical[~numerical.ep_converged]
    note='<p><strong>Convergence:</strong> '+str(len(numerical)-len(failed))+' of '+str(len(numerical))+' joint fits converged.'
    if len(failed):
        note+=' Flagged: '+', '.join(r.comparison+' / '+r.partner_mode for r in failed.itertuples(index=False))+'. See the convergence table and factor diagnostics.'
    note+=' Soft monotonicity allows reversals between constraint sites. Held-out van Laar pair uses an ideal fallback; coefficient uncertainty is not included.</p>'
    page=root/'index.html';page.write_text(page.read_text().replace('</body>',note+'</body>'))
    for name,kind in CASES:
        for mode in ('identity','descriptor'):
            case=root/name/mode;page=case/'index.html'
            text='<p><a href="monotonicity_diagnostics.csv">Own-fraction slope diagnostics</a> | <a href="fit_summary.csv">GP optimizer status</a>'
            if kind=='van_laar':
                text+=' | <a href="van_laar_training_pair_parameters.csv">Shared van Laar pairs and domain guards</a>'
            row=numerical[numerical.comparison.eq(name)&numerical.partner_mode.eq(mode)].iloc[0]
            text+='</p><p>Joint moment approximation converged: '+str(bool(row.ep_converged))+'.</p>'
            page.write_text(page.read_text().replace('</body>',text+'</body>'))
    original=pd.read_csv(ctx['source']/'liquidus_branch_assignments.csv')
    original.to_csv(root/'inputs/source_branch_assignments_all_legacy_systems.csv',index=False)
    excluded=original[~original.mixture.isin({s for s,c in ctx['metadata']})].copy()
    excluded['exclusion_reason']='Outside unchanged 31-system two-branch benchmark'
    excluded.to_csv(root/'inputs/unmodeled_legacy_rows.csv',index=False)
    manifest=json.loads((root/'run_manifest.json').read_text())
    manifest['source_branch_assignments']=str((ctx['source']/'liquidus_branch_assignments.csv').relative_to(ROOT))
    dump(root/'run_manifest.json',manifest)
    inventory=dict(comparisons=3,partner_modes=2,mixtures_per_case=31,
        phase_plots=len(list(root.glob('0*/*/plots/*_phase_comparison.png'))),
        temperature_gap_maps=len(list(root.glob('0*/*/plots/*_temperature_gap_contours.png'))),
        expert_plots=len(list(root.glob('0*/*/plots/expert_*.png'))),
        overlay_plots=len(list((root/'three_way_phase_comparisons').glob('*.png'))),
        converged_joint_fits=len(numerical)-len(failed),nonconverged_joint_fits=len(failed))
    dump(root/'report_inventory.json',inventory)
    for relative in FILES:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    pd.DataFrame([dict(file=f,sha256=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()) for f in FILES]).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    print(json.dumps(inventory),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);parser.add_argument('--workers',type=int,default=2);parser.add_argument('--reports-only',action='store_true')
    args=parser.parse_args()
    root=args.output or ROOT/'data/output/20261201'/('monotonic_mean_study_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=True);print('OUTPUT',root,flush=True)
    if args.reports_only:
        refresh_captions(root);finish(root);publish_notes(root);return
    torch.set_num_threads(1);ctx=context(2);assignments,assigned,properties=prepare(ctx)
    properties=endpoint_policy(ctx,assigned,properties)
    inputs=root/'inputs';inputs.mkdir(exist_ok=True)
    assigned.to_csv(inputs/'all_assigned_component_observations.csv',index=False)
    assignments.to_csv(inputs/'unchanged_branch_assignments.csv',index=False)
    pd.DataFrame(properties.values()).to_csv(inputs/'pure_property_policy.csv',index=False)
    for points in (1,2):
        snapshot(context(points),inputs/('sparse_benchmarks_points_'+str(points)))
    hashes=source_hashes()
    if (root/'run_manifest.json').exists():
        prior=json.loads((root/'run_manifest.json').read_text())
        if prior['source_hashes_before']!=hashes:
            raise ValueError('Pure-property workbook hashes changed; start a new study directory')
    manifest=dict(date='2026-12-01',cases=CASES,heldout_system=HOLDOUT,
        mean_comparison='Constant versus ideal versus van Laar; all retain soft monotonicity and phase coordination',
        training='253 assigned branch SLE temperatures plus eligible own pure endpoints; 30 minima in max-of-two phase likelihood; original labels unchanged',
        shape='Positive own-fraction derivative at .05,.25,.5,.75,1 for training partners only; probit softness 10 K per mole fraction; prior, not hard constraint',
        endpoint_policy='Same as latest explicit pure-Tm repeat; no SLE-extrapolated Tm endpoint used as measured data; unsupported source SD remains unassigned',
        thermodynamics='Constant-Hfus, no heat-capacity correction, equilibrium pure-solid branch assumption',
        uncertainty='First-order shared Tm/Hfus source spread with mean/residual-target cross-covariance; Tm/Hfus assumed independent without source covariance; kernel and van Laar coefficients conditional point estimates',
        van_laar='One canonical ordered pair per training mixture, A12=a exp(b), A21=a exp(-b), a in [-8,8], b in [-2,2], ridge a/5,b/1; same-sign restriction prevents composition poles. Unseen pair uses ideal mean.',
        noise='0.1 K statistical nugget, 1 K phase-factor model tolerance; no mixture SLE-T uncertainty assigned',
        evaluation='Holdout excluded from mean fitting, GP fitting, constraint grid and phase coordination. Code 11 sparse 1/2-point references retained; unequal budgets.',
        tests='No tests added or run. Requested scientific fitting and reporting only.',source_hashes_before=hashes)
    dump(root/'run_manifest.json',manifest)
    for name,kind in CASES:
        folder=root/name;folder.mkdir(exist_ok=True)
        dump(folder/'stage_config.json',dict(comparison=name,mean_kind=kind,**manifest))
    for relative in FILES:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    pd.DataFrame([dict(file=f,sha256=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()) for f in FILES]).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(fit_mode,(root,mode)) for mode in ('identity','descriptor')]):
            print('MODE COMPLETED',future.result(),flush=True)
    finish(root)
    publish_notes(root)
    after=source_hashes();dump(root/'source_preservation.json',dict(before=hashes,after=after,workbooks_unchanged=after==hashes))
    print('COMPLETED',root,flush=True)

if __name__=='__main__':
    main()
