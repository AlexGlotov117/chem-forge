"""Four-stage dense, symmetric component-expert liquidus study."""
import argparse
import hashlib
import json
import multiprocessing
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from models.component_liquidus_experts import ComponentExpert,ExpertCollection,CoordinatedExperts,R_GAS
from data_processing.run_partner_sharing_study import context,slug,dump,write_index,HOLDOUT,snapshot
from data_processing.melting_point_std_inputs import source_hashes

BASELINE=ROOT/'data/output/20261201/pure_property_std_092646_565305'
STAGES=['01_dense_component_branches','02_melting_point_priors','03_weak_fusion_slope_priors','04_coordinated_branches']
FILES=['models/component_liquidus_experts.py','data_processing/run_component_expert_study.py',
    'data_processing/report_component_experts.py','models/COMPONENT_EXPERT_STUDY.md',
    'data_processing/run_partner_sharing_study.py','data_processing/melting_point_std_inputs.py']


def request(ctx,system,component,x):
    meta=ctx['metadata'][(system,component)]
    return dict(primary_key=meta['primary_key'],partner_key=meta['partner_key'],
        partner_descriptor=float(meta['partner_descriptor']),x_i=float(x))


def prepare(ctx):
    assignments=pd.read_csv(ctx['source']/'liquidus_branch_assignments.csv')
    systems={s for s,c in ctx['metadata']}
    assignments=assignments[assignments.mixture.isin(systems)].copy()
    rows=[]
    for _,row in assignments[assignments.branch_component_index.notna()].iterrows():
        c=int(row.branch_component_index);meta=ctx['metadata'][(row.mixture,c)]
        rows.append(dict(system=row.mixture,source_row=int(row['Source Row']),component_index=c,
            x1=float(row.x1),x_i=float(row.x1 if c==0 else 1-row.x1),T_K=float(row.T_K),
            solid_name=meta['solid_name'],partner_name=meta['partner_name'],
            primary_key=meta['primary_key'],partner_key=meta['partner_key'],
            partner_descriptor=float(meta['partner_descriptor']),branch_status=row.branch_status,
            assignment_provenance='Existing branch assignment, unchanged; based on side of observed interior minimum',
            heldout_system=row.mixture==HOLDOUT))
    assigned=pd.DataFrame(rows)
    properties=pd.read_csv(BASELINE/'selected_properties_with_pure_property_SD.csv')
    records=[]
    for primary,group in assigned.groupby('primary_key'):
        first=group.iloc[0];selected=properties[(properties.system==first.system)&(properties.component_index==first.component_index)].iloc[0]
        all_props=[properties[(properties.system==row.system)&(properties.component_index==row.component_index)].iloc[0]
            for row in group[['system','component_index']].drop_duplicates().itertuples(index=False)]
        consistent_tm=all(np.isclose(p.Tm_K,selected.Tm_K,atol=1e-6,rtol=0) for p in all_props)
        tm_eligible=bool(selected.Tm_std_applied and selected.Tm_source_type=='literature' and consistent_tm)
        h_eligible=bool(selected.Hfus_std_applied and selected.Hfus_source_type=='literature')
        citation=str(selected.Hfus_literature_source)
        estimated=bool(re.search(r'estimated from SLE|fusion-property estimate|quadratic',citation,re.I))
        consistent_h=all(np.isclose(p.Hfus_J_per_mol,selected.Hfus_J_per_mol,atol=1e-6,rtol=0) for p in all_props)
        slope_eligible=bool(tm_eligible and h_eligible and consistent_h and not estimated)
        tm=float(selected.Tm_K);h=float(selected.Hfus_J_per_mol)
        records.append(dict(primary_key=primary,component_name=first.solid_name,Tm_K=tm,Hfus_J_per_mol=h,
            Tm_source_type=str(selected.Tm_source_type),Hfus_source_type=str(selected.Hfus_source_type),
            Tm_std_K=float(selected.Tm_std_K) if selected.Tm_std_applied else None,
            Hfus_std_J_per_mol=float(selected.Hfus_std_J_per_mol) if selected.Hfus_std_applied else None,
            Tm_prior_eligible=tm_eligible,slope_prior_eligible=slope_eligible,
            Tm_prior_reason='supported_multi_source_spread' if tm_eligible else 'no_supported_literature_SD_or_inconsistent_selected_mean',
            slope_prior_reason='supported_properties_no_explicit_SLE_estimate' if slope_eligible else
                'requires_supported_Tm_and_Hfus_spreads_consistent_means_and_no_explicit_SLE_derived_fusion_estimate',
            Hfus_contains_explicit_SLE_estimate=estimated,Tm_citations=str(selected.Tm_literature_source),
            Hfus_citations=citation,slope_K=R_GAS*tm**2/h if slope_eligible else None,
            slope_dTm=2*R_GAS*tm/h if slope_eligible else None,
            slope_dHfus=-R_GAS*tm**2/h**2 if slope_eligible else None))
    return assignments,assigned,{r['primary_key']:r for r in records}


def coordinate(ctx,base,assignments,assigned,destination,monotonicity=False,factor_transform=None):
    candidates=[];index={};factors=[];brackets=[]
    def add(r):
        key=(r['primary_key'],r['partner_key'],round(r['x_i'],14),r.get('op',0))
        if key not in index:
            index[key]=len(candidates);candidates.append(r)
        return index[key]
    training=assigned[~assigned.heldout_system]
    # Intersection locations use training compositions and stage-3 predictions only.
    for system,group in training.groupby('system'):
        left=group[group.component_index==1];right=group[group.component_index==0]
        if left.empty or right.empty:
            brackets.append(dict(system=system,status='no_two_assigned_branches'));continue
        lo=float(left.x1.max());hi=float(right.x1.min())
        if lo>=hi:
            brackets.append(dict(system=system,status='overlapping_branch_assignment_ranges',lower_x1=lo,upper_x1=hi));continue
        grid=np.linspace(lo,hi,81)
        req=[request(ctx,system,c,x if c==0 else 1-x) for c in (0,1) for x in grid]
        mean,_,_=base.predict(req,full_cov=False)
        difference=mean[:len(grid)]-mean[len(grid):]
        crossings=np.where(difference[:-1]*difference[1:]<=0)[0]
        roots=[]
        for k in crossings:
            denominator=difference[k+1]-difference[k]
            roots.append(float(grid[k] if denominator==0 else grid[k]-difference[k]*(grid[k+1]-grid[k])/denominator))
        xe=roots[len(roots)//2] if roots else float(grid[np.argmin(np.abs(difference))])
        a=add(request(ctx,system,0,xe));b=add(request(ctx,system,1,1-xe))
        factors.append(dict(kind='intersection',indices=[a,b],system=system,x1=xe,softness_K=1.,
            origin='Physical two-solid intersection inside training branch-assignment bracket; no held-out data'))
        brackets.append(dict(system=system,status='predicted_crossing' if roots else 'closest_predicted_branches',
            lower_x1=lo,upper_x1=hi,selected_x1=xe,n_predicted_crossings=len(roots)))
    # Other solid must not overtop the observed stable branch.
    for row in training.sort_values(['system','source_row']).itertuples(index=False):
        other=1-row.component_index;xi=row.x1 if other==0 else 1-row.x1
        if xi<=0:
            continue
        i=add(request(ctx,row.system,other,xi))
        factors.append(dict(kind='upper_bound',indices=[i],system=row.system,source_row=int(row.source_row),
            upper_K=float(row.T_K),softness_K=1.,origin='Other-branch stability inequality from a branch-assigned training observation'))
    # Unassigned minimum points enter a max-of-two likelihood, retaining unknown phase identity.
    unknown=assignments[assignments.branch_component_index.isna()&assignments.mixture.ne(HOLDOUT)]
    for _,row in unknown.sort_values(['mixture','Source Row']).iterrows():
        a=add(request(ctx,row.mixture,0,row.x1));b=add(request(ctx,row.mixture,1,1-row.x1))
        factors.append(dict(kind='unassigned_liquidus',indices=[a,b],system=row.mixture,
            source_row=int(row['Source Row']),observed_K=float(row.T_K),original_branch_status=row.branch_status,
            origin='Observed stable liquidus with latent solid identity; source label remains unassigned'))
    if monotonicity:
        for (system,c),meta in sorted(ctx['metadata'].items()):
            if system==HOLDOUT:
                continue
            for x in (.05,.25,.5,.75,1.):
                r=request(ctx,system,c,x);r['op']=1
                i=add(r)
                factors.append(dict(kind='lower_bound',indices=[i],system=system,
                    lower_K=0.,softness_K=10.,x_i=x,
                    origin='Soft positive own-fraction derivative prior; 10 K per mole fraction model tolerance, not measurement SD'))
    destination.mkdir(exist_ok=True)
    pd.DataFrame(brackets).to_csv(destination/'intersection_brackets.csv',index=False)
    if factor_transform is not None:
        factors=factor_transform(factors)
    coordinated=CoordinatedExperts(base,candidates,factors)
    coordinated.save(destination)
    return coordinated


def run_mode(payload):
    root,mode=payload;torch.set_num_threads(1)
    ctx=context(2);assignments,assigned,properties=prepare(ctx)
    training=assigned[~assigned.heldout_system].copy()
    collections=[];previous={}
    for stage in (1,2,3):
        directory=root/STAGES[stage-1]/mode;directory.mkdir(parents=True,exist_ok=True)
        models_dir=directory/'models';models_dir.mkdir(exist_ok=True)
        training.to_csv(directory/'assigned_training_observations.csv',index=False)
        experts={};fits=[]
        for key,group in training.groupby('primary_key'):
            expert=ComponentExpert(group,properties[key],stage,mode=='descriptor')
            modelpath=models_dir/slug(expert.name)
            if modelpath.with_suffix('.pt').exists() and modelpath.with_suffix('.json').exists():
                checkpoint=torch.load(modelpath.with_suffix('.pt'),map_location='cpu',weights_only=True)
                if not torch.equal(checkpoint['train_x'],expert.x) or not torch.equal(checkpoint['train_y'],expert.ty):
                    raise ValueError('Expert checkpoint inputs differ: '+expert.name)
                expert.set_vector(checkpoint['parameter_vector'].numpy())
                expert.fit_record=json.loads(modelpath.with_suffix('.json').read_text())['fit']
                for p in expert.kernel.parameters():
                    p.requires_grad_(False)
                print('REUSED EXPERT',stage,mode,expert.name,flush=True)
            else:
                print('FIT EXPERT',stage,mode,expert.name,len(group),flush=True)
                expert.fit(previous[key].vector() if key in previous else None)
            expert.save(modelpath)
            experts[key]=expert;fits.append(dict(compound=expert.name,n_branch_observations=len(group),
                n_training_partners=len(expert.tasks),**expert.fit_record))
            pd.DataFrame(expert.observation_rows).to_csv(modelpath.with_suffix('.observations.csv'),index=False)
        pd.DataFrame(fits).to_csv(directory/'fit_summary.csv',index=False)
        collections.append(ExpertCollection(experts));previous=experts
        dump(directory/'MODELS_COMPLETED.json',dict(stage=stage,mode=mode,experts=len(experts),training_branch_rows=len(training)))
    fourth=root/STAGES[3]/mode;fourth.mkdir(parents=True,exist_ok=True)
    print('COORDINATE',mode,flush=True)
    training.to_csv(fourth/'assigned_training_observations.csv',index=False)
    dump(fourth/'base_model_reference.json',dict(base_stage=str((root/STAGES[2]/mode/'models').relative_to(root)),
        hyperparameters='Frozen from step 3; stage 4 updates joint function moments only'))
    final=coordinate(ctx,collections[-1],assignments,assigned,fourth)
    collections.append(final)
    # Hold-out evaluation occurs only after all four model configurations are fitted.
    from data_processing.report_component_experts import report_stage
    for stage,collection in enumerate(collections,1):
        directory=root/STAGES[stage-1]/mode
        report_stage(root,directory,ctx,collection,assignments,assigned,properties,stage,mode)
        print('STAGE COMPLETED',stage,mode,flush=True)
    return mode


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=args.output or ROOT/'data/output/20261201'/('component_expert_study_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=args.resume);print('OUTPUT',root,flush=True)
    torch.set_num_threads(1);ctx=context(2)
    assignments,assigned,properties=prepare(ctx)
    before=source_hashes()
    manifest=dict(date='2026-12-01',stages=STAGES,source_hashes_before=before,heldout_system=HOLDOUT,
        source_branch_assignments=str((ctx['source']/'liquidus_branch_assignments.csv').relative_to(ROOT)),
        data='All existing branch-assigned temperatures in training mixtures; existing minimum_unassigned rows remain unassigned. No gamma labels.',
        symmetry='One expert per canonical solid compound; input is its own mole fraction and other-compound identity/descriptor, regardless of stored component ordering.',
        stages_description=['Dense direct-temperature branch experts with shared/private partner curvature; no pure-property conditioning',
            'Correlated pure-Tm functional priors only for supported multi-source SDs and matching literature means',
            'Weak derivative priors from supported Tm/Hfus spreads; explicit SLE-derived enthalpy estimates excluded',
            'Soft phase-intersection and stability factors, plus max-of-two likelihood for unassigned minima, using training mixtures only'],
        prior_assumptions='Gaussian moment approximation to property-source spread; first-order covariance of pure slope includes common Tm and Hfus inputs. Slope softness is a separate 50% model prior, not an invented source SD.',
        noise='0.1 K statistical/numerical nugget; no assigned mixture SLE-T measurement uncertainty. Phase inequality and intersection softness 1 K are model-prior tolerances.',
        coordination='Damped expectation propagation, up to 80 sweeps with damping 0.35. Each old site is removed before revisiting its single likelihood contribution. Exact moments of censored Gaussian and max-of-two factors; latent phase probabilities remain reviewable model outputs.',
        uncertainty='Latent-function posterior includes supported property priors. Stages 1-3 expose process/regularization/Tm/Hfus/weak-slope budgets. Stage-4 budget fields are explicitly pre-coordination; final joint covariance is reported separately.',
        validation='Training-branch fits and previously unassigned minima are in-sample diagnostics (minima join likelihood in step 4). Only the designated held-out system is independent system-level evaluation. No held-out data used for priors, hyperparameters, brackets or constraints.',
        comparisons='Code 11 and previous activity GPs retain sparse 1/2-point budgets. New experts use full training branches; comparisons are labeled as unequal training-data budgets.',
        warnings='Code 11 optimizer/covariance warnings stratify reference comparisons; no experimental mixture is excluded for a reference optimizer warning.',
        tests='No test suite added or run; requested scientific fitting and reporting executed.')
    if args.resume and (root/'run_manifest.json').exists():
        prior=json.loads((root/'run_manifest.json').read_text())
        if prior['source_hashes_before']!=before:
            raise ValueError('Source workbook hashes changed; use a new study folder')
    dump(root/'run_manifest.json',manifest)
    inputs=root/'inputs';inputs.mkdir(exist_ok=True)
    original_assignments=pd.read_csv(ctx['source']/'liquidus_branch_assignments.csv')
    excluded=original_assignments[~original_assignments.mixture.isin(assignments.mixture.unique())].copy()
    excluded['exclusion_reason']='Outside existing 31-system two-branch benchmark; original single-branch/boundary-minimum assignments retained'
    excluded.to_csv(inputs/'unmodeled_legacy_source_rows.csv',index=False)
    for filename in ('selected_properties_with_pure_property_SD.csv','melting_point_SD_eligibility.csv','fusion_enthalpy_SD_eligibility.csv'):
        shutil.copy2(BASELINE/filename,inputs/filename)
    assignments.to_csv(inputs/'unchanged_branch_assignments.csv',index=False)
    assigned.to_csv(inputs/'all_assigned_component_observations.csv',index=False)
    pd.DataFrame(properties.values()).to_csv(inputs/'pure_property_prior_eligibility.csv',index=False)
    for points in (1,2):
        snapshot(context(points),inputs/('sparse_benchmarks_points_'+str(points)))
    for stage,name in enumerate(STAGES,1):
        folder=root/name;folder.mkdir(exist_ok=True)
        dump(folder/'stage_config.json',dict(stage=stage,name=name,description=manifest['stages_description'][stage-1],
            heldout_system=HOLDOUT,temperature_units='K',composition='Expert-own mole fraction x_i'))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(run_mode,(root,mode)) for mode in ('identity','descriptor')]):
            print('MODE COMPLETED',future.result(),flush=True)
    from data_processing.report_component_experts import finish_study
    finish_study(root,manifest)
    after=source_hashes();dump(root/'source_preservation.json',dict(before=before,after=after,workbooks_unchanged=before==after))
    hashes=[]
    for relative in FILES:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target);hashes.append(dict(file=relative,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    pd.DataFrame(hashes).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    dump(root/'COMPLETED.json',dict(stages=4,partner_modes=2,mixtures=31,workbooks_unchanged=before==after))
    print('COMPLETED',root,flush=True)


if __name__=='__main__':
    main()
