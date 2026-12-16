"""Validation-only descriptor controls for JCIM development; no outer-test scoring."""
import argparse,copy,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from models.mixture_transfer_assessment import TransferExpert,TransferCollection
from models.descriptor_control_expert import DescriptorControlExpert
from data_processing.run_mixture_generalization_assessment import get_properties,direct_frame,evaluate_stage,scores,md_table
from data_processing.run_component_expert_study import coordinate
from data_processing.run_mixture_temperature_noise import inputs,soften_factors
from data_processing.run_partner_sharing_study import dump,slug,write_index

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    prior=ROOT/'data/output/20261201/mixture_generalization_191815'
    protocol=json.loads((prior/'protocol.json').read_text())
    frozen=[prior/'protocol.json',prior/'selection_lock.json',prior/'final/macro_scores.csv']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in frozen}
    ctx,assignments,assigned,props=get_properties();noise=inputs(ctx)
    systems=set(protocol['train']);validation=protocol['validation']
    frame=direct_frame(assigned[assigned.system.isin(systems)].copy(),noise).reset_index(drop=True)
    aa=assignments[assignments.mixture.isin(systems)].copy()
    inp=out/'inputs';inp.mkdir(exist_ok=True)
    shutil.copy2(prior/'inputs/mixture_quality_and_split.csv',inp/'mixture_quality_and_split.csv')
    frame.to_csv(inp/'training_assigned_observations.csv',index=False)
    aa.to_csv(inp/'training_branch_assignments.csv',index=False)
    pd.DataFrame(props.values()).to_csv(inp/'given_pure_properties.csv',index=False)
    mapping=frame[['partner_key','partner_name','partner_descriptor']].drop_duplicates('partner_key').sort_values('partner_key')
    known=set(mapping.partner_key)
    if not set(assigned[assigned.system.isin(validation)].partner_key)<=known:raise ValueError('Permutation control requires validation partners seen globally in training')
    collisions=mapping[mapping.partner_descriptor.duplicated(keep=False)].copy()
    collisions.to_csv(inp/'descriptor_collisions.csv',index=False)
    mapping.to_csv(inp/'training_partner_descriptors.csv',index=False)
    coverage=frame.groupby('solid_name').agg(training_partners=('partner_key','nunique'),assigned_points=('source_row','size')).reset_index()
    coverage.to_csv(inp/'expert_training_coverage.csv',index=False)
    configs=[dict(id='T_constant_ID',kind='temperature_constant',transform='log',descriptor=False),
        dict(id='T_ideal_ID',kind='temperature_ideal',transform='log',descriptor=False),
        dict(id='T_ideal_MR_log',kind='temperature_ideal',transform='log',descriptor=True),
        dict(id='T_ideal_MR_asinh',kind='temperature_ideal',transform='asinh',descriptor=True),
        dict(id='T_ideal_MR_linear',kind='temperature_ideal',transform='linear',descriptor=True)]
    configs += [dict(id='T_ideal_MR_asinh_shuffled_'+str(seed),kind='temperature_ideal',transform='asinh',descriptor=True,shuffle_seed=seed) for seed in [101,202,303]]
    dump(out/'development_protocol.json',dict(training=sorted(systems),validation=validation,
        prior_protocol_sha256=digest(prior/'protocol.json'),candidates=configs,
        property_draws=64,GP_paths_per_draw=2,extra_mixture_SD_K=2,
        scope='Development only on existing validation systems. Historically exposed data. No new blind test claim.',
        permutation='Global training-partner mapping permuted consistently for train and query. Three fixed seeds; descriptive negative controls, not a significance test.',
        selection='No final model selection and no outer-test scoring. Current production models and former selection lock unchanged.',
        descriptor='Existing RDKit molar refractivity unchanged; log(max(MR,1e-8)), asinh(MR), or linear MR, standardized on training rows only. No new descriptors.',
        uncertainty='Same shared source draws and conditional Gaussian propagation as original assessment; fixed fitted hyperparameters and phase sites. Not full Bayesian calibration.'))
    directory=out/'validation';directory.mkdir(exist_ok=True)
    models={};records=[];maps=[]
    for config in configs:
        name=config['id'];folder=directory/'models'/name;folder.mkdir(parents=True,exist_ok=True)
        local=frame.copy();localctx=dict(ctx);localctx['metadata']=copy.deepcopy(ctx['metadata'])
        if 'shuffle_seed' in config:
            perm=np.random.default_rng(config['shuffle_seed']).permutation(mapping.partner_descriptor.to_numpy())
            mapvalues=dict(zip(mapping.partner_key,perm))
            local['partner_descriptor']=local.partner_key.map(mapvalues)
            for key,meta in localctx['metadata'].items():
                if meta['partner_key'] in mapvalues:meta['partner_descriptor']=float(mapvalues[meta['partner_key']])
            maps.extend(dict(model=name,partner_key=k,permuted_descriptor=float(v)) for k,v in mapvalues.items())
        values=local.partner_descriptor.to_numpy()
        z=np.log(np.maximum(values,1e-8)) if config['transform']=='log' else np.arcsinh(values) if config['transform']=='asinh' else values
        scaling=(float(z.mean()),max(float(z.std()),.1));experts={}
        for key,g in local.groupby('primary_key',sort=True):
            cls=TransferExpert if config['transform']=='log' else DescriptorControlExpert
            options={} if cls is TransferExpert else dict(descriptor_transform=config['transform'])
            expert=cls(g,props[key],config['kind'],config['descriptor'],False,scaling,.25,**options)
            cache=folder/(slug(expert.name)+'.json')
            if cache.exists():
                saved=json.loads(cache.read_text());expert.theta=np.asarray(saved['parameters']);expert.fit_record=saved['fit']
            else:
                expert.fit();dump(cache,dict(compound=expert.name,parameters=expert.theta.tolist(),fit=expert.fit_record,config=config,descriptor_scaling=scaling,training_systems=sorted(g.system.unique())))
            experts[key]=expert
            records.append(dict(model=name,compound=expert.name,training_partners=g.partner_key.nunique(),
                descriptor_scaling_mean=scaling[0],descriptor_scaling_SD=scaling[1],
                variance=float(np.exp(expert.theta[0])),composition_length=float(np.exp(expert.theta[1])),
                descriptor_length=float(np.exp(expert.theta[2])),sharing_fraction=float(expert.theta[3])))
        base=TransferCollection(experts,props,config['kind'])
        coordinated=coordinate(localctx,base,aa,local,folder,monotonicity=False,factor_transform=lambda f:soften_factors(f,noise,2.))
        coordinated.central_white_mean=coordinated.white_mean.copy()
        # Query descriptors must use exactly the same permutation as fitting, including source propagation.
        if 'shuffle_seed' in config:
            coordinated.original_predict=coordinated.predict
            permutation=dict(mapvalues)
            def predict(requests,full_cov=True,budget=False,obj=coordinated,pm=permutation):
                updated=[dict(q,partner_descriptor=pm.get(q['partner_key'],q['partner_descriptor'])) for q in requests]
                return obj.original_predict(updated,full_cov,budget)
            coordinated.predict=predict
        models[name]=dict(object=coordinated,config=config,family='temperature')
        print('FITTED',name,flush=True)
    pd.DataFrame(records).to_csv(directory/'kernel_parameters.csv',index=False)
    pd.DataFrame(maps).to_csv(inp/'descriptor_permutations.csv',index=False)
    point,curves=evaluate_stage(out,'validation',validation,sorted(systems),models,frame,{},ctx,assigned,props)
    per,macro=scores(point,curves);per.to_csv(directory/'per_mixture_scores.csv',index=False);macro.to_csv(directory/'macro_scores.csv',index=False)
    # Paired central-output reproducibility check is a descriptive comparison, not a test suite.
    old=pd.read_csv(prior/'validation/point_predictions.csv')
    comparison=[]
    for name,oldname in [('T_constant_ID','T_constant_ID'),('T_ideal_ID','T_ideal_ID'),('T_ideal_MR_log','T_ideal_MR')]:
        a=point[point.model.eq(name)].merge(old[old.model.eq(oldname)],on=['system','source_row'],suffixes=('_new','_old'))
        comparison.append(dict(model=name,maximum_central_mean_difference_K=float((a.central_property_prediction_K_new-a.central_property_prediction_K_old).abs().max())))
    pd.DataFrame(comparison).to_csv(directory/'legacy_central_prediction_comparison.csv',index=False)
    text='# JCIM development: does the partner descriptor carry useful information?\n\n'
    text+='This is a development experiment on the existing three validation mixtures, fitted only to the original 14 training mixtures. Previous outer-test results are preserved and are not evaluated here. Every fitting-mixture SLE row is retained, including latent-solid minimum points. These historical splits are not new independent validation.\n\n'
    text+='## Structural limitations identified before fitting\n\n'
    text+='The existing single MR descriptor has exact chloride/bromide collisions for several tetraalkylammonium salts. A deterministic descriptor-only shared kernel cannot distinguish these partners; the private identity term distinguishes observed tasks but cannot recover missing counterion information for a new partner. Two inorganic salts have MR=0. The legacy logarithm floors both at 1e-8, introducing a large numerical gap that affects global standardization. This is a representation limitation, not an error in measured observations or proof that MR is chemically invalid.\n\n'
    text+=md_table(collisions[['partner_name','partner_descriptor']])+'\n\n'
    text+='Many compound experts have one training partner. Their between-partner sharing is not independently identified by that expert, and the rho prior influences transfer. In the identity kernel, a completely unseen partner has the same shared covariance with all training partners for a given compound. It is a useful sharing baseline, but is not chemistry-resolved prediction.\n\n'+md_table(coverage)+'\n\n'
    text+='## Same-split validation results\n\n'
    text+=md_table(macro[['model','information','macro_RMSE_K','coverage_95','mean_interval_width_K','mean_rebound_K','invalid_draw_fraction']])+'\n\n'
    text+='Primary metrics retain supplied pure-property spread through the same 64 shared draws and 128 conditional GP paths. Hyperparameters are fit separately for each candidate and held fixed during propagation. Reported mixture scales, extra 2 K SD, and .1 K nugget remain unchanged. Missing pure SD is not invented. Prediction envelopes remain approximate modular uncertainty. Different method IDs receive different random paths, so tiny score differences should not be interpreted as established improvements; central-property comparisons are also exported.\n\n'
    text+='The three fixed shuffled-MR mappings are negative controls, consistently applied in training and queries. They are descriptive checks on whether chemical assignment matters, not an exhaustive permutation test or evidence of novelty. No candidate is promoted to a final model using this small validation panel.\n\n'
    text+='## JCIM development priorities\n\n1. Demonstrate chemical-information value beyond component identity and generic partner sharing.\n2. Diagnose counterion aliasing before adding a large descriptor set; preserve the existing MR reference.\n3. Compare the current flexible branch kernels against the earlier shape-constrained representation without conflating shape and chemical-feature changes.\n4. Retain NRTL and Code 11 with explicit information budgets; Code 11 remains a local sparse reference.\n5. Establish a separately agreed evaluation protocol for broader chemical-system holdouts. New splits require review and cannot be called blind merely because old data are reshuffled.\n6. Assemble a focused reproducible release and perform a targeted prior-art review before claiming methodological novelty.\n\n'
    text+='No shape repair is implemented in this experiment: full-domain extrapolation limitations of the original kernels remain. Descriptor preprocessing alone is not expected to fix branch shape. These candidates remain component-specific, with own composition and partner information as inputs; temperature is not an input.\n\n'
    text+='[Validation scores](validation/macro_scores.csv) · [Point predictions](validation/point_predictions.csv) · [Kernel parameters](validation/kernel_parameters.csv) · [Development protocol](development_protocol.json)\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    if any(digest(ROOT/path)!=value for path,value in hashes.items()):raise ValueError('Frozen prior assessment changed')
    dump(out/'preserved_prior_hashes.json',hashes)
    for relative in ['models/descriptor_control_expert.py','data_processing/run_jcim_descriptor_controls.py']:
        dest=out/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,dest)
    dump(out/'COMPLETED.json',dict(validation_systems=validation,outer_tests_evaluated=False,previous_assessment_unchanged=True))
    print(macro[['model','macro_RMSE_K','coverage_95','mean_interval_width_K']].to_string(index=False),flush=True)
    print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
