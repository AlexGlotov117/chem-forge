"""Validation-only descriptor GP--NRTL prototype on frozen chemical-system roles.

Fits all 119 retained observations of 14 training mixtures. Three validation
mixtures are predicted without fitting any of their SLE temperatures. The four
primary outer mixtures are never evaluated by this runner.
"""
import argparse,hashlib,json,multiprocessing,pickle,shutil,subprocess,sys,time,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from models.hybrid_descriptor_nrtl import GlobalHybridNRTL,METHODS
from models.hybrid_sle_prediction import solve_liquidus,thermodynamic_diagnostics
from data_processing.run_partner_sharing_study import slug
SOURCE=ROOT/'data/benchmarks/sle_v1'
DEFAULT=ROOT/'data/output/20261203/hybrid_gp_nrtl/02_composition_descriptor'


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)),encoding='utf-8')

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def quantile(values):
    a=np.where(np.isfinite(values),values,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);q=np.nanquantile(a,[.025,.5,.975],axis=0)
    fraction=np.isfinite(a).mean(axis=0);q=np.where(fraction[None,...]>=.9,q,np.nan)
    return q,fraction

def reference_properties(pure,n):
    rng=np.random.default_rng(20261204);result={}
    for key,p in sorted(pure.items()):
        result[key]={}
        for field,sdfield in [('Tm_K','Tm_std_K'),('Hfus_J_per_mol','Hfus_std_J_per_mol')]:
            mean=float(p[field]);sd=p.get(sdfield,np.nan)
            if sd is None or not np.isfinite(sd) or sd<=0:value=np.full(n,mean)
            else:
                scale=np.sqrt(np.log1p((float(sd)/mean)**2))
                value=np.exp(np.log(mean)-.5*scale*scale+scale*rng.normal(size=n))
            result[key][field]=value
    return result


def worker(payload):
    out,method,train,active,pure,pairs,n_draws,max_nfev=payload
    out=Path(out);folder=out/'models'/method;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETED.json').exists():return method
    train=pd.DataFrame(train);active=pd.DataFrame(active)
    cache=folder/'model.pkl'
    if cache.exists():
        with cache.open('rb') as stream:model=pickle.load(stream)
    else:
        model=GlobalHybridNRTL(train,pure,pairs,method=method,gp_sd=2000.,energy_sd=10000.,length_x=.3,length_K=100.,length_chem=1.,direct_gp_sd=1.,seed=20261203,phase_factor=True)
        print('FIT GLOBAL',method,len(train),'observations',flush=True)
        model.fit(max_nfev=max_nfev)
        with cache.open('wb') as stream:pickle.dump(model,stream)
    seed=20261203+int(hashlib.sha256(method.encode()).hexdigest()[:6],16)
    draws=model.sample(n=n_draws,seed=seed)
    np.savez_compressed(folder/'posterior.npz',map=model.map,covariance=model.covariance,data_jacobian=model.data_jacobian,draws=draws)
    refs=reference_properties(pure,n_draws)
    points=[];curves=[];gamma_rows=[];energy_rows=[];thermo=[];system_diagnostics=[];prediction_seconds=0.
    training_T=train.T_K.to_numpy();Tlevels=[float(training_T.min()),float(training_T.mean()),float(training_T.max())]
    for system,frame in active.groupby('system',sort=True):
        view=model.view(system);role=frame.role.iloc[0]
        xx=np.unique(np.r_[np.linspace(0,1,101),frame.x1.to_numpy()]);lookup=np.searchsorted(xx,frame.x1.to_numpy())
        started=time.perf_counter();result=solve_liquidus(view,xx,draws,training_T)
        elapsed=time.perf_counter()-started;prediction_seconds+=elapsed
        central=np.asarray(result['central_stable']);samples=np.asarray(result['sample_stable']);branches=np.asarray(result['sample_branch'])
        q,valid=quantile(samples)
        system_dir=folder/'mixtures'/slug(system);system_dir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(system_dir/'phase_draws.npz',x1=xx,central_branch=result['central_branch'],central_stable=central,sample_branch=branches,sample_stable=samples,central_root_count=result['central_root_count'],sample_root_count=result.get('sample_root_count'),sample_absent=result.get('sample_absent'))
        for i,x in enumerate(xx):
            curves.append(dict(system=system,model=method,role=role,x1=x,central_T_K=central[i],predicted_T_K=q[1,i],lower_95_K=q[0,i],upper_95_K=q[2,i],valid_fraction=valid[i]))
        system_diagnostics.append(dict(system=system,model=method,role=role,prediction_seconds=elapsed,
            root_failure_fraction=float((~np.isfinite(samples)).mean()),central_multiple_root_fraction=float((result['central_root_count']>1).any(axis=0).mean()),
            minimum_observation_valid_fraction=float(valid[lookup].min()),mean_observation_valid_fraction=float(valid[lookup].mean()),
            central_missing_observation_predictions=int((~np.isfinite(central[lookup])).sum())))
        rng=np.random.default_rng(seed+int(hashlib.sha256(system.encode()).hexdigest()[:6],16))
        component=frame.component_index.to_numpy(int);x1=frame.x1.to_numpy();own=frame.x_i.to_numpy();reference=np.empty((n_draws,len(frame)))
        # Predict activities at predicted unknown liquidus temperatures, not observed
        # validation T. Source-based direct SLE activities are references only.
        predT=samples[:,lookup];safeT=np.where(np.isfinite(predT),predT,Tlevels[1])
        gamma_predictions=view.predict(x1,safeT,draws=draws)
        central_gamma=view.predict(x1,np.where(np.isfinite(central[lookup]),central[lookup],Tlevels[1]),draws=model.map)['gamma']
        gdraw=np.take_along_axis(gamma_predictions['gamma'],component[None,:,None],axis=2)[...,0]
        gdraw=np.where(np.isfinite(predT)&(gdraw>0),gdraw,np.nan);gq,gvalid=quantile(gdraw)
        for i,row in enumerate(frame.itertuples(index=False)):
            k=lookup[i];latent=samples[:,k];physical=float(row.conditional_perturbation_sd_K)
            predictive=latent+rng.normal(0,physical,size=n_draws)
            good=np.isfinite(predictive);fraction=float(good.mean());eligible=fraction>=.9
            qs=np.nanquantile(predictive[good],[.025,.05,.25,.5,.75,.95,.975]) if eligible else np.full(7,np.nan)
            sigma=float(row.fitting_scale_with_numerical_tolerance_K)
            logp=logsumexp(-.5*((row.T_K-latent[good])/sigma)**2-np.log(sigma*np.sqrt(2*np.pi)))-np.log(good.sum()) if eligible else np.nan
            vv=predictive[good]
            crps=float(np.mean(abs(vv-row.T_K))-.5*np.mean(abs(vv[:,None]-vv[None,:]))) if eligible else np.nan
            error=q[1,k]-row.T_K
            points.append(dict(system=system,model=method,role=role,partition='all_training_rows' if role=='train' else 'zero_shot_validation',source_row=int(row.source_row),component_index=int(row.component_index),x1=row.x1,observed_T_K=row.T_K,predicted_T_K=q[1,k],central_T_K=central[k],latent_lower_95_K=q[0,k],latent_upper_95_K=q[2,k],predictive_lower_95_K=qs[0],predictive_upper_95_K=qs[6],covered_95=bool(qs[0]<=row.T_K<=qs[6]) if eligible else False,covered_90=bool(qs[1]<=row.T_K<=qs[5]) if eligible else False,covered_50=bool(qs[2]<=row.T_K<=qs[4]) if eligible else False,valid_fraction=fraction,negative_log_predictive_density=-logp,CRPS_K=crps,error_K=error,absolute_error_K=abs(error),physical_observation_SD_K=physical,numerical_tolerance_K=.1,heldout_T_used_as_prediction_input=False))
            refseed=20261205+int(hashlib.sha256((system+str(row.source_row)).encode()).hexdigest()[:6],16)
            rr=np.random.default_rng(refseed);tdraw=row.T_K+rr.normal(0,physical,size=n_draws);pr=refs[row.primary_key]
            with np.errstate(over='ignore',invalid='ignore'):
                ref=np.exp(-np.log(row.x_i)-pr['Hfus_J_per_mol']/8.31446261815324*(1/tdraw-1/pr['Tm_K']))
            rq,rf=quantile(np.where((ref>0)&np.isfinite(ref),ref,np.nan)[:,None])
            p=pure[row.primary_key];direct_central=float(np.exp(-np.log(row.x_i)-p['Hfus_J_per_mol']/8.31446261815324*(1/row.T_K-1/p['Tm_K'])))
            gamma_rows.append(dict(system=system,model=method,role=role,source_row=int(row.source_row),component_index=int(row.component_index),compound=row.solid_name,partner=row.partner_name,own_x=row.x_i,x1=row.x1,observed_T_K=row.T_K,prediction_T_K=q[1,k],gamma_central=central_gamma[i,int(row.component_index)] if np.isfinite(central[k]) else np.nan,gamma_median=gq[1,i],gamma_lower_95=gq[0,i],gamma_upper_95=gq[2,i],valid_fraction=gvalid[i],direct_source_gamma_central=direct_central,direct_source_gamma_median=rq[1,0],direct_source_gamma_lower_95=rq[0,0],direct_source_gamma_upper_95=rq[2,0],direct_source_valid_fraction=rf[0],predicted_gamma_temperature='Solved unknown model liquidus T, not held-out observed T',direct_gamma_temperature='Observed T used only for diagnostic reference after prediction'))
        for T in Tlevels:
            pred=view.predict(np.linspace(.01,.99,101),np.full(101,T),draws=draws)
            central_pred=view.predict(np.linspace(.01,.99,101),np.full(101,T),draws=model.map)
            e=np.asarray(pred['energies']);ce=np.asarray(central_pred['energies'])
            if np.isfinite(e).any():
                eq=[quantile(e[:,:,c])[0] for c in [0,1]]
                for i,x in enumerate(np.linspace(.01,.99,101)):
                    energy_rows.append(dict(system=system,model=method,role=role,x1=x,T_K=T,energy12_central_J_mol=ce[i,0],energy21_central_J_mol=ce[i,1],energy12_median_J_mol=eq[0][1,i],energy12_lower95_J_mol=eq[0][0,i],energy12_upper95_J_mol=eq[0][2,i],energy21_median_J_mol=eq[1][1,i],energy21_lower95_J_mol=eq[1][0,i],energy21_upper95_J_mol=eq[1][2,i]))
        thermo.extend(dict(system=system,model=method,role=role,**r) for r in thermodynamic_diagnostics(view,Tlevels))
        print('PREDICTED',method,system,role,'minimum valid',float(valid[lookup].min()),flush=True)
    model.record['prediction_seconds']=prediction_seconds;dump(folder/'fit_record.json',model.record)
    diag=dict(model=method,success=model.record['success'],fit_seconds=model.record['runtime_seconds'],prediction_seconds=prediction_seconds,runtime_seconds=model.record['runtime_seconds']+prediction_seconds,n_observations=len(train),n_training_systems=train.system.nunique(),n_parameters=len(model.map),data_rank=model.record['data_jacobian_rank'],data_effective_degrees_of_freedom=model.record['data_effective_degrees_of_freedom'],n_pure_latents=len(model.map)-model.latent_count,posterior_condition_number=float(np.linalg.cond(model.covariance)),posterior_clipping_fraction=model.record.get('sample_parameter_clipping_fraction'),posterior_draws_with_clipping_fraction=model.record.get('sample_rows_with_clipping_fraction'),at_parameter_bound=model.record['at_parameter_bound'],objective=model.record['objective'],nfev=model.record['nfev'],n_inducing=model.record['n_inducing'],phase_factor_enabled=True)
    for name,records in [('point_predictions.csv',points),('curves.csv',curves),('gamma_predictions.csv',gamma_rows),('interaction_functions.csv',energy_rows),('thermodynamic_diagnostics.csv',thermo),('per_system_diagnostics.csv',system_diagnostics),('model_diagnostics.csv',[diag])]:pd.DataFrame(records).to_csv(folder/name,index=False)
    with cache.open('wb') as stream:pickle.dump(model,stream)
    dump(folder/'COMPLETED.json',dict(model=method,training_rows=len(train),training_systems=int(train.system.nunique()),validation_rows=int(active.role.eq('validation').sum()),primary_outer_systems_evaluated=0))
    print('GLOBAL MODEL COMPLETE',method,flush=True);return method


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT);parser.add_argument('--draws',type=int,default=64);parser.add_argument('--workers',type=int,default=1);parser.add_argument('--max-nfev',type=int,default=200);parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));args=parser.parse_args()
    out=args.output.resolve()
    if ROOT not in out.parents:raise ValueError('All outputs must remain inside Eutectics')
    if args.draws<16:raise ValueError('Use at least sixteen joint uncertainty draws')
    out.mkdir(parents=True,exist_ok=True);inp=out/'inputs';inp.mkdir(exist_ok=True)
    source=SOURCE/'inputs';obs=pd.read_csv(source/'observations.csv');noise=pd.read_csv(source/'source_uncertainty.csv');properties=pd.read_csv(source/'pure_properties.csv');roles=pd.read_csv(source/'frozen_roles.csv')
    active=obs[obs.role.isin(['train','validation'])].copy()
    active=active.merge(noise[['system','source_row','conditional_perturbation_sd_K','fitting_scale_with_numerical_tolerance_K']],on=['system','source_row'],validate='one_to_one')
    active['sigma_K']=active.fitting_scale_with_numerical_tolerance_K
    train=active[active.role.eq('train')].copy();validation=active[active.role.eq('validation')].copy()
    if train.system.nunique()!=14 or len(train)!=119 or validation.system.nunique()!=3 or len(validation)!=25:raise ValueError('Frozen train/validation contract differs')
    keys=set(active.primary_key);properties=properties[properties.primary_key.isin(keys)].copy();pure=properties.set_index('primary_key').to_dict('index')
    pairs={s:tuple(g[g.component_index.eq(c)].primary_key.iloc[0] for c in [0,1]) for s,g in active.groupby('system',sort=True)}
    if set(train.system)&set(validation.system):raise ValueError('Validation mixture entered fitting cohort')
    protected=[source/name for name in ['observations.csv','source_uncertainty.csv','pure_properties.csv','frozen_roles.csv','excluded_minima.csv','metadata.json']]
    before={str(p.relative_to(ROOT)):digest(p) for p in protected}
    protocol=dict(stage='02_composition_descriptor',status='Exploratory validation-only proof of concept; initial stage1 temperature-only GP was not promoted; phase-valid correction assessed separately before this stage',models=args.methods,draws=args.draws,seed=20261203,
        data='All119 retained rows of14 frozen training mixtures; all25 rows of3 frozen validation mixtures used only for evaluation/modelselection. No primary/challenge model evaluation.',
        composition_holdout_reuse='The63 training-mixture compositions withheld in stage1 are intentionally reused as fitting rows in stage2, as authorized for dense training-mixture learning. Validation zero-shot model sees no target SLE rows.',
        given_pure='Supplied central values/spreads allowed for validation compounds. One source-lognormal latent per canonical compound property shared globally; missing SD fixed conditionally.',
        models_description='One universal ordered scalar function for both compound directions. GE models differentiate the full composition-dependent Gibbs potential. Direct activity models satisfy own pure limits but need not obey Gibbs-Duhem.',
        hyperparameters=dict(gp_sd_J_mol=2000.,energy_mean_sd_J_mol=10000.,length_x=.3,length_K=100.,length_chem=1.,direct_gp_sd_ln_gamma=1.,alpha=.3),
        phase_factor='Enabled for all models: observed assigned-solid equilibrium plus competing-solid undersaturation probit; softness uses the same supplied sourceSD plus .1K numerical scale, not additional physical variance',
        hyperparameter_selection='Fixed before this validation pilot; no outcome-driven tuning. Methods compared as a predeclared family.',
        likelihood='Same fixed-source-Jacobian Kelvin chemical-potential residual proxy as stage1, not an exact solved-temperature likelihood. sigma=sqrt(sourceSD^2+.1K^2); no artificial2K source variance.',
        uncertainty='Joint local one-mode Gauss-Newton Gaussian, fixed hyperparameters, finite basisQ; missing k-Q residual can understate uncertainty at unseen pairs. Bounds clipped and recorded. No MCMC or VI.',
        unknown_temperature='All SLE predictions solve unknown T from x,pair,pure properties. Bracketing uses training119 temperatures only. Observed validation T used only afterwards for scores and direct-gamma diagnostic references.',
        score_policy='Root fractions and all-point denominators retained; macro RMSE only complete eligible mixtures, with completeness shown. Model intervals plus independent reported source measurement uncertainty for replicate predictive calibration. Numerical.1K enters Gaussian NLPD fitting scale but is not physically sampled.',
        geometry='Actual evaluation compositions are supplied as prediction queries; no target mixture temperature used for inducing nodes or root choice. Historical split/branch eligibility was retrospective.',
        optimizer_max_nfev=args.max_nfev,primary_outer_systems_evaluated=0,
        predeclared_gate=dict(candidates=['composition_descriptor','composition_temperature_descriptor'],MAP_success_required=True,validation_system_count=3,min_each_validation_observation_valid_fraction=.9,max_validation_macro_RMSE='At most min(energy_descriptor,direct_activity_descriptor) on all3 complete validation mixtures',min_nominal95_empirical_coverage=.70,
            interpretation='Descriptive triage, not statistical proof. If both pass choose lower validation macro RMSE; exact tie favors composition-only. Lock candidate and report for root review, never automatically evaluate primary.'),
        source_input_hashes=before,model_source_sha256=digest(ROOT/'models/hybrid_descriptor_nrtl.py'),prediction_source_sha256=digest(ROOT/'models/hybrid_sle_prediction.py'))
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Protocol differs; choose a new output folder')
    dump(out/'protocol.json',protocol)
    active.to_csv(inp/'active_observations.csv',index=False);train.to_csv(inp/'training_observations.csv',index=False);validation.to_csv(inp/'validation_observations.csv',index=False);properties.to_csv(inp/'pure_properties.csv',index=False);roles.to_csv(inp/'frozen_roles.csv',index=False)
    excluded=pd.read_csv(source/'excluded_minima.csv');excluded[excluded.system.isin(active.system)].to_csv(inp/'excluded_minima.csv',index=False)
    dump(inp/'ordered_pairs.json',{k:list(v) for k,v in pairs.items()})
    payloads=[(str(out),method,train.to_dict('records'),active.to_dict('records'),pure,pairs,args.draws,args.max_nfev) for method in args.methods]
    completed=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(worker,p) for p in payloads]):
            completed.append(future.result());dump(out/'progress.json',dict(completed_models=completed,total_models=len(payloads),primary_outer_systems_evaluated=0))
    for name in ['point_predictions.csv','curves.csv','gamma_predictions.csv','interaction_functions.csv','thermodynamic_diagnostics.csv','per_system_diagnostics.csv','model_diagnostics.csv']:
        tables=[]
        for method in args.methods:
            path=out/'models'/method/name
            try:tables.append(pd.read_csv(path))
            except pd.errors.EmptyDataError:pass
        pd.concat(tables,ignore_index=True).to_csv(out/name,index=False)
    after={k:digest(ROOT/k) for k in before};dump(out/'source_preservation.json',dict(unchanged=before==after,before=before,after=after))
    if before!=after:raise ValueError('Frozen inputs changed')
    subprocess.run([sys.executable,'-B','-u',str(ROOT/'data_processing/plot_hybrid_descriptor_gp.py'),'--output',str(out)],cwd=ROOT,check=True)
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for p in [Path(__file__),ROOT/'data_processing/plot_hybrid_descriptor_gp.py',ROOT/'models/hybrid_descriptor_nrtl.py',ROOT/'models/hybrid_sle_prediction.py']:shutil.copy2(p,snapshot/p.name)
    dump(out/'COMPLETED.json',dict(models=completed,training_mixtures=14,training_observations=119,zero_shot_validation_mixtures=3,validation_observations=25,primary_outer_systems_evaluated=0,protected_inputs_unchanged=True))
    print('STAGE2 VALIDATION COMPLETE',out,flush=True)
if __name__=='__main__':main()
