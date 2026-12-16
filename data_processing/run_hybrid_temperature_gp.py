"""First-stage local hybrid GP--NRTL assessment on frozen composition holdouts."""
import argparse,hashlib,json,multiprocessing,pickle,shutil,subprocess,sys,time,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scipy.special import logsumexp
from models.hybrid_gp_nrtl import HybridNRTL,METHODS
from models.hybrid_sle_prediction import solve_liquidus,thermodynamic_diagnostics
from data_processing.run_partner_sharing_study import slug

def dump(path,value):path.write_text(json.dumps(value,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def quantile(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);q=np.nanquantile(np.where(np.isfinite(a),a,np.nan),[.025,.5,.975],axis=0)
    fraction=np.isfinite(a).mean(axis=0);q[:,fraction<.9]=np.nan
    return q,fraction

def worker(payload):
    out,system,frame,pure,draw_count=payload;out=Path(out);folder=out/'mixtures'/slug(system);folder.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(frame);training=frame[frame.sparse_train].copy();training['sigma_K']=training.fitting_scale_with_numerical_tolerance_K
    allx=np.unique(np.r_[np.linspace(0,1,101),frame.x1.to_numpy()]);lookup=np.searchsorted(allx,frame.x1.to_numpy())
    role=frame.role.iloc[0];points=[];curves=[];diagnostics=[];functions=[];thermo=[];energy_start=None
    for method in METHODS:
        f=folder/(method+'.pkl')
        if f.exists():
            with f.open('rb') as stream:model=pickle.load(stream)
        else:
            starts=[None] if method.startswith('direct_GP') else [energy_start,None] if energy_start is not None else [None,[-5000.,-5000.],[-10000.,5000.],[5000.,-10000.]]
            candidates=[];attempts=[]
            for start in starts:
                model=HybridNRTL(training,pure,method=method,phase_factor=True,gp_sd=2000.,length_K=100.,n_inducing=6,seed=20261203)
                model.fit(initial_energy=start,max_nfev=350);attempts.append(model.record.copy());candidates.append(model)
            model=min(candidates,key=lambda m:m.record['objective']);model.record['multistart_attempts']=attempts
            with f.open('wb') as stream:pickle.dump(model,stream)
        if method=='constant_energy':energy_start=model.predict(np.array([.5]),np.array([400.]))['energies'][0]
        seed=20261203+int(hashlib.sha256((system+method).encode()).hexdigest()[:6],16)
        draws=model.sample(n=draw_count,seed=seed);start=time.perf_counter()
        result=solve_liquidus(model,allx,draws,training.T_K.to_numpy())
        prediction_seconds=time.perf_counter()-start
        central=np.asarray(result['central_stable']);samples=np.asarray(result['sample_stable']);branches=np.asarray(result['sample_branch'])
        q,valid=quantile(samples);bq=[quantile(branches[:,c])[0] for c in [0,1]]
        np.savez_compressed(folder/(method+'_posterior_and_phase.npz'),map=model.map,covariance=model.covariance,data_jacobian=model.data_jacobian,draws=draws,x1=allx,central_branch=result['central_branch'],central_stable=central,sample_branch=branches,sample_stable=samples,central_root_count=result['central_root_count'])
        model.record['prediction_seconds']=prediction_seconds
        model.record['total_multistart_fit_seconds']=sum(a['runtime_seconds'] for a in model.record.get('multistart_attempts',[model.record]))
        dump(folder/(method+'_fit.json'),model.record)
        diag=dict(system=system,model=method,role=role,success=model.record['success'],n_observations=len(training),n_parameters=len(model.map),data_rank=model.record['data_jacobian_rank'],n_pure_latents=len(model.map)-model.latent_count,
            data_effective_degrees_of_freedom=model.record['data_effective_degrees_of_freedom'],fit_seconds=model.record['total_multistart_fit_seconds'],prediction_seconds=prediction_seconds,
            runtime_seconds=model.record['total_multistart_fit_seconds']+prediction_seconds,posterior_condition_number=float(np.linalg.cond(model.covariance)),
            posterior_clipping_fraction=model.record.get('sample_parameter_clipping_fraction'),posterior_draws_with_clipping_fraction=model.record.get('sample_rows_with_clipping_fraction'),
            root_failure_fraction=float((~np.isfinite(samples)).mean()),central_multiple_root_fraction=float((np.asarray(result['central_root_count'])>1).any(axis=0).mean()),objective=model.record['objective'],at_parameter_bound=model.record['at_parameter_bound'])
        diagnostics.append(diag)
        for i,x in enumerate(allx):
            curves.append(dict(system=system,model=method,role=role,x1=x,central_T_K=central[i],predicted_T_K=q[1,i],lower_95_K=q[0,i],upper_95_K=q[2,i],valid_fraction=valid[i],branch0_median_K=bq[0][1,i],branch1_median_K=bq[1][1,i]))
        rng=np.random.default_rng(seed+1)
        for i,row in enumerate(frame.itertuples(index=False)):
            k=lookup[i];latent=samples[:,k];physical_sigma=float(row.conditional_perturbation_sd_K)
            # Independent replicate observation uncertainty only; pure uncertainty
            # is already coupled through the joint local posterior draws.
            predictive=latent+rng.normal(0,physical_sigma,size=draw_count)
            good=np.isfinite(predictive);fraction=float(good.mean());ok=fraction>=.9
            qs=np.nanquantile(predictive[good],[.025,.05,.25,.5,.75,.95,.975]) if ok else np.full(7,np.nan)
            sigma=float(row.fitting_scale_with_numerical_tolerance_K)
            logp=logsumexp(-.5*((row.T_K-latent[good])/sigma)**2-np.log(sigma*np.sqrt(2*np.pi)))-np.log(good.sum()) if ok else np.nan
            vv=predictive[good];crps=float(np.mean(np.abs(vv-row.T_K))-.5*np.mean(np.abs(vv[:,None]-vv[None,:]))) if ok else np.nan
            value=q[1,k];error=value-row.T_K
            points.append(dict(system=system,model=method,role=role,source_row=int(row.source_row),partition='sparse_train' if row.sparse_train else 'composition_test',component_index=int(row.component_index),x1=row.x1,observed_T_K=row.T_K,predicted_T_K=value,central_T_K=central[k],latent_lower_95_K=q[0,k],latent_upper_95_K=q[2,k],predictive_lower_95_K=qs[0],predictive_upper_95_K=qs[6],covered_95=bool(qs[0]<=row.T_K<=qs[6]) if ok else False,covered_90=bool(qs[1]<=row.T_K<=qs[5]) if ok else False,covered_50=bool(qs[2]<=row.T_K<=qs[4]) if ok else False,valid_fraction=fraction,negative_log_predictive_density=-logp,CRPS_K=crps,error_K=error,absolute_error_K=abs(error),physical_observation_SD_K=physical_sigma,numerical_tolerance_K=.1))
        temp=np.linspace(float(training.T_K.min()),float(max(training.T_K.max(),max(p['Tm_K'] for p in pure))),101)
        pred=model.predict(np.full(len(temp),.5),temp,draws=draws)['energies']
        if not method.startswith('direct_GP'):
            qq=[quantile(pred[:,:,c])[0] for c in [0,1]]
            for j,t in enumerate(temp):
                corr=float(np.corrcoef(pred[:,j,0],pred[:,j,1])[0,1]) if np.std(pred[:,j,0])>0 and np.std(pred[:,j,1])>0 else np.nan
                functions.append(dict(system=system,model=method,T_K=t,energy12_mean=float(np.mean(pred[:,j,0])),energy12_lower95=qq[0][0,j],energy12_upper95=qq[0][2,j],energy21_mean=float(np.mean(pred[:,j,1])),energy21_lower95=qq[1][0,j],energy21_upper95=qq[1][2,j],energy_direction_correlation=corr))
        for record in thermodynamic_diagnostics(model,[float(training.T_K.min()),float(training.T_K.mean()),float(training.T_K.max())]):thermo.append(dict(system=system,model=method,role=role,**record))
        print('MODEL DONE',system,method,'MAPsuccess',model.record['success'],'heldout RMSE',float(np.sqrt(np.nanmean(np.array([v['error_K'] for v in points if v['model']==method and v['partition']=='composition_test'])**2))),flush=True)
    for filename,data in [('point_predictions.csv',points),('curves.csv',curves),('model_diagnostics.csv',diagnostics),('interaction_functions.csv',functions),('thermodynamic_diagnostics.csv',thermo)]:pd.DataFrame(data).to_csv(folder/filename,index=False)
    dump(folder/'COMPLETED.json',dict(system=system,models=len(METHODS),sparse_train=len(training),composition_test=int((~frame.sparse_train).sum()),outer_test_not_used=True));return system

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=3);parser.add_argument('--draws',type=int,default=64);args=parser.parse_args()
    out=args.output.resolve()
    if ROOT not in out.parents:raise ValueError('Output must remain in Eutectics')
    obs=pd.read_csv(out/'inputs/observations.csv');noise=pd.read_csv(out/'inputs/source_uncertainty.csv');props=pd.read_csv(out/'inputs/pure_properties.csv').set_index('primary_key')
    frame=obs[obs.stage1_use].merge(noise[['system','source_row','conditional_perturbation_sd_K','fitting_scale_with_numerical_tolerance_K']],on=['system','source_row'],validate='one_to_one')
    protocol=dict(stage='01_temperature_gp_phase_valid',phase_factor=True,phase_factor_description='Other-solid undersaturation probit at each assigned observation using the existing fitting scale; source-based or numerical softening, not new physical variance or extra independent T observations',models=list(METHODS),draws=args.draws,seed=20261203,GP_prior_SD_J_mol=2000.,GP_length_K=100.,GP_inducing_nodes=6,energy_mean_prior_SD_J_mol=10000.,
        split='Frozen historical two observations per branch; 14 training mixtures 56fit/63compositiontest; 3 validation mixtures12fit/13compositiontest; outer test/challenges untouched',
        hyperparameters='Fixed before this pilot; no heldout composition or outertest tuning',
        likelihood='Kelvin-scaled SLEchemicalpotentialresidual proxy at trainingT, Gaussian sourceSD plus.1K numerical tolerance; dlnGamma/dT omitted in proxy, accuracy/calibration assessed on solved unknown temperatures',
        uncertainty='Joint local MAP+GaussNewton Gaussian for latent functions and source-positive pure parameters within eachbinary; clippedbounds; noMCMC/VI/hyperparameterintegration; finite-rank kernelQ noresidualk-Q',
        benchmark='Matched nonlinearSLEsite likelihood and purepriors for all six; direct_GP_x/xT are refittedfinite-rank baselines, not reusedall-data historicalmodels. QuadraticNRTL equivalentenergyfunctionfamily but regularized well-scaledprior, notverbatimCode11.',
        thermodynamic_assumptions='Assigned pure crystalline solid; one liquid; immisciblepure solids; Cp neglected; no globalLLE/multisolidGibbsminimization',
        stage0_review='See ../00_literature_review/REVIEW.md and STAGE_RECOMMENDATION.md; exactGP-NRTLprecedent notverified, nofirstclaim',
        protected_input_hashes={str(p.relative_to(ROOT)):digest(p) for p in (out/'inputs').glob('*') if p.is_file()})
    if (out/'protocol.json').exists():
        existing=json.loads((out/'protocol.json').read_text())
        if existing!=protocol:raise ValueError('Scientific protocol differs; use a new output folder')
    dump(out/'protocol.json',protocol)
    payloads=[]
    for system,g in frame.groupby('system',sort=True):
        pure=[props.loc[g[g.component_index.eq(c)].primary_key.iloc[0]].to_dict() for c in [0,1]]
        payloads.append((str(out),system,g.to_dict('records'),pure,args.draws))
    done=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(worker,p) for p in payloads]):done.append(future.result());dump(out/'progress.json',dict(completed=len(done),total=len(payloads),latest=done[-1]))
    for name in ['point_predictions.csv','curves.csv','model_diagnostics.csv','interaction_functions.csv','thermodynamic_diagnostics.csv']:
        pd.concat([pd.read_csv(out/'mixtures'/slug(p[1])/name) for p in payloads],ignore_index=True).to_csv(out/name,index=False)
    subprocess.run([sys.executable,'-B','-u',str(ROOT/'data_processing/plot_hybrid_temperature_gp.py'),'--output',str(out)],cwd=ROOT,check=True)
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
    for p in [Path(__file__),ROOT/'models/hybrid_gp_nrtl.py',ROOT/'models/hybrid_sle_prediction.py',ROOT/'data_processing/plot_hybrid_temperature_gp.py',ROOT/'data_processing/prepare_hybrid_gp_nrtl_inputs.py']:shutil.copy2(p,snap/p.name)
    after={k:digest(ROOT/k) for k in protocol['protected_input_hashes']};dump(out/'source_preservation.json',dict(unchanged=after==protocol['protected_input_hashes'],before=protocol['protected_input_hashes'],after=after))
    dump(out/'COMPLETED.json',dict(mixtures=len(done),models=len(METHODS),fits=len(done)*len(METHODS),sparse_training_points=int(frame.sparse_train.sum()),heldout_composition_points=int((~frame.sparse_train).sum()),primary_outer_test_not_used=True))
    print('STAGE1 COMPLETE',out,flush=True)
if __name__=='__main__':main()
