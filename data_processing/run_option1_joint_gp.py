"""Option1 assessment: MTGPR pure posterior, joint SLE feedback and cut control."""
import argparse,hashlib,json,pickle,sys,time,shutil,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from rdkit import Chem
from models.joint_pure_activity_gp import PureFusionMTGP,JointPureActivityGP,condition_log_property
from models.hybrid_sle_prediction import solve_liquidus,thermodynamic_diagnostics
from data_processing.run_partner_sharing_study import slug
SOURCE=ROOT/'data/benchmarks/sle_v1/inputs'

def dump(p,v):p.write_text(json.dumps(v,indent=2,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a)))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(s):
    m=Chem.MolFromSmiles(str(s));return Chem.MolToSmiles(m) if m is not None else None

def pure_inputs():
    records=[];audit=[];workbook=ROOT/'data/input/pure_component_literature.xlsx'
    for task,sheet in enumerate(['Melting Point','Enthalpy of Fusion']):
        d=pd.read_excel(workbook,sheet_name=sheet)
        for i,row in d.iterrows():
            value=pd.to_numeric(row['Value'],errors='coerce');sd=pd.to_numeric(row['Value Uncertainty'],errors='coerce');key=canonical(row.SMILES)
            citation=str(row['Value Source']);unit=str(row['Unit']);factor=1. if task==0 or unit=='J/mol' else 1000. if unit=='kJ/mol' else None
            reason='eligible_independent_source'
            if key is None or not np.isfinite(value) or value<=0:reason='missing_or_invalid_value'
            elif factor is None or (task==0 and unit!='K'):reason='unsupported_unit'
            elif __import__('re').search(r'estimat|infer|\bSLE\b',citation,__import__('re').I):reason='derived_or_SLE_related_record_excluded_conservatively'
            elif str(row['Full Name']).strip().lower()=='urea':reason='withheld_urea_property_for_recovery_assessment'
            record=dict(primary_key=key,compound=row['Full Name'],task=task,value=float(value*factor) if factor and np.isfinite(value) else np.nan,source_sd=float(sd*factor) if factor and np.isfinite(sd) and sd>0 else np.nan,unit='K' if task==0 else 'J/mol',citation=citation,source_file=str(workbook),sheet=sheet,source_row=i+2,reason=reason)
            audit.append(record)
            if reason=='eligible_independent_source':records.append(record)
    frame=pd.DataFrame(records).drop_duplicates(['primary_key','task','value','citation']);return frame,pd.DataFrame(audit)

def quantiles(a):
    a=np.where(np.isfinite(a),a,np.nan)
    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);q=np.nanquantile(a,[.025,.5,.975],axis=0)
    valid=np.isfinite(a).mean(0);q=np.where(valid[None,:]>=.9,q,np.nan);return q,valid

def evaluate(model,name,frame,pairs,out,ndraw,pure_audit):
    folder=out/name;folder.mkdir(exist_ok=True);draws=model.sample(ndraw,20261216)
    props=model.property_draws(draws);np.savez_compressed(folder/'posterior.npz',map=model.map,covariance=model.covariance,data_jacobian=model.data_jacobian,draws=draws,pure_draws=props,pure_log_prior_mean=model.pure_log_mean,pure_log_prior_cov=model.pure_log_cov,keys=np.array(model.keys))
    with (folder/'model.pkl').open('wb') as f:pickle.dump(model,f)
    dump(folder/'fit.json',model.record);property_rows=[]
    for i,key in enumerate(model.keys):
        for t,field in enumerate(['Tm_K','Hfus_J_per_mol']):
            q=np.quantile(props[:,i,t],[.025,.5,.975]);prior=np.exp(model.pure_log_mean[2*i+t]);truth=pure_audit[(pure_audit.primary_key.eq(key))&pure_audit.task.eq(t)&pure_audit.reason.eq('withheld_urea_property_for_recovery_assessment')]
            property_rows.append(dict(model=name,primary_key=key,property=field,prior_median=prior,posterior_median=q[1],lower95=q[0],upper95=q[2],heldout_source_mean=truth.value.mean() if len(truth) else np.nan,n_heldout_source_records=len(truth),covered_source_mean=bool(q[0]<=truth.value.mean()<=q[2]) if len(truth) else None))
    pd.DataFrame(property_rows).to_csv(folder/'pure_property_predictions.csv',index=False)
    points=[];curves=[];thermo=[];cost=time.perf_counter();training_T=model.frame.T_K.to_numpy()
    for system,g in frame.groupby('system',sort=True):
        x=np.unique(np.r_[np.linspace(0,1,61),g.x1.to_numpy()]);idx=np.searchsorted(x,g.x1.to_numpy());view=model.view(system)
        result=solve_liquidus(view,x,draws,training_T);samples=result['sample_stable'];q,valid=quantiles(samples)
        np.savez_compressed(folder/(slug(system)+'_phase.npz'),x1=x,central=result['central_stable'],samples=samples,branch_samples=result['sample_branch'],root_counts=result['central_root_count'])
        for k,v in enumerate(x):curves.append(dict(model=name,system=system,role=g.role.iloc[0],x1=v,median_K=q[1,k],lower95_K=q[0,k],upper95_K=q[2,k],valid_fraction=valid[k],central_K=result['central_stable'][k]))
        rng=np.random.default_rng(20261216)
        for j,row in enumerate(g.itertuples(index=False)):
            k=idx[j];vs=samples[:,k]+rng.normal(0,row.conditional_perturbation_sd_K,len(samples));good=np.isfinite(vs);eligible=good.mean()>=.9;qq=np.quantile(vs[good],[.025,.5,.975]) if eligible else [np.nan]*3
            part='zero_shot_validation' if row.role=='validation' else 'sparse_training' if row.source_row in set(model.frame[model.frame.system.eq(system)].source_row) else 'heldout_composition'
            pred=q[1,k];points.append(dict(model=name,system=system,role=row.role,source_row=row.source_row,partition=part,x1=row.x1,T_observed_K=row.T_K,T_predicted_K=pred,error_K=pred-row.T_K,lower95_K=qq[0],upper95_K=qq[2],covered95=bool(qq[0]<=row.T_K<=qq[2]),valid_fraction=good.mean()))
        thermo.extend(dict(model=name,system=system,**d) for d in thermodynamic_diagnostics(view,[float(training_T.mean())]))
        print('PREDICTED',name,system,flush=True)
    model.record['prediction_seconds']=time.perf_counter()-cost;dump(folder/'fit.json',model.record)
    pd.DataFrame(points).to_csv(folder/'points.csv',index=False);pd.DataFrame(curves).to_csv(folder/'curves.csv',index=False);pd.DataFrame(thermo).to_csv(folder/'thermodynamics.csv',index=False)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--draws',type=int,default=32);args=parser.parse_args();out=args.output.resolve()
    if ROOT not in out.parents:raise ValueError('All artifacts must remain in Eutectics')
    out.mkdir(parents=True,exist_ok=True);inp=out/'inputs';inp.mkdir(exist_ok=True)
    obs=pd.read_csv(SOURCE/'observations.csv');noise=pd.read_csv(SOURCE/'source_uncertainty.csv');frame=obs[obs.role.isin(['train','validation'])].merge(noise[['system','source_row','conditional_perturbation_sd_K','fitting_scale_with_numerical_tolerance_K']],on=['system','source_row'],validate='one_to_one');frame['sigma_K']=frame.fitting_scale_with_numerical_tolerance_K
    train=frame[frame.role.eq('train')&frame.sparse_train].copy();keys=sorted(set(frame.primary_key));pairs={s:tuple(g[g.component_index.eq(c)].primary_key.iloc[0] for c in [0,1]) for s,g in frame.groupby('system')}
    rec,audit=pure_inputs();rec.to_csv(inp/'pure_training_records.csv',index=False);audit.to_csv(inp/'pure_source_audit.csv',index=False);frame.to_csv(inp/'mixture_observations.csv',index=False);train.to_csv(inp/'initial_mixture_training.csv',index=False)
    protected=[ROOT/'data/input/pure_component_literature.xlsx',ROOT/'data/input/mixture_literature.xlsx',SOURCE/'observations.csv',SOURCE/'source_uncertainty.csv'];before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    protocol=dict(created='2026-12-16',option='1 joint hierarchical GP, not unrestricted free energy option4',targets=['Tm_K','Hfus_J_per_mol'],pure_gp='Exact 2task GP in logTm/logH, learned correlated task kernel, normalized Morgan counts; no Hformation; independent original source rows only; learned task residual distinguished from reported sourceSD',pure_holdout='All urea pure Tm/H source records excluded from MTGPR training, values used only for assessment and subsequent explicitly labeled one-Tm-measurement update',mixture_split='14train systems:56 historical sparse points fit,63compositionpoints test;3validation systems25zero-shot points; primary4 neverevaluated',control='A_no_feedback: linear-response cut Gaussian keeps joint MTGPR pure marginal fixed while propagating conditional mixture response; B_joint uses sameprior andSLE likelihood withfeedback',activity='Direct GP lnGamma=(1-ownx)^2*GP(ownx,ordered descriptors), exactpurevalue andzerofirstderivative; secondary jointGE/NRTL compositionenergyGP comparator',pure_boundaries='PurepointTm uncertain; smoothpurelnGamma zero derivative yields slope R*Tm²/H; sourcecorrelations preserved, no extra duplicate endpoint observations',likelihood='Same Kelvin-scaled SLEresidual proxy plus competing-solid probit for controls andjointmodels; not exact roottemperaturelikelihood',uncertainty='GaussNewton/Laplace one mode forjoint; linearresponsecut forA; fixedmixturehyperparams; finitefeatureQ; no clipping; rootfailurescounted; noMCMC/VI',draws=args.draws,source_hashes=before,formation_included=False,independent_pure_records=len(rec),update_demo='Remove one predetermined urea-solid row from original56training rows, then add it once; the63 compositionholdouts and25validation rows remain excluded. Independently add one withheld ureaTm source as puremeasurement and recondition; Hfus stayswithheld.')
    dump(out/'protocol.json',protocol)
    if (out/'pure_mtgp.pkl').exists():
        with (out/'pure_mtgp.pkl').open('rb') as f:gp=pickle.load(f)
    else:
        gp=PureFusionMTGP(rec).fit()
        with (out/'pure_mtgp.pkl').open('wb') as f:pickle.dump(gp,f)
    dump(out/'pure_mtgp_fit.json',gp.record);mu,C=gp.posterior(keys);np.savez_compressed(out/'pure_prior.npz',mean_log=mu,cov_log=C,keys=np.array(keys))
    variants=[('A_no_feedback',False,'direct_activity_descriptor'),('B_joint_direct',True,'direct_activity_descriptor'),('B_joint_GE',True,'composition_descriptor')]
    for name,feedback,method in variants:
        folder=out/name;folder.mkdir(exist_ok=True);path=folder/'model.pkl'
        if path.exists():
            with path.open('rb') as f:model=pickle.load(f)
        else:
            print('FIT',name,len(train),len(keys),flush=True);start=time.perf_counter();model=JointPureActivityGP(train,keys,mu,C,pairs,feedback,method).fit(max_nfev=350);model.record['fit_seconds']=time.perf_counter()-start
            with path.open('wb') as f:pickle.dump(model,f)
        evaluate(model,name,frame,pairs,out,args.draws,audit)
    # Controlled update demonstrations: no final-assessment row is acquired.
    ureakey=canonical('NC(N)=O');candidates=train[train.primary_key.eq(ureakey)&train.component_index.eq(0)].sort_values(['system','source_row']);action=candidates.iloc[0];initial=train[~(train.system.eq(action.system)&train.source_row.eq(action.source_row))]
    updates=[]
    for name,training,m,c in [('before_new_SLE',initial,mu,C),('after_new_SLE',train,mu,C)]:
        if name=='after_new_SLE':
            with (out/'B_joint_direct/model.pkl').open('rb') as f:model=pickle.load(f)
        else:model=JointPureActivityGP(training,keys,m,c,pairs,True).fit(max_nfev=350)
        ps=model.property_draws(model.sample(args.draws,20261216));updates.append(dict(stage=name,n_mixture_observations=len(training),urea_Tm_median=float(np.median(ps[:,keys.index(ureakey),0])),urea_Hfus_median=float(np.median(ps[:,keys.index(ureakey),1])),joint_covariance_trace=float(np.trace(model.covariance)),success=model.record['success']))
    new=audit[(audit.primary_key.eq(ureakey))&audit.task.eq(0)&audit.reason.eq('withheld_urea_property_for_recovery_assessment')].sort_values('source_row').iloc[0]
    m,C2=condition_log_property(mu,C,2*keys.index(ureakey),new.value,new.source_sd,.1);model=JointPureActivityGP(train,keys,m,C2,pairs,True).fit(max_nfev=350)
    ps=model.property_draws(model.sample(args.draws,20261216));updates.append(dict(stage='after_one_new_pure_Tm',n_mixture_observations=len(train),urea_Tm_median=float(np.median(ps[:,keys.index(ureakey),0])),urea_Hfus_median=float(np.median(ps[:,keys.index(ureakey),1])),joint_covariance_trace=float(np.trace(model.covariance)),success=model.record['success']))
    pd.DataFrame(updates).to_csv(out/'update_demo.csv',index=False);dump(out/'update_actions.json',dict(SLE_action=action.to_dict(),pure_Tm_action=new.to_dict(),explanation='Newpuremeasurement conditions original pure-onlyMTGPR prior, followed byrefitexistingrawSLEonce; mixture-inferredproperties neverfed backasnewpuremeasurements'))
    for filename in ['points.csv','curves.csv','pure_property_predictions.csv','thermodynamics.csv']:pd.concat([pd.read_csv(out/n/filename) for n,_,_ in variants],ignore_index=True).to_csv(out/filename,index=False)
    after={k:sha(ROOT/k) for k in before};dump(out/'source_preservation.json',dict(unchanged=before==after,before=before,after=after))
    if before!=after:raise ValueError('Protected source changed')
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
    for p in [Path(__file__),ROOT/'models/joint_pure_activity_gp.py',ROOT/'models/hybrid_descriptor_nrtl.py',ROOT/'models/hybrid_sle_prediction.py']:shutil.copy2(p,snap/p.name)
    print('ASSESSMENT FITS COMPLETE',out,flush=True)
    import subprocess
    subprocess.run([sys.executable,str(ROOT/'data_processing/report_option1_joint_gp.py'),'--output',str(out)],check=True)
if __name__=='__main__':main()
