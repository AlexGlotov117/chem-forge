"""Three-stage joint GP assessment, preserving the original option-1 artifacts."""
import argparse,json,pickle,sys,time,shutil,hashlib,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from models.joint_pure_activity_gp import JointPureActivityGP
from models.joint_temperature_likelihood_gp import TemperatureLikelihoodJointGP,fit_enthalpy_profile
from data_processing.run_option1_joint_gp import evaluate,dump,canonical
BASE=ROOT/'data/output/20261216/option1_joint_gp'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def restore_urea_sources(audit,keys,mu,C,out):
    rows=audit[audit.reason.eq('withheld_urea_property_for_recovery_assessment')].copy()
    # Workbook repeats the same Kozyro 1986, volume59 page1456 source in an
    # abbreviated citation. Record the exclusion without altering the workbook.
    rows['restoration_use']=True;rows['restoration_note']='Independent source; reported SD absent remains absent'
    for task,g in rows.groupby('task'):
        repeated=g[g.citation.str.contains('Kozyro',case=False)&g.citation.str.contains('1986')]
        for idx in repeated.sort_values('source_row').index[1:]:
            rows.loc[idx,'restoration_use']=False;rows.loc[idx,'restoration_note']='Duplicate bibliographic record of Kozyro1986 volume59 page1456; first full citation retained'
    rows.to_csv(out/'inputs/restored_urea_source_audit.csv',index=False)
    selected=rows[rows.restoration_use];paired=[]
    first=selected[selected.task.eq(0)].sort_values('source_row');second=selected[selected.task.eq(1)].sort_values('source_row')
    if first.citation.tolist()!=second.citation.tolist():raise ValueError('Pure task source pairings differ; manual pairing required')
    values=np.c_[first.value,second.value];logvalues=np.log(values);center=logvalues.mean(0)
    # Retain source-to-source spread, rather than shrinking it to a standard error.
    S=np.cov(logvalues,rowvar=False,ddof=1)
    for task,g in enumerate([first,second]):
        reported=g.source_sd.to_numpy(float);known=np.isfinite(reported)&(reported>0)
        if known.any():S[task,task]+=np.mean(np.log1p((reported[known]/g.value.to_numpy()[known])**2))
    key=canonical('NC(N)=O');ids=np.array([2*keys.index(key),2*keys.index(key)+1]);cross=C[:,ids];V=C[np.ix_(ids,ids)]+S
    gain=np.linalg.solve(V,cross.T).T;mm=mu+gain@(center-mu[ids]);CC=C-gain@cross.T;CC=(CC+CC.T)/2+np.eye(len(mu))*1e-12
    summary=[]
    for task in [0,1]:summary.append(dict(property=['Tm_K','Hfus_J_per_mol'][task],n_independent_sources=len(values),arithmetic_source_mean=values[:,task].mean(),source_sample_SD=values[:,task].std(ddof=1),log_evidence_center=center[task],log_evidence_variance=S[task,task],reported_SD_count=int(np.isfinite([first,second][task].source_sd).sum()),evidence_median=np.exp(center[task]),evidence_lower95=np.exp(center[task]-1.959964*np.sqrt(S[task,task])),evidence_upper95=np.exp(center[task]+1.959964*np.sqrt(S[task,task]))))
    pd.DataFrame(summary).to_csv(out/'inputs/restored_pure_evidence.csv',index=False)
    np.savez_compressed(out/'restored_pure_prior.npz',keys=np.array(keys),mean_log=mm,cov_log=CC,source_log_center=center,source_log_cov=S)
    return mm,CC,summary

def load_fit(out,name,cls,frame,keys,mu,C,pairs,feedback=True):
    folder=out/name;folder.mkdir(exist_ok=True);path=folder/'model.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    print('FIT',name,flush=True);start=time.perf_counter();model=cls(frame,keys,mu,C,pairs,feedback=feedback).fit(max_nfev=500);model.record['fit_seconds']=time.perf_counter()-start
    with path.open('wb') as f:pickle.dump(model,f)
    dump(folder/'fit.json',model.record);print('FITTED',name,model.record['success'],model.record['objective'],flush=True)
    return model

def main():
    global BASE
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'data/output/20261216/option1_identifiability_refinement');parser.add_argument('--draws',type=int,default=32);parser.add_argument('--baseline',type=Path,default=BASE);args=parser.parse_args();BASE=args.baseline.resolve();out=args.output.resolve()
    if ROOT not in out.parents or out==BASE:raise ValueError('Use a separate Eutectics output folder')
    out.mkdir(parents=True,exist_ok=True);(out/'inputs').mkdir(exist_ok=True)
    protected=[ROOT/'data/input/pure_component_literature.xlsx',ROOT/'data/input/mixture_literature.xlsx']+list(BASE.rglob('*'))
    protected=[p for p in protected if p.is_file()];before={str(p.relative_to(ROOT)):digest(p) for p in protected}
    for f in ['mixture_observations.csv','initial_mixture_training.csv','pure_source_audit.csv','pure_training_records.csv']:shutil.copy2(BASE/'inputs'/f,out/'inputs'/f)
    frame=pd.read_csv(out/'inputs/mixture_observations.csv');train=pd.read_csv(out/'inputs/initial_mixture_training.csv');audit=pd.read_csv(out/'inputs/pure_source_audit.csv');prior=np.load(BASE/'pure_prior.npz');keys=prior['keys'].tolist();mu=prior['mean_log'];C=prior['cov_log']
    with (BASE/'B_joint_direct/model.pkl').open('rb') as f:old=pickle.load(f)
    pairs=old.pairs;mm,CC,evidence=restore_urea_sources(audit,keys,mu,C,out)
    protocol=dict(created='2026-12-16',baseline=str(BASE),baseline_preserved=True,mixture_training_rows=len(train),composition_holdouts=63,zero_shot_validation_rows=25,primary_test_used=False,draws=args.draws,activity_prior='Unchanged direct lnGamma=(1-ownx)^2 universal composition/ordered-fingerprint GP; no temperature input; fixed hyperparameters',pure_restoration='Only formerly withheld urea source evidence is newly conditioned; other pure-source evidence already in original MTGPR posterior is not counted again. Full correlated posterior retained.',source_spread='Paired log Tm/H source sample covariance retained, not divided by number of sources; supplied source variance added if available. Empirical source distribution is not claimed a calibrated posterior for the exact true compound.',duplicate='Abbreviated Kozyro1986 volume59 page1456 duplicate excluded from new aggregation only; previous results remain unchanged.',steps=['C: restored pure evidence, old proxy likelihood','D: same evidence, exact direct temperature likelihood','E: same exact likelihood with no pure feedback, linear-response cut comparator','Training-only fusion-enthalpy profiles under broad/restored priors; exact equality and two optimizer starts'],uncertainty='Unclipped local Gauss-Newton Gaussian; finite-rank mixture GP; fixed hyperparameters; no MCMC/VI; primary scores use supplied source noise without arbitrary mixture variance',profile_selection='Predetermined enthalpy grid, source mean, and unrestricted training MAPs; no held-out temperatures enter profile fitting or selection')
    dump(out/'protocol.json',protocol)
    variants=[('C_restored_properties_proxy',JointPureActivityGP,True),('D_restored_temperature_joint',TemperatureLikelihoodJointGP,True),('E_restored_temperature_cut',TemperatureLikelihoodJointGP,False)]
    models={}
    for name,cls,feedback in variants:
        m=load_fit(out,name,cls,train,keys,mm,CC,pairs,feedback);models[name]=m
        if not (out/name/'curves.csv').exists():evaluate(m,name,frame,pairs,out,args.draws,audit)
    # Broad-prior temperature fit isolates the likelihood change from evidence.
    broad=load_fit(out,'F_broad_temperature_joint',TemperatureLikelihoodJointGP,train,keys,mu,C,pairs)
    models['F_broad_temperature_joint']=broad
    if not (out/'F_broad_temperature_joint/curves.csv').exists():evaluate(broad,'F_broad_temperature_joint',frame,pairs,out,args.draws,audit)
    for filename in ['points.csv','curves.csv','thermodynamics.csv']:pd.concat([pd.read_csv(out/name/filename) for name in models],ignore_index=True).to_csv(out/filename,index=False)
    folder=out/'03_enthalpy_profiles';folder.mkdir(exist_ok=True);idx=2*keys.index(canonical('NC(N)=O'))+1
    source_mean=evidence[1]['arithmetic_source_mean'];grid=np.unique(np.r_[3000.,5000.,7000.,10000.,12000.,source_mean,16000.,19000.,22000.])
    profiles=[]
    for label,model in [('restored',models['D_restored_temperature_joint']),('broad',broad)]:
        localgrid=np.unique(np.r_[grid,np.exp(model.pure_log_mean[idx]+model.pure_L[idx]@model.map[model.latent_count:])])
        for H in localgrid:
            path=folder/(label+'_'+format(H,'.6f')+'.json')
            if path.exists():row=json.loads(path.read_text())
            else:
                print('PROFILE',label,H,flush=True);row,z=fit_enthalpy_profile(model,idx,H,max_nfev=500);row['pure_evidence']=label;dump(path,row);np.save(path.with_suffix('.npy'),z)
            profiles.append(row)
    pd.DataFrame(profiles).drop(columns='starts').to_csv(out/'enthalpy_profile.csv',index=False)
    after={p:digest(ROOT/p) for p in before};dump(out/'source_preservation.json',dict(unchanged=before==after,before=before,after=after))
    if before!=after:raise ValueError('Protected source/baseline changed')
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
    for path in [Path(__file__),ROOT/'models/joint_temperature_likelihood_gp.py',ROOT/'models/joint_pure_activity_gp.py',ROOT/'models/hybrid_descriptor_nrtl.py',ROOT/'models/hybrid_sle_prediction.py']:shutil.copy2(path,snap/path.name)
    import subprocess
    subprocess.run([sys.executable,str(ROOT/'data_processing/report_option1_identifiability_refinement.py'),'--output',str(out),'--baseline',str(BASE)],check=True)
if __name__=='__main__':main()
