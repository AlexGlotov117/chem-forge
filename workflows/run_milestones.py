"""Fresh scientific integration runs for the two research milestones.

No Git network operations. Outputs/caches are separate from historical studies.
"""
import argparse,datetime,hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd,numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,default=str))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--milestone',choices=['comparison','joint','all'],default='all');ap.add_argument('--output',type=Path,required=True);ap.add_argument('--draws',type=int,default=32);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--include-reference',action='store_true',help='Also rerun upstream Code11 GPflow and matched GPyTorch for the three built-in systems');args=ap.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'data/output'):raise ValueError('Generated outputs must remain in data/output')
    out.mkdir(parents=True,exist_ok=True);logs=out/'logs';logs.mkdir(exist_ok=True)
    if (out/'verification.json').exists():raise ValueError('Choose a new folder for a fresh verification; completed runs are immutable')
    protected=[p for base in [ROOT/'data/input',ROOT/'data/benchmarks'] for p in base.rglob('*') if p.is_file()]
    before={str(p.relative_to(ROOT)):sha(p) for p in protected};commands=[];checks=[]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',OMP_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',CUDA_VISIBLE_DEVICES='-1')
    def run(name,script,*argv,code=False):
        command=[sys.executable,'-B',('-c' if code else str(ROOT/script)),*([script] if code else []),*map(str,argv)];start=time.perf_counter();print('START',name,flush=True)
        with (logs/(name+'.log')).open('w') as f:result=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        row=dict(stage=name,command=command,exit_code=result.returncode,seconds=time.perf_counter()-start,log=str((logs/(name+'.log')).relative_to(out)));commands.append(row);write(out/'progress.json',commands)
        print('FINISH',name,'exit',result.returncode,'seconds',row['seconds'],flush=True)
        if result.returncode:raise RuntimeError(name+' failed; see '+row['log'])
    status='passed';failure=None
    try:
        if args.milestone in ['comparison','all']:
            base=out/'milestone_1';local=base/'01_local_sle_models';(local/'inputs').mkdir(parents=True,exist_ok=True)
            for p in (ROOT/'data/benchmarks/sle_v1/inputs').iterdir():shutil.copy2(p,local/'inputs'/p.name)
            run('local_sle_models','data_processing/run_hybrid_temperature_gp.py','--output',local,'--draws',args.draws,'--workers',args.workers)
            run('global_descriptor_models','data_processing/run_hybrid_descriptor_gp.py','--output',base/'02_global_descriptor_models','--draws',args.draws,'--workers',args.workers,'--max-nfev',200)
            run('global_training_figures','data_processing/plot_hybrid_descriptor_training_fits.py','--source',base/'02_global_descriptor_models')
            roles=pd.read_csv(ROOT/'data/benchmarks/sle_v1/inputs/frozen_roles.csv');systems=roles[roles.role.isin(['train','validation'])].system.tolist()
            run('conventional_nrtl_source_uncertainty','data_processing/run_four_method_uncertainty_comparison.py','--output',base/'03_conventional_nrtl','--draws',args.draws,'--workers',args.workers,'--systems',*systems)
            for name,folder,n in [('local',local,102),('global',base/'02_global_descriptor_models',5)]:
                d=pd.read_csv(folder/'model_diagnostics.csv');checks.append(dict(check=name+'_fit_count',passed=len(d)==n,expected=n,actual=len(d),optimizer_warnings=int((~d.success.astype(bool)).sum())))
            for folder in [local,base/'02_global_descriptor_models',base/'03_conventional_nrtl']:
                checks.append(dict(check=str(folder.relative_to(out))+'_completed_report',passed=(folder/'COMPLETED.json').exists() and (folder/'REPORT.md').exists() and (folder/'index.html').exists()))
            nrtl=json.loads((base/'03_conventional_nrtl/COMPLETED.json').read_text());checks.append(dict(check='conventional_nrtl_17_allowed_systems',passed=nrtl['mixtures']==17,actual=nrtl['mixtures']))
            global_points=pd.read_csv(base/'02_global_descriptor_models/point_predictions.csv');primary=set(roles[roles.role.eq('primary_test')].system);checks.append(dict(check='global_primary_test_excluded',passed=not bool(set(global_points.system)&primary)))
            if args.include_reference:
                run('code11_gpflow_and_gpytorch',"from data_processing.run_abranches_sle_reference import run;run(output_root="+repr(str(base/'04_code11_reference'))+",revision='paper')",code=True)
                manifests=list((base/'04_code11_reference').rglob('run_manifest.json'));done=[json.loads(p.read_text()) for p in manifests if json.loads(p.read_text()).get('status')=='complete'];checks.append(dict(check='code11_three_systems_complete',passed=bool(done) and len(done[-1]['systems'])==3))
        if args.milestone in ['joint','all']:
            base=out/'milestone_2';old=base/'01_original_joint';new=base/'02_identifiability_refinement'
            run('original_joint_model','data_processing/run_option1_joint_gp.py','--output',old,'--draws',args.draws)
            run('joint_identifiability_refinement','data_processing/run_option1_identifiability_refinement.py','--baseline',old,'--output',new,'--draws',args.draws)
            for folder in [old,new]:checks.append(dict(check=str(folder.relative_to(out))+'_complete',passed=(folder/'COMPLETED.json').exists() and (folder/'REPORT.md').exists() and json.loads((folder/'source_preservation.json').read_text())['unchanged']))
            closure=pd.read_csv(new/'equilibrium_closure_diagnostics.csv');checks.append(dict(check='exact_temperature_equilibrium_closure',passed=bool((closure.max_training_branch_equilibrium_closure<1e-9).all() and closure.invalid_training_branch_count.eq(0).all()),maximum=float(closure.max_training_branch_equilibrium_closure.max())))
            profile=pd.read_csv(new/'enthalpy_profile.csv');checks.append(dict(check='enthalpy_profiles_converged',passed=bool(len(profile)==20 and profile.success.all() and profile.invalid_training_branch_count.eq(0).all()),actual=len(profile)))
            # Fresh deterministic MAPs are comparable to the preserved states;
            # Monte Carlo prediction quantiles need not be identical at other B.
            import pickle
            for label,reference,rebuilt in [('original',ROOT/'data/output/20261216/option1_joint_gp',old),('refined',ROOT/'data/output/20261216/option1_identifiability_refinement',new)]:
                names=['B_joint_direct'] if label=='original' else ['D_restored_temperature_joint']
                for name in names:
                    if (reference/name/'model.pkl').exists():
                        with (reference/name/'model.pkl').open('rb') as f:a=pickle.load(f)
                        with (rebuilt/name/'model.pkl').open('rb') as f:b=pickle.load(f)
                        delta=float(np.max(abs(a.map-b.map)));checks.append(dict(check=label+'_fresh_MAP_reproduction',passed=delta<1e-4,maximum_absolute_latent_difference=delta))
        after={p:sha(ROOT/p) for p in before};checks.append(dict(check='all_source_and_benchmark_files_unchanged',passed=before==after));write(out/'source_hashes.json',dict(before=before,after=after))
        if not all(c['passed'] for c in checks):status='failed_checks'
    except Exception as e:
        status='failed';failure=repr(e);(out/'failure.txt').write_text(traceback.format_exc());print('FAILED',failure,flush=True)
    result=dict(status=status,commands=commands,checks=checks,draws=args.draws,primary_test_used=False,reference_requested=args.include_reference,failure=failure,scope='Scientific integration verification in the existing environment; no fresh environment installation, publication readiness or uncertainty-calibration claim')
    write(out/'verification.json',result)
    lines=['# Post-cleanup milestone verification','',f'Status: **{status}**. Fresh uncached fitting; {args.draws} predictive/source draws.','', 'Milestone1: six local models on17 allowed systems, five global models on119 training observations with25 zero-shot validation observations, and three conventional NRTL forms plus direct SLE labels on17 allowed systems. The conventional subset excludes the reserved primary panel. These studies have different fitting/evaluation scopes; their scores are not pooled.','', 'Milestone2: original joint model/control/GE comparison followed by source restoration, exact temperature likelihood, feedback control and20 enthalpy profiles. Pure-property uncertainty is retained.','', 'Execution checks do not certify physical identifiability, calibrated uncertainty, or publishable predictive performance. Optimizer warnings and poor fits are retained in individual reports.','', '| Check | Passed |','| --- | --- |']
    lines += [f"| {c['check']} | {c['passed']} |" for c in checks]
    lines += ['', 'Logs and commands are in verification.json and logs/. No commit or push was performed.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    links=[]
    for p in out.rglob('index.html'):
        if len(p.relative_to(out).parts)<=4:links.append(str(p.relative_to(out)))
    (out/'index.html').write_text('<h1>Milestone verification: '+status+'</h1><p><a href="REPORT.md">Verification report</a></p>'+''.join('<p><a href="'+p+'">'+p+'</a></p>' for p in sorted(links)))
    print('VERIFICATION',status,out,flush=True)
    if status=='passed':subprocess.run([sys.executable,'-B',str(ROOT/'tools/finalize_repository_verification.py'),'--output',str(out)],cwd=ROOT,env=env,check=True)
    if status!='passed':sys.exit(1)
if __name__=='__main__':main()
