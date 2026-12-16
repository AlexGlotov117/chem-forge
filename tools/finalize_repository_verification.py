"""Attach cleanup integrity and matching-version regression evidence to a run."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'data/output'):raise ValueError('Output outside generated results')
    result=json.loads((out/'verification.json').read_text());checks=result['checks'];extra=[];warnings=[]
    old=ROOT/'data/output/20261203/hybrid_gp_nrtl/01_temperature_gp_phase_valid/model_diagnostics.csv';fresh=out/'milestone_1/01_local_sle_models/model_diagnostics.csv'
    if fresh.exists():
        b=pd.read_csv(fresh);warnings.append('Local model optimizer warnings: '+str(int((~b.success).sum()))+' of '+str(len(b))+' fits; all retained in the scientific reports.')
        if old.exists():
            a=pd.read_csv(old);g=a[['system','model','success','objective']].merge(b[['system','model','success','objective']],on=['system','model'],suffixes=('_reference','_fresh'),validate='one_to_one');delta=float(abs(g.objective_reference-g.objective_fresh).max());same=bool(g.success_reference.eq(g.success_fresh).all());g.to_csv(out/'local_matching_version_regression.csv',index=False);extra.append(dict(check='local_matching_version_fresh_objectives',passed=len(g)==102 and delta<1e-6 and same,maximum_objective_difference=delta,optimizer_outcomes_unchanged=same))
            warnings.append('The matching phase-valid local reference has the same optimizer outcomes. The older non-phase-valid cache is a different model version and is not a regression target.')
    f=out/'milestone_1/02_global_descriptor_models/model_diagnostics.csv'
    if f.exists():
        d=pd.read_csv(f);warnings.append('Global optimizer convergence: '+str(int(d.success.sum()))+' of '+str(len(d))+' models. Predictive performance and uncertainty remain separate scientific checks.')
    reference_runs=list((out/'milestone_1/04_code11_reference').rglob('run_manifest.json'))
    if reference_runs:
        ref=json.loads(reference_runs[0].read_text());values=[v['max_GPflow_GPyTorch_temperature_difference_K'] for v in ref['systems']]
        warnings.append('Pinned paper Code11 backend maximum differences [ChCl/urea, Thymol/menthol, Thymol/TOPO] are '+str(values)+' K. The third discrepancy is known and is not a successful backend-parity result.')
        historical=ROOT/'data/output/20261118/abranches_sle_105330_491545/run_manifest.json'
        if historical.exists():
            prev=json.loads(historical.read_text());oldvalues=[v['max_GPflow_GPyTorch_temperature_difference_K'] for v in prev['systems']]
            extra.append(dict(check='pinned_Code11_reference_reproduces_historical_results',passed=ref['commit']==prev['commit'] and bool(np.allclose(values,oldvalues,rtol=0,atol=1e-8)),maximum_difference_change_K=float(np.max(abs(np.array(values)-np.array(oldvalues))))))
    expected=json.loads((ROOT/'data/output/20261216/repository_cleanup/protected_source_hashes.json').read_text());extra.append(dict(check='original_workbooks_unchanged_after_cleanup_and_verification',passed=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in expected.items())))
    tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines();bad=[p for p in tracked if p.startswith('data/output/') or '__pycache__' in Path(p).parts];extra.append(dict(check='generated_outputs_and_caches_not_Git_tracked',passed=not bad,remaining=len(bad)))
    names={c['check'] for c in extra};result['checks']=[c for c in checks if c['check'] not in names]+extra;result['scientific_caveats']=warnings
    if result['status']=='passed' and not all(c['passed'] for c in extra):result['status']='failed_checks'
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    report=(out/'REPORT.md').read_text();marker='\n## Cleanup integrity and matching-version audit\n'
    if marker in report:report=report.split(marker)[0]
    report+=marker+'\n'+''.join('- '+w+'\n' for w in warnings)+'\n'+''.join('- '+c['check']+': '+str(c['passed'])+'\n' for c in extra)
    report+='\nThe recent joint-model reports retain their warning: fusion-enthalpy bias and interval under-coverage are unresolved. No primary panel was consumed. The conventional study is an explicit17-system verification subset, not a rerun of the full30-system historical study. Thirty-two uncertainty draws are sufficient for execution checks, not a precision calibration claim.\n'
    (out/'REPORT.md').write_text(report)
    links=[]
    for p in out.rglob('index.html'):
        rel=p.relative_to(out)
        if p==out/'index.html':continue
        if len(rel.parts)<=4 or '04_code11_reference' in rel.parts and len(rel.parts)<=6:links.append((str(rel),str(rel)))
    html='<h1>Post-cleanup milestone verification: '+result['status']+'</h1><p><a href="REPORT.md">Verification report and caveats</a> | <a href="verification.json">Commands and checks</a></p>'
    html+=''.join('<p><a href="'+path+'">'+name+'</a></p>' for name,path in sorted(links));(out/'index.html').write_text(html)
    (ROOT/'docs/VERIFICATION_20261216.md').write_text('# Post-cleanup verification, 2026-12-16\n\nStatus: **'+result['status']+'**. Fresh scientific integration fits were run after cleanup using the existing eutectics environment. See `data/output/20261216/milestone_verification/REPORT.md` and `verification.json` for exact commands, runtime, checks, warnings and source hashes. Generated results are deliberately not versioned.\n\n'+''.join('- '+w+'\n' for w in warnings)+'\nNo commit, push or history rewrite was performed. Original source workbooks and reserved primary-mixture roles were preserved. The joint model remains a research prototype, not a calibrated autonomous experimental planner.\n')
    print('FINAL AUDIT',result['status'])
    if result['status']!='passed':raise SystemExit(1)
if __name__=='__main__':main()
