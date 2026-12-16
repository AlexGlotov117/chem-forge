"""Controlled source-only uncertainty study; preserve all prior output runs."""
import argparse,json,sys,subprocess,hashlib,re,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from data_processing.refit_nrtl_without_minima import setup
from data_processing.run_mixture_temperature_noise import inputs
from data_processing.run_partner_sharing_study import dump
BASE=ROOT/'data/output/20261202/nrtl_without_minimum'
CASES=[('01_remove_extra_mixture_noise','legacy'),('02_source_only_uncertainty','source_only')]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def command(root,case,step,args):
    folder=root/case;folder.mkdir(exist_ok=True)
    print('START',case,step,flush=True)
    record=dict(step=step,command=[sys.executable,'-B','-u',*args],status='running')
    dump(folder/'progress.json',record)
    with (folder/(step+'.log')).open('w',encoding='utf-8') as stream:
        result=subprocess.run(record['command'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    record['status']='complete' if result.returncode==0 else 'failed';record['returncode']=result.returncode
    dump(folder/'progress.json',record)
    if result.returncode:raise RuntimeError(case+' '+step+' failed; see '+str(folder/(step+'.log')))
    print('DONE',case,step,flush=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);inp=out/'inputs';inp.mkdir(exist_ok=True)
    ctx,props,model,omitted=setup('constant_tau')
    noise=inputs(ctx);rows=[]
    source=pd.read_excel(ROOT/'data/input/mixture_literature.xlsx',sheet_name='SLE Temperature')
    def identity(v):
        m=re.search(r'10\.\d{4,9}/[A-Za-z0-9._/()-]+',str(v))
        return m.group(0).rstrip('.,;)').lower() if m else str(v).strip()
    source['source_id']=source['Value Source'].map(identity)
    source['x1']=source['Composition (ordered mole fractions; ; separated)'].map(lambda v:float(str(v).split(';')[0]))
    sourcecounts=source[source['Mixture Name'].isin(model.systems)].groupby('Mixture Name').source_id.nunique()
    sourcecounts.rename('independent_source_count').to_csv(inp/'mixture_source_counts.csv')
    spread=[]
    for (system,x),g in source[source['Mixture Name'].isin(model.systems)].groupby(['Mixture Name','x1']):
        means=g.groupby('source_id').Value.mean()
        if len(means)>1:spread.append(dict(system=system,x1=x,n_sources=len(means),between_source_T_SD_K=float(means.std(ddof=1))))
    pd.DataFrame(spread,columns=['system','x1','n_sources','between_source_T_SD_K']).to_csv(inp/'matched_composition_source_spreads.csv',index=False)
    if spread:raise ValueError('Independent source overlaps found: review matching/covariance before combining spread with reported scales.')
    for row in model.rows:
        n=dict(noise[(row['system'],int(row['source_row']))]);reported=n['reported_model_sd_K'] or 0.
        n.update(additional_assumed_SD_K=0.,physical_source_SD_K=n['reported_model_sd_K'],
            numerical_tolerance_K=.1,source_only_fitting_scale_K=float(np.sqrt(reported**2+.01)),
            old_fitting_scale_K=float(np.sqrt(reported**2+4.+.01)),
            source_only_vs_old_relative_weight=float((reported**2+4.+.01)/(reported**2+.01)),
            no_uncertainty_policy='No physical variance assigned; .1 K numerical tolerance only' if n['reported_model_sd_K'] is None else 'Retain reported scale proxy; no extra 2 K',
            between_source_variance_available=False)
        rows.append(n)
    pd.DataFrame(rows).to_csv(inp/'retained_mixture_uncertainty_policy.csv',index=False)
    pd.DataFrame(props.values()).to_csv(inp/'supplied_pure_properties.csv',index=False)
    omitted.to_csv(inp/'unchanged_excluded_minima.csv',index=False)
    before={str(p.relative_to(ROOT)):digest(p) for p in [BASE/'01_constant_tau/nrtl_posterior.npz',BASE/'02_constant_energy/nrtl_posterior.npz',
        ROOT/'data/output/20261202/nrtl_discrete_activity_coefficients/activity_coefficients_at_observed_T.csv',
        ROOT/'data/output/20261202/local_and_global_activity_gps_pure_anchors/all_gp_curves.csv',
        ROOT/'data/input/mixture_literature.xlsx',ROOT/'data/input/pure_component_literature.xlsx',ROOT/'data/input/pure_component_literature_averaged.xlsx']}
    protocol=dict(cases=CASES,baseline=str(BASE),extra_mixture_SD_K=0.,numerical_temperature_tolerance_K=.1,
        missing_mixture_uncertainty='User explicitly selected numerical tolerance only; no physical variance assigned',
        reported_uncertainty='Retain earlier u(T)<1K -> conservative Gaussian SD proxy 1K; not a reported standard deviation',
        source_spread='Only one independent literature source per currently modeled mixture; no matched-composition inter-source spread can be estimated',
        pure_policy_legacy='Retain earlier free inference for explicitly SLE-derived pure estimates, to isolate removal of 2K noise',
        pure_policy_source_only='Only supplied source spreads create uncertain pure variables; single/no-SD source values stay conditionally fixed, including derived estimates',
        minima='Same 30 minimum observations excluded; same 253 branch-assigned fitting points',
        GP='Repeat both separate and global GP stages with pure gamma=1 anchors and the same count fingerprints, covariance treatment and priors',
        interpretation='Exploratory local-fit comparison, no new holdout selection or blind generalization claim',
        preserved_source_hashes=before)
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Protocol changed; use a new output directory')
    dump(out/'protocol.json',protocol)
    def fit(item):
        case,policy=item
        command(out,case,'nrtl_fit',['data_processing/refit_nrtl_without_minima.py','--extra-mixture-sd','0','--pure-policy',policy,
            '--warm-root',str(BASE),'--output',str(out/case/'nrtl')])
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fit,CASES))
    for case,policy in CASES:
        folder=out/case
        command(out,case,'gamma_export',['data_processing/plot_discrete_nrtl_activity_coefficients.py','--fit-root',str(folder/'nrtl'),
            '--extra-mixture-sd','0','--pure-policy',policy,'--output',str(folder/'gamma')])
        command(out,case,'gp_fit',['data_processing/fit_local_and_global_activity_gps.py','--pure-anchors','--source',str(folder/'gamma'),'--output',str(folder/'gp')])
        command(out,case,'gamma_partner_plots',['data_processing/plot_activity_across_partners.py','--source',str(folder/'gamma'),'--output',str(folder/'gamma_across_partners')])
        command(out,case,'agreement_ranking',['data_processing/rank_activity_coefficient_agreement.py','--source',str(folder/'gamma'),'--output',str(folder/'agreement_ranking')])
    command(out,'summary','comparison_report',['data_processing/report_source_uncertainty_comparison.py','--output',str(out)])
    after={f:digest(ROOT/f) for f in before}
    dump(out/'source_preservation.json',dict(before=before,after=after,unchanged=before==after))
    if before!=after:raise ValueError('Preserved source artifact changed')
    snapshot=out/'source_snapshot'
    for f in ['models/uncertain_nrtl_sle.py','models/minimum_excluded_nrtl.py','data_processing/refit_nrtl_without_minima.py',
        'data_processing/plot_discrete_nrtl_activity_coefficients.py','data_processing/fit_local_and_global_activity_gps.py',
        'data_processing/run_source_only_uncertainty_study.py','data_processing/report_source_uncertainty_comparison.py']:
        p=snapshot/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,p)
    dump(out/'COMPLETED.json',dict(cases=2,NRTL_fits=4,local_GPs=360,global_GPs=6,source_data_and_previous_runs_unchanged=True))
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
