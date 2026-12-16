"""Refit uncertain local NRTL excluding observed minima; show stable branches only."""
import argparse,hashlib,json,sys,shutil,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from models.minimum_excluded_nrtl import MinimumExcludedNRTL
from models.uncertain_nrtl_sle import roots,R,TREF,TMIN
from data_processing.run_uncertain_nrtl_study import build,map_curves,CASES
from data_processing.run_mixture_temperature_noise import inputs
from data_processing.run_partner_sharing_study import slug,dump,write_index,HOLDOUT
from data_processing.run_mixture_generalization_assessment import md_table
PRIOR=ROOT/'data/output/20261201/uncertain_nrtl_181058'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup(law,extra_mixture_sd_K=2.,pure_policy='legacy'):
    ctx,assignments,assigned,props,baseline=build(law)
    omitted=[]
    for system,g in ctx['raw'].items():
        if system not in baseline.systems:continue
        for _,row in g[np.isclose(g.T_K,g.T_K.min(),atol=1e-8,rtol=0)].iterrows():
            omitted.append(dict(system=system,source_row=int(row['Source Row']),x1=float(row.x1),T_K=float(row.T_K),reason='Lowest observed mixture temperature; all exact ties excluded'))
    omitted=pd.DataFrame(omitted);keys=set(zip(omitted.system,omitted.source_row))
    f=assigned[~assigned.heldout_system].copy()
    f=f[[ (r.system,int(r.source_row)) not in keys for r in f.itertuples(index=False)]]
    aa=assignments[assignments.mixture.ne(HOLDOUT)].copy()
    aa=aa[[(row.mixture,int(row['Source Row'])) not in keys for _,row in aa.iterrows()]]
    model=MinimumExcludedNRTL(f,aa,props,ctx['metadata'],inputs(ctx),HOLDOUT,law,extra_mixture_sd_K=extra_mixture_sd_K,pure_policy=pure_policy)
    used={(r['system'],int(r['source_row'])) for r in model.rows+model.unknown_rows}
    if used&keys:raise ValueError('Excluded minimum remains in likelihood')
    expected={(s,int(v)) for s,g in ctx['raw'].items() if s in model.systems for v in g['Source Row']}-keys
    if used!=expected:raise ValueError('Non-minimum point coverage changed')
    return ctx,props,model,omitted
def worker(payload):
    root,name,law,*options=payload;settings=options[0] if options else {}
    case=root/name;case.mkdir(exist_ok=True)
    ctx,props,m,omitted=setup(law,settings.get('extra_mixture_sd_K',2.),settings.get('pure_policy','legacy'))
    omitted.to_csv(case/'excluded_minimum_observations.csv',index=False)
    pd.DataFrame(m.rows).to_csv(case/'assigned_likelihood_observations.csv',index=False)
    pd.DataFrame(m.unknown_rows).to_csv(case/'remaining_unassigned_likelihood_observations.csv',index=False)
    if (case/'nrtl_posterior.npz').exists():
        state=np.load(case/'nrtl_posterior.npz')
        if not np.array_equal(state['initial'],m.initial):raise ValueError('Cached fit layout mismatch')
        m.map=state['map'];m.covariance=state['covariance'];m.fit_record=json.loads((case/'fit.json').read_text())
    else:
        old=np.load(Path(settings.get('warm_root',PRIOR))/name/'nrtl_posterior.npz')
        if np.array_equal(old['initial'],m.initial):warm=old['map']
        else:
            warm=m.initial.copy();warm[:2*len(m.systems)]=old['map'][:2*len(m.systems)]
        print('REFIT',law,len(m.rows),'assigned;',len(m.unknown_rows),'unassigned;',len(omitted),'excluded',flush=True)
        m.fit(warm=warm);m.save(case)
    m.polish_if_needed(case)
    m.sample()
    tm,h=m.pure(torch.tensor(m.map,dtype=torch.float64));tm=tm.numpy();h=h.numpy()
    properties=[]
    for key,k in m.key_ids.items():
        for field,value in [('Tm',tm[k]),('Hfus',h[k])]:
            spec=m.property_specs[key][field]
            properties.append(dict(compound=props[key]['component_name'],property=field,MAP_value=float(value),unit='K' if field=='Tm' else 'J/mol',source_value=spec['value'],policy=spec['policy']))
    pd.DataFrame(properties).to_csv(case/'fitted_pure_properties.csv',index=False)
    pars=[];scores=[];crossings=[];curvefolder=case/'curves';curvefolder.mkdir(exist_ok=True)
    for system,j in m.system_ids.items():
        x=np.linspace(0,1,401);branch,closure=map_curves(m,system,x)
        good=np.abs(closure)<1e-7
        d=branch[0]-branch[1];ids=np.flatnonzero((d[:-1]*d[1:]<0)&good[:,:-1].all(axis=0)&good[:,1:].all(axis=0))
        xe=[]
        def difference(v):
            b,_=map_curves(m,system,np.array([v]));return float(b[0,0]-b[1,0])
        for i in ids:
            try:xe.append(float(brentq(difference,x[i],x[i+1],xtol=1e-11)))
            except (ValueError,RuntimeError):pass
        x=np.unique(np.r_[x,xe]);branch,closure=map_curves(m,system,x);good=np.abs(closure)<1e-7
        absent=(branch<=TMIN+1e-6)&(closure<0)
        candidate=np.where(good|absent,branch,np.nan)
        candidate[0,0]=-np.inf;candidate[1,-1]=-np.inf
        stable=np.maximum(candidate[0],candidate[1])
        displayed=np.where(good&(branch>=stable[None,:]-1e-5),branch,np.nan)
        displayed[0,0]=np.nan;displayed[1,-1]=np.nan
        pd.DataFrame(dict(x1=x,full_branch0_K=branch[0],full_branch1_K=branch[1],
            displayed_branch0_K=displayed[0],displayed_branch1_K=displayed[1],stable_liquidus_K=stable,
            branch0_root_valid=good[0],branch1_root_valid=good[1])).to_csv(curvefolder/(slug(system)+'_phase.csv'),index=False)
        for v in xe:
            b,_=map_curves(m,system,np.array([v]));crossings.append(dict(system=system,x1=v,T_K=float(b[0,0])))
        raw=ctx['raw'][system];actual,cl=map_curves(m,system,raw.x1.to_numpy())
        actual=np.where((np.abs(cl)<1e-7)|((actual<=TMIN+1e-6)&(cl<0)),actual,np.nan).max(axis=0)
        keys=set(zip(omitted.system,omitted.source_row))
        mask=np.array([(system,int(v)) in keys for v in raw['Source Row']])
        for group,sel in [('retained_fit_observations',~mask),('excluded_minimum_observations',mask)]:
            err=actual[sel]-raw.T_K.to_numpy()[sel]
            scores.append(dict(system=system,group=group,n_points=int(sel.sum()),n_finite=int(np.isfinite(err).sum()),
                RMSE_K=float(np.sqrt(np.mean(err**2))) if np.isfinite(err).all() else None,max_abs_error_K=float(np.max(np.abs(err))),
                intersection_count=len(xe)))
        c=m.map[2*j:2*j+2];sd=np.sqrt(np.diag(m.covariance)[2*j:2*j+2])
        pk=[m.key_ids[ctx['metadata'][(system,q)]['primary_key']] for q in [0,1]]
        pars.append(dict(system=system,component1=ctx['metadata'][(system,0)]['solid_name'],component2=ctx['metadata'][(system,1)]['solid_name'],
            c12=float(c[0]),c21=float(c[1]),local_SD_c12=float(sd[0]),local_SD_c21=float(sd[1]),alpha_fixed=m.alpha,
            reference_T_K=TREF,energy12_J_mol=float(R*TREF*c[0]) if law=='energy_over_RT' else None,
            energy21_J_mol=float(R*TREF*c[1]) if law=='energy_over_RT' else None,
            Tm1_K=float(tm[pk[0]]),Tm2_K=float(tm[pk[1]]),Hfus1_J_mol=float(h[pk[0]]),Hfus2_J_mol=float(h[pk[1]])))
        t=np.linspace(max(1.,raw.T_K.min()-10),max(tm[pk[0]],tm[pk[1]],raw.T_K.max())+10,201)
        tau=np.asarray(c)[:,None]*(np.ones_like(t) if law=='constant_tau' else TREF/t)[None,:]
        pd.DataFrame(dict(T_K=t,tau12=tau[0],tau21=tau[1],delta_g12_J_mol=R*t*tau[0],delta_g21_J_mol=R*t*tau[1],alpha=m.alpha)).to_csv(curvefolder/(slug(system)+'_parameter_functions.csv'),index=False)
        print('EXPORTED',law,system,flush=True)
    pd.DataFrame(pars).to_csv(case/'binary_parameters.csv',index=False)
    pd.DataFrame(scores).to_csv(case/'fit_and_excluded_point_scores.csv',index=False)
    pd.DataFrame(crossings,columns=['system','x1','T_K']).to_csv(case/'liquidus_intersections.csv',index=False)
    dump(case/'likelihood_audit.json',dict(excluded_rows=len(omitted),retained_assigned=len(m.rows),retained_unknown=len(m.unknown_rows),no_excluded_rows_used=True,all_other_rows_used=True,legacy_holdout_unfitted=HOLDOUT))
    return name
def plots(root,settings=None):
    settings=settings or {}
    ctx,props,_,omitted=setup('constant_tau',settings.get('extra_mixture_sd_K',2.),settings.get('pure_policy','legacy'));folder=root/'phase_diagrams';folder.mkdir(exist_ok=True);links=[];summary=[]
    for system in sorted(set(omitted.system)):
        fig=plt.figure(figsize=(16,13),layout='constrained');grid=fig.add_gridspec(4,2,height_ratios=[3,1.25,1.6,1.6])
        raw=ctx['raw'][system];excluded=omitted[omitted.system.eq(system)]
        for col,(name,law) in enumerate(CASES):
            case=root/name;table=pd.read_csv(case/'curves'/(slug(system)+'_phase.csv'))
            p=pd.read_csv(case/'binary_parameters.csv').set_index('system').loc[system]
            score=pd.read_csv(case/'fit_and_excluded_point_scores.csv');ss=score[score.system.eq(system)]
            summary.extend(dict(r,nrtl_case=law) for r in ss.to_dict('records'))
            ax=fig.add_subplot(grid[0,col])
            keep=~raw['Source Row'].isin(excluded.source_row)
            for c,color in [(0,'tab:orange'),(1,'tab:green')]:
                ax.plot(table.x1,table['displayed_branch'+str(c)+'_K'],color=color,lw=2,label='Component '+str(c+1)+' solid')
            reference=Path(settings.get('warm_root',PRIOR))/name
            previous_path=reference/'curves'/(slug(system)+'_phase.csv')
            if not previous_path.exists():previous_path=reference/'plots'/(slug(system)+'_phase_curve.csv')
            previous=pd.read_csv(previous_path)
            ax.plot(previous.x1,previous.stable_liquidus_K,c='gray',ls=':',lw=1,label='Reference NRTL fit')
            ax.scatter(raw.loc[keep,'x1'],raw.loc[keep,'T_K'],c='black',s=24,zorder=8,label='Retained fitting observations')
            ax.scatter(excluded.x1,excluded.T_K,marker='X',c='red',s=65,zorder=10,label='Excluded observed minimum')
            crossing=pd.read_csv(case/'liquidus_intersections.csv');cg=crossing[crossing.system.eq(system)]
            ax.scatter(cg.x1,cg.T_K,facecolors='none',edgecolors='blue',s=60,zorder=9,label='Fitted intersection')
            retained=ss[ss.group.eq('retained_fit_observations')].iloc[0]
            status=json.loads((case/'fit.json').read_text())['selected_optimizer_success']
            law_title=law+('' if status else ' [OPTIMIZER LIMIT: inspect fit.json]')
            ax.set(title=law_title+'\nRetained-point RMSE = '+str(round(retained.RMSE_K,2))+' K',xlabel='Stored component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=7)
            txt=fig.add_subplot(grid[1,col]);txt.axis('off')
            eq='tau12=c12; tau21=c21' if law=='constant_tau' else 'tau12(T)=c12*400/T; tau21(T)=c21*400/T'
            body=eq+'\n'+f'c12={p.c12:.5g}  (local SD {p.local_SD_c12:.3g});  c21={p.c21:.5g}  (local SD {p.local_SD_c21:.3g})\nalpha=0.3 fixed; Tref=400 K\n'
            if law=='energy_over_RT':body+=f'delta_g12={p.energy12_J_mol:.6g}; delta_g21={p.energy21_J_mol:.6g} J/mol\n'
            body+=f'Tm1={p.Tm1_K:.3f} K; Tm2={p.Tm2_K:.3f} K\nHfus1={p.Hfus1_J_mol:.6g}; Hfus2={p.Hfus2_J_mol:.6g} J/mol'
            txt.text(.01,.97,body,va='top',fontsize=9,family='monospace')
            funcs=pd.read_csv(case/'curves'/(slug(system)+'_parameter_functions.csv'))
            for row,fields,unit in [(2,['tau12','tau21'],'Dimensionless tau'),(3,['delta_g12_J_mol','delta_g21_J_mol'],'Interaction energy difference / (J/mol)')]:
                a=fig.add_subplot(grid[row,col])
                for field,color in zip(fields,['tab:blue','tab:purple']):a.plot(funcs.T_K,funcs[field],color=color,label=field)
                a.set(xlabel='Temperature / K',ylabel=unit);a.grid(alpha=.2);a.legend(fontsize=8)
        fig.suptitle(system+'\nComponent 1: '+str(p.component1)+'; component 2: '+str(p.component2)+'\nOnly dominant liquidus branches shown. Curves are MAP fits; parameter SDs are local Gaussian approximations.',fontsize=12)
        filename=slug(system)+'.png';fig.savefig(folder/filename,dpi=140);plt.close(fig);links.append((system,filename))
    write_index(folder/'index.html','Minimum-excluded NRTL phase diagrams and parameters','Both laws side by side. The observed minima are excluded from fitting and marked in red. Sub-liquidus branch continuations are hidden only in the display. Multiple intersections are retained rather than silently choosing one.',links)
    d=pd.DataFrame(summary);d.to_csv(root/'fit_and_excluded_point_scores.csv',index=False)
    report='# NRTL refits excluding each observed minimum\n\n'
    report+='Thirty previously fitted mixtures are refitted with every observation at their minimum measured temperature removed from every assigned/unassigned mixture likelihood and phase-label factor. All exact ties within 1e-8 K are excluded. Raw data and previous branch assignments are unchanged. The designated legacy holdout remains unfitted. Other historical cross-mixture test roles are not used in this separate local-fit analysis; it must not supply labels to the frozen transfer benchmark.\n\n'
    report+='The source-property policy, shared compound-level latent pure properties, alpha=.3, reported mixture scales plus assumed 2 K SD and separate .1 K nugget are retained. Independent supported pure spreads are priors; SLE-derived properties can be inferred within the original bounds. Missing SD is not invented. Historical property estimates and branch labels may themselves use the full literature dataset, so excluding the minimum likelihood is not a pristine blind holdout experiment.\n\n'
    report+='Only the higher liquidus branch is drawn at each composition, ending the lower branch at the fitted intersections. This is a display mask, not removal of remaining likelihood observations. The full mathematical branch continuations, closure flags, and all intersections remain in CSVs. Multiple intersections or root failures are not silently repaired. Constant-tau: tau_ij=c_ij and delta_g_ij(T)=R*T*c_ij. Constant-energy: tau_ij(T)=c_ij*400 K/T and delta_g_ij=R*400 K*c_ij. G_ij(T)=exp(-alpha*tau_ij(T)). These are liquid interaction-energy differences, not fusion enthalpies. Parameters are specific to the component ordering printed on each figure.\n\n'
    report+='The main phase plots show the MAP curves, not uncertainty bands. The full joint covariance is retained in nrtl_posterior.npz; local parameter SDs appear below each fit. These are Gauss-Newton approximations, not MCMC or validated credible intervals. Shared pure-property posterior values and policies are exported per case. No GP is refitted. Earlier NRTL including-minimum curves are dotted gray contextual comparisons.\n\n'
    report+='[Phase diagrams, fitted constants and parameter-function plots](phase_diagrams/index.html)\n\n'
    report+=md_table(d[['system','nrtl_case','group','n_points','RMSE_K','max_abs_error_K','intersection_count']])+'\n'
    if settings.get('extra_mixture_sd_K',2.)!=2. or settings.get('pure_policy','legacy')!='legacy':
        report=report.replace('reported mixture scales plus assumed 2 K SD and separate .1 K nugget','reported mixture scales plus '+str(settings.get('extra_mixture_sd_K',2.))+' K additional assumed SD and separate .1 K numerical tolerance')
        report+='\n## Source-only comparison settings\n\nAdditional mixture SD = '+str(settings.get('extra_mixture_sd_K',2.))+' K. Pure policy = '+settings.get('pure_policy','legacy')+'. Missing mixture SD has no physical variance assigned and enters with only the approved .1 K numerical tolerance. Reported upper bounds retain the previous conservative SD-proxy interpretation. All minimum exclusions and phase-label factors remain unchanged.\n'
        if settings.get('pure_policy')=='source_only':
            report=report.replace('SLE-derived properties can be inferred within the original bounds','source values without supplied SD are fixed conditionally, including SLE-derived estimates')
            report+='\nUnder source_only, only supplied pure-property spreads create latent prior variables; no free unregularized SLE-derived melting/fusion parameters are introduced. A supplied spread involving derived literature estimates remains a source spread, not an independent calorimetric measurement. A fixed estimated value is conditional, not proven accurate.\n'
    (root/'REPORT.md').write_text(report,encoding='utf-8')
    navigation=[('Phase diagrams and parameter functions','phase_diagrams/index.html'),('Report and assumptions','REPORT.md'),('Scores','fit_and_excluded_point_scores.csv')]
    for name,law in CASES:
        navigation.extend([(name+' fitted NRTL parameters',name+'/binary_parameters.csv'),(name+' fitted pure properties',name+'/fitted_pure_properties.csv'),(name+' excluded observations',name+'/excluded_minimum_observations.csv')])
    write_index(root/'index.html','Minimum-excluded NRTL refits','Stable branches only; excluded minima remain visible in red. Parameter values and temperature functions appear below each fit.',navigation)
    dump(root/'COMPLETED.json',dict(fitted_mixtures=30,nrtl_laws=2,combined_figures=len(links),legacy_holdout_unfitted=HOLDOUT))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--extra-mixture-sd',type=float,default=2.);parser.add_argument('--pure-policy',choices=['legacy','source_only'],default='legacy');parser.add_argument('--warm-root',type=Path,default=PRIOR);args=parser.parse_args()
    settings=dict(extra_mixture_sd_K=args.extra_mixture_sd,pure_policy=args.pure_policy,warm_root=str(args.warm_root.resolve()))
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    files=[ROOT/'data/input'/v for v in ['mixture_literature.xlsx','pure_component_literature.xlsx','pure_component_literature_averaged.xlsx']]
    before={str(p.relative_to(ROOT)):digest(p) for p in files}
    dump(root/'run_manifest.json',dict(exclude_minimum=True,minimum_tie_tolerance_K=1e-8,settings=settings,display='Dominant branches only; retain all full branch data',source_hashes=before,previous_run=str(PRIOR),fitting='Same joint uncertain-pure NRTL as prior, minimum likelihood removed, original five starts plus prior MAP warm start when layout matches'))
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        list(pool.map(worker,[(root,name,law,settings) for name,law in CASES]))
    plots(root,settings)
    after={str(p.relative_to(ROOT)):digest(p) for p in files};dump(root/'source_preservation.json',dict(before=before,after=after,unchanged=before==after))
    for relative in ['models/minimum_excluded_nrtl.py','models/uncertain_nrtl_sle.py','data_processing/refit_nrtl_without_minima.py']:
        p=root/'source_snapshot'/relative;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,p)
    print('COMPLETE',root,flush=True)
if __name__=='__main__':main()
