"""Four methods, fixed inputs versus matched source-perturbation refits."""
import argparse,hashlib,json,multiprocessing,shutil,subprocess,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from models.nrtl_source_refits import METHODS,R,fit,gamma,direct_gamma,quantiles,phase_ensemble,interactions
from data_processing.run_partner_sharing_study import slug,dump,HOLDOUT
SOURCE=ROOT/'data/benchmarks/nrtl_v1'
UNCERTAINTY=ROOT/'data/benchmarks/nrtl_v1/inputs/retained_mixture_uncertainty_policy.csv'

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def source_draw(mean,sd,n,rng):
    if not np.isfinite(sd) or sd<=0:return np.full(n,mean)
    scale=np.sqrt(np.log1p((sd/mean)**2));z=rng.normal(size=n//2);z=np.r_[z,-z]
    return np.exp(np.log(mean)-.5*scale*scale+scale*z)

def parameter_rows(system,method,case,values,names):
    rows=[]
    for draw,p in enumerate(values):
        row=dict(system=system,method=method,case=case,draw_id=draw-1,component1=names[0],component2=names[1],alpha=float(p[6]) if len(p)==7 else .3)
        if len(p)==7:row.update(zip(['a12','b12','c12_poly','a21','b21','c21_poly'],p[:6]))
        else:row.update(c12=p[0],c21=p[1])
        rows.append(row)
    return rows

def worker(payload):
    out,system,frame,pure,temperature_draws,tm_draws,h_draws,old_params,n_draws=payload
    out=Path(out);folder=out/'mixtures'/slug(system);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETED.json').exists() and json.loads((folder/'COMPLETED.json').read_text()).get('numerical_revision')=='practical_v2':return system
    frame=pd.DataFrame(frame);x=frame.x1.to_numpy();own=frame.x_i.to_numpy();comp=frame.component_index.to_numpy(int);obs=frame.T_K.to_numpy();nobs=len(frame)
    tm=np.array([p['Tm_K'] for p in pure]);h=np.array([p['Hfus_J_per_mol'] for p in pure]);names=[p['component_name'] for p in pure]
    labels=direct_gamma(own,obs,tm[comp],h[comp]);sample_labels=direct_gamma(own[None,:],temperature_draws,tm_draws[:,comp],h_draws[:,comp])
    xx=np.unique(np.r_[np.linspace(0,1,201),x]);lookup=np.searchsorted(xx,x)
    gammas=[];phases=[];scores=[];pars=[];diagnostics=[];functions=[];central={}
    for method in METHODS:
        stamp=folder/(method+'_fits.npz');recordpath=folder/(method+'_fit_records.json')
        if stamp.exists():
            state=np.load(stamp);best=state['central'];draw_parameters=state['draw_parameters'];records=json.loads(recordpath.read_text());base_record=records['central'];draw_records=records['draws']
        else:
            if method!='quadratic_energy_7p':starts=[np.array(z) for z in [(0,0),(-2,-2),(-4,1),(1,-4),(2,2)]]
            else:
                tau=central['constant_tau'];energy=central['constant_energy']
                starts=[np.array(old_params),np.array([0.,R*1e3*tau[0],0.,0.,R*1e3*tau[1],0.,.3]),np.array([R*400*energy[0],0.,0.,R*400*energy[1],0.,0.,.3])]
            best,base_record=fit(method,x,obs,comp,labels,starts)
            draw_parameters=[];draw_records=[]
            for draw in range(n_draws):
                p,record=fit(method,x,temperature_draws[draw],comp,sample_labels[draw],[best])
                draw_parameters.append(p);draw_records.append(record)
                if (draw+1)%32==0:print('REFITS',system,method,draw+1,'/',n_draws,flush=True)
            draw_parameters=np.array(draw_parameters)
            np.savez_compressed(stamp,central=best,draw_parameters=draw_parameters,temperature_draws=temperature_draws,tm_draws=tm_draws,h_draws=h_draws,source_row=frame.source_row.to_numpy())
            dump(recordpath,dict(central=base_record,draws=draw_records,numerical_revision='practical_v2'))
            records=dict(numerical_revision='practical_v2')
        if stamp.exists() and records.get('numerical_revision')!='practical_v2':
            strict=folder/'initial_strict_optimizer';strict.mkdir(exist_ok=True)
            for path in [stamp,recordpath]:
                if not (strict/path.name).exists():shutil.copy2(path,strict/path.name)
            best,base_record=fit(method,x,obs,comp,labels,[best])
            updated=[];updated_records=[]
            for draw in range(n_draws):
                pp,rr=fit(method,x,temperature_draws[draw],comp,sample_labels[draw],[draw_parameters[draw]])
                updated.append(pp);updated_records.append(rr)
            draw_parameters=np.asarray(updated);draw_records=updated_records
            np.savez_compressed(stamp,central=best,draw_parameters=draw_parameters,temperature_draws=temperature_draws,tm_draws=tm_draws,h_draws=h_draws,source_row=frame.source_row.to_numpy())
            dump(recordpath,dict(central=base_record,draws=draw_records,numerical_revision='practical_v2',refined_from_strict_cache=True))
        central[method]=best;valid=np.array([r['success'] for r in draw_records],bool)
        gcentral=gamma(best,x,obs,comp,method)
        gdraw=gamma(draw_parameters[:,None,:],x[None,:],temperature_draws,comp[None,:],method)
        # Retain fixed-query evaluations separately to distinguish this budget from
        # the main evaluations at the same uncertain T used during each refit.
        gfixed=gamma(draw_parameters[:,None,:],x[None,:],obs[None,:],comp[None,:],method)
        gq,gfrac=quantiles(np.where(gdraw>0,gdraw,np.nan),valid);gfq,gffrac=quantiles(np.where(gfixed>0,gfixed,np.nan),valid)
        nominal_phase=phase_ensemble(best,method,xx,tm[None,:],h[None,:],obs)
        sample_phase=phase_ensemble(draw_parameters,method,xx,tm_draws,h_draws,obs,central_branches=nominal_phase['branch'][0])
        values=sample_phase['stable'];q,frac=quantiles(values,valid)
        multi=(sample_phase['root_count']>1).any(axis=1)
        np.savez_compressed(folder/(method+'_phase_draws.npz'),x1=xx,stable_K=values,branches_K=sample_phase['branch'],root_counts=sample_phase['root_count'],undersaturated_no_root=sample_phase['absent'],root_slopes=sample_phase['slopes'],optimizer_success=valid)
        for case in ['fixed_inputs','source_uncertainty']:
            for i,row in enumerate(frame.itertuples(index=False)):
                base=dict(system=system,source_row=int(row.source_row),component_index=int(row.component_index),compound=row.solid_name,partner=row.partner_name,own_x=float(row.x_i),x1=float(row.x1),observed_T_K=float(row.T_K),case=case,method=method,gamma_central=float(gcentral[i]))
                if case=='fixed_inputs':base.update(gamma_median=gcentral[i],gamma_lower_95=gcentral[i],gamma_upper_95=gcentral[i],finite_draw_fraction=float(np.isfinite(gcentral[i])))
                else:base.update(gamma_median=gq[1,i],gamma_lower_95=gq[0,i],gamma_upper_95=gq[2,i],finite_draw_fraction=gfrac[i],fixed_query_gamma_median=gfq[1,i],fixed_query_gamma_lower_95=gfq[0,i],fixed_query_gamma_upper_95=gfq[2,i],fixed_query_finite_fraction=gffrac[i])
                gammas.append(base)
            for i,v in enumerate(xx):
                p=dict(system=system,case=case,method=method,x1=v,central_K=nominal_phase['stable'][0,i],displayed_branch0_K=nominal_phase['displayed'][0,0,i],displayed_branch1_K=nominal_phase['displayed'][0,1,i])
                if case=='fixed_inputs':p.update(median_K=p['central_K'],lower_95_K=p['central_K'],upper_95_K=p['central_K'],finite_draw_fraction=float(np.isfinite(p['central_K'])),multi_root_fraction=float((nominal_phase['root_count'][0,:,i]>1).any()))
                else:p.update(median_K=q[1,i],lower_95_K=q[0,i],upper_95_K=q[2,i],finite_draw_fraction=frac[i],multi_root_fraction=multi[:,i].mean())
                phases.append(p)
            pred=nominal_phase['stable'][0,lookup];nfinite=int(np.isfinite(pred).sum())
            err=values[:,lookup]-temperature_draws;complete=valid&np.isfinite(err).all(axis=1)
            draw_rmse=np.sqrt(np.mean(err**2,axis=1));dq,_=quantiles(draw_rmse,complete)
            med=pred if case=='fixed_inputs' else q[1,lookup]
            scores.append(dict(system=system,case=case,method=method,n_points=nobs,n_finite=nfinite,
                central_RMSE_K=float(np.sqrt(np.mean((pred-obs)**2))) if nfinite==nobs else np.nan,
                median_curve_RMSE_K=float(np.sqrt(np.mean((med-obs)**2))) if np.isfinite(med).all() else np.nan,
                draw_RMSE_median_K=float(dq[1]) if case=='source_uncertainty' else np.nan,
                draw_RMSE_lower_95_K=float(dq[0]) if case=='source_uncertainty' else np.nan,
                draw_RMSE_upper_95_K=float(dq[2]) if case=='source_uncertainty' else np.nan,
                complete_draw_fraction=float(complete.mean()) if case=='source_uncertainty' else float(nfinite==nobs),
                optimizer_success_fraction=float(valid.mean()) if case=='source_uncertainty' else float(base_record['success'])))
            vals=[best] if case=='fixed_inputs' else np.vstack([best,draw_parameters])
            pars.extend(parameter_rows(system,method,case,vals,names))
            entries=[(-1,base_record,nominal_phase,0)] if case=='fixed_inputs' else [(-1,base_record,nominal_phase,0)]+[(i,r,sample_phase,i) for i,r in enumerate(draw_records)]
            for draw,record,ph,j in entries:
                diagnostics.append(dict(system=system,method=method,case=case,draw_id=draw,**{k:v for k,v in record.items() if k!='attempts'},
                    root_failure_fraction=float((~np.isfinite(ph['stable'][j])).mean()),multi_root_fraction=float((ph['root_count'][j]>1).any(axis=0).mean()),
                    positive_root_slope_fraction=float(np.mean(ph['slopes'][j][np.isfinite(ph['slopes'][j])]>=0))))
            temp=np.linspace(max(1.,min(obs.min(),tm.min())-10),max(obs.max(),tm.max())+10,121)
            cvals=interactions(best,temp,method);svals=interactions(draw_parameters[:,None,:],temp[None,:],method)
            tauc=[np.broadcast_to(cvals[k],temp.shape) for k in [0,1]];taus=[np.broadcast_to(svals[k],(n_draws,len(temp))) for k in [0,1]]
            fields={'tau12':(tauc[0],taus[0]),'tau21':(tauc[1],taus[1]),'delta_g12_J_mol':(R*temp*tauc[0],R*temp[None,:]*taus[0]),'delta_g21_J_mol':(R*temp*tauc[1],R*temp[None,:]*taus[1])}
            frows=[dict(system=system,method=method,case=case,T_K=t) for t in temp]
            for field,(cv,sv) in fields.items():
                qq,_=quantiles(sv,valid)
                for i in range(len(temp)):
                    frows[i].update({field+'_central':cv[i],field+'_median':cv[i] if case=='fixed_inputs' else qq[1,i],field+'_lower_95':cv[i] if case=='fixed_inputs' else qq[0,i],field+'_upper_95':cv[i] if case=='fixed_inputs' else qq[2,i]})
            functions.extend(frows)
        print('METHOD COMPLETE',system,method,'successful refits',int(valid.sum()),'/',n_draws,flush=True)
    dq,df=quantiles(np.where(sample_labels>0,sample_labels,np.nan))
    for case in ['fixed_inputs','source_uncertainty']:
        for i,row in enumerate(frame.itertuples(index=False)):
            base=dict(system=system,source_row=int(row.source_row),component_index=int(row.component_index),compound=row.solid_name,partner=row.partner_name,own_x=float(row.x_i),x1=float(row.x1),observed_T_K=float(row.T_K),case=case,method='direct_sle',gamma_central=labels[i])
            if case=='fixed_inputs':base.update(gamma_median=labels[i],gamma_lower_95=labels[i],gamma_upper_95=labels[i],finite_draw_fraction=float(np.isfinite(labels[i])))
            else:base.update(gamma_median=dq[1,i],gamma_lower_95=dq[0,i],gamma_upper_95=dq[2,i],finite_draw_fraction=df[i])
            gammas.append(base)
    np.savez_compressed(folder/'direct_gamma_draws.npz',gamma=sample_labels,source_row=frame.source_row.to_numpy())
    for filename,rows in [('gamma_points.csv',gammas),('phase_curves.csv',phases),('scores.csv',scores),('parameters.csv',pars),('fit_diagnostics.csv',diagnostics),('parameter_functions.csv',functions)]:pd.DataFrame(rows).to_csv(folder/filename,index=False)
    dump(folder/'COMPLETED.json',dict(system=system,methods=3,draws=n_draws,source_uncertainty_only=True,numerical_revision='practical_v2'))
    print('MIXTURE COMPLETE',system,flush=True);return system

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--draws',type=int,default=128);parser.add_argument('--workers',type=int,default=3);parser.add_argument('--systems',nargs='+',help='Optional explicit subset for verification; default preserves all original systems');args=parser.parse_args()
    if args.draws<32 or args.draws%2:raise ValueError('Use an even draw count of at least 32')
    out=args.output.resolve()
    if ROOT not in out.parents:raise ValueError('All output must remain inside Eutectics')
    out.mkdir(parents=True,exist_ok=True);inp=out/'inputs';inp.mkdir(exist_ok=True)
    frame=pd.read_csv(SOURCE/'inputs/retained_observations.csv');props=pd.read_csv(SOURCE/'inputs/fixed_pure_properties.csv');omitted=pd.read_csv(SOURCE/'inputs/excluded_minima.csv')
    if args.systems:
        if not set(args.systems)<=set(frame.system):raise ValueError('Unknown verification system')
        frame=frame[frame.system.isin(args.systems)].copy();omitted=omitted[omitted.system.isin(args.systems)].copy()
    noise=pd.read_csv(UNCERTAINTY);noise['physical_sd_K']=noise.reported_model_sd_K.fillna(0.)
    frame.to_csv(inp/'retained_observations.csv',index=False);props.to_csv(inp/'pure_properties.csv',index=False);omitted.to_csv(inp/'excluded_minima.csv',index=False);noise.to_csv(inp/'mixture_uncertainty.csv',index=False)
    old=pd.read_csv(SOURCE/'binary_parameters.csv').set_index('system')
    protected=[SOURCE/'inputs/retained_observations.csv',SOURCE/'binary_parameters.csv',UNCERTAINTY,ROOT/'reference/ACAL/Code/lib/thermoAux.py']+[ROOT/'data/input'/s for s in ['mixture_literature.xlsx','pure_component_literature.xlsx','pure_component_literature_averaged.xlsx']]
    protected.extend(sorted((SOURCE/'mixtures').glob('*/fit.json')))
    before={str(p.relative_to(ROOT)):digest(p) for p in protected}
    protocol=dict(numerical_revision='practical_v2',draws=args.draws,seed=20261203,methods=['direct_sle']+METHODS,
        optimizer='scipy.optimize.least_squares, bounded TRF, raw gamma residuals, x_scale=jac; max_nfev=1000; ftol=1e-6,xtol=1e-7,gtol=1e-6; earlier strict results retained as starting caches and archived',
        central_starts='Two-parameter laws: five prescribed starts. Quadratic seven-parameter: original Code11 fit and embeddings of both best two-parameter fits. Lowest SSE retained, with convergence reported.',
        perturbation_starts='Each independent input draw warm-started at the central fit; conditional on the followed optimizer mode',
        seven_parameter_name='Temperature-dependent NRTL with quadratic interaction energies (six energy coefficients plus fitted alpha)',
        parameter_bounds='Two reference taus +/-10; six Code11 energy coefficients +/-1e6; alpha7 in [0.1,0.6]; alpha2 fixed .3',
        objective='Unweighted sum of squared raw-gamma residuals for all methods and cases; not uncertainty-weighted fitting',
        fixed_inputs='Supplied central pure properties and measured mixture temperatures, no variance propagated',
        uncertain_inputs='Source-supported pure Tm/Hfus spreads and reported mixture-T scales only; missing physical uncertainty stays unassigned and is not sampled',
        direct_uncertainty='Both pure-property spread and reported mixture temperature uncertainty are propagated, unlike earlier fixed-T gamma plots',
        source_draws='Positive mean-preserving lognormal pure Tm/Hfus; Gaussian mixture T. Antithetic independent standard-normal coordinates. Same compound draw across mixtures; same observation T draw across methods, fitting and evaluation. No independent repeat query noise.',
        missing_covariance='Pure Tm/Hfus independent; observation T errors independent between rows/sources because covariance unavailable; no modeled source-wide systematic offsets',
        reported_scale_approximation='Retain u(T)<1K -> Gaussian SD=1K conservative proxy; numeric unspecified coverage treated as SD. No extra 2K and no .1K numerical tolerance sampled.',
        uncertainty_interpretation='2.5--97.5 percentiles of repeated optimized source perturbations; not parameter posterior, MCMC, VI, model discrepancy or calibrated predictive intervals',
        minimum_valid_fraction=.9,root_domain_K=[1.,5000.],
        roots='Sign-change root scanning; central branch continued from own pure endpoint. Perturbed roots selected nearest central branch; all root counts and failures retained. Tangential roots may be missed by scanning.',
        evaluation='Same 253 branch-assigned retained points and 30 excluded minima; prior branch assignments unchanged; designated legacy heldout remains unfitted. Dense in-sample local fits, not held-out-mixture evaluation.',
        scores='Central and median-curve RMSE against original observed T. Draw RMSE against that same perturbed dataset; no invalid draw receives zero error.',
        prior_code11='Original seven-parameter NRTL fit remains preserved; its parameters are starting values, not claimed identical results under the new optimizer',
        source_hashes=before)
    if args.systems:
        protocol['explicit_verification_subset']=list(args.systems)
        protocol['evaluation']=f'Explicit verification subset: {len(args.systems)} systems, {len(frame)} retained observations, {len(omitted)} excluded minima; historical branch assignments unchanged; reserved primary systems excluded by the milestone wrapper. Descriptive dense local fits, not chemical-system generalization.'
    if (out/'protocol.json').exists():
        prior=json.loads((out/'protocol.json').read_text())
        ignore={'optimizer','numerical_revision'}
        if {k:v for k,v in prior.items() if k not in ignore}!={k:v for k,v in protocol.items() if k not in ignore}:raise ValueError('Scientific protocol differs; choose a new output folder')
    dump(out/'protocol.json',protocol)
    rng=np.random.default_rng(20261203);pdrows=[];pure_draws={}
    for p in props.sort_values('primary_key').to_dict('records'):
        tm=source_draw(p['Tm_K'],p['Tm_std_K'],args.draws,rng);h=source_draw(p['Hfus_J_per_mol'],p['Hfus_std_J_per_mol'],args.draws,rng);pure_draws[p['primary_key']]=(tm,h)
        for i in range(args.draws):pdrows.append(dict(primary_key=p['primary_key'],compound=p['component_name'],draw_id=i,Tm_K=tm[i],Hfus_J_per_mol=h[i]))
    pd.DataFrame(pdrows).to_csv(inp/'shared_pure_property_draws.csv',index=False)
    frame=frame.sort_values(['system','source_row']).reset_index(drop=True);scales=noise.set_index(['system','source_row']).physical_sd_K
    normal=rng.normal(size=(args.draws//2,len(frame)));normal=np.vstack([normal,-normal])
    sd=np.array([scales.loc[(row.system,row.source_row)] for row in frame.itertuples()]);tdraws=frame.T_K.to_numpy()[None,:]+normal*sd[None,:]
    np.savez_compressed(inp/'shared_mixture_temperature_draws.npz',T_K=tdraws,system=frame.system.to_numpy(str),source_row=frame.source_row.to_numpy(),physical_sd_K=sd)
    payloads=[];propmap=props.set_index('primary_key').to_dict('index')
    for system,g in frame.groupby('system',sort=True):
        pure=[propmap[g[g.component_index.eq(c)].primary_key.iloc[0]] for c in [0,1]]
        keys=[g[g.component_index.eq(c)].primary_key.iloc[0] for c in [0,1]]
        tm=np.column_stack([pure_draws[k][0] for k in keys]);h=np.column_stack([pure_draws[k][1] for k in keys])
        pars=old.loc[system,['a12','b12','c12','a21','b21','c21','alpha']].to_numpy(float)
        payloads.append((str(out),system,g.to_dict('records'),pure,tdraws[:,g.index],tm,h,pars,args.draws))
    done=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(worker,p) for p in payloads]):
            done.append(future.result());dump(out/'progress.json',dict(completed_mixtures=len(done),total_mixtures=len(payloads),latest=done[-1]))
    for name in ['gamma_points.csv','phase_curves.csv','scores.csv','parameters.csv','fit_diagnostics.csv','parameter_functions.csv']:
        pd.concat([pd.read_csv(out/'mixtures'/slug(p[1])/name) for p in payloads],ignore_index=True).to_csv(out/name,index=False)
    after={str(p.relative_to(ROOT)):digest(p) for p in protected};dump(out/'source_preservation.json',dict(before=before,after=after,unchanged=before==after))
    if before!=after:raise ValueError('Protected input or prior result changed')
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for p in [Path(__file__),ROOT/'models/nrtl_source_refits.py',ROOT/'data_processing/plot_four_method_uncertainty_comparison.py']:
        if p.exists():shutil.copy2(p,snapshot/p.name)
    print('ALL FITS COMPLETE; CREATING REPORT',flush=True)
    subprocess.run([sys.executable,'-B','-u',str(ROOT/'data_processing/plot_four_method_uncertainty_comparison.py'),'--output',str(out)],cwd=ROOT,check=True)
    dump(out/'COMPLETED.json',dict(mixtures=len(done),retained_points=len(frame),excluded_minima=len(omitted),methods=4,NRTL_central_fits=3*len(done),NRTL_source_perturbation_refits=3*len(done)*args.draws,draws=args.draws,protected_inputs_unchanged=True))
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
