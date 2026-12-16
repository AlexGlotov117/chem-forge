"""Uncertain direct-SLE NRTL against retained temperature-GP benchmarks."""
import argparse,hashlib,json,shutil,sys,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.uncertain_nrtl_sle import UncertainNRTL,roots,log_gamma_own,R,TREF,TMIN,TMAX
from data_processing.run_partner_sharing_study import context,slug,dump,write_index,HOLDOUT,reference_curve
from data_processing.run_component_expert_study import prepare
from data_processing.repeat_step1_with_pure_temperatures import endpoint_policy
from data_processing.run_mixture_temperature_noise import inputs
GP=ROOT/'data/output/20261201/mixture_temperature_noise_170619'
STRUCT=ROOT/'data/output/20261201/structural_shape_174626'
CASES=[('01_constant_tau','constant_tau'),('02_constant_energy','energy_over_RT')]

def build(law):
    torch.set_num_threads(1);ctx=context(2)
    assignments,assigned,props=prepare(ctx);props=endpoint_policy(ctx,assigned,props)
    model=UncertainNRTL(assigned[~assigned.heldout_system],assignments,props,ctx['metadata'],inputs(ctx),HOLDOUT,law)
    return ctx,assignments,assigned,props,model

def run_case(payload):
    root,name,law=payload
    ctx,assignments,assigned,props,model=build(law)
    case=root/name;case.mkdir(exist_ok=True)
    if (case/'nrtl_posterior.npz').exists():
        state=np.load(case/'nrtl_posterior.npz')
        if not np.array_equal(state['initial'],model.initial):raise ValueError('Checkpoint configuration differs')
        model.map=state['map'];model.covariance=state['covariance']
        model.fit_record=json.loads((case/'fit.json').read_text())
        if model.fit_record.get('likelihood_version')!='stable_saturation_v2':
            warm=model.map.copy()
            if law=='energy_over_RT':
                other=root/'01_constant_tau/nrtl_posterior.npz'
                if other.exists():
                    warm=np.load(other)['map'].copy()
                    for system,j in model.system_ids.items():
                        median=float(model.training[model.training.system.eq(system)].T_K.median())
                        warm[2*j:2*j+2]*=median/TREF
            model.fit(warm=warm);model.save(case)
        print('REUSED/REFINED NRTL',law,flush=True)
    else:
        print('FIT NRTL',law,'parameters',len(model.initial),flush=True)
        model.fit();model.save(case)
    print('NRTL FIT COMPLETE',law,model.fit_record['objective'],model.fit_record['selected_optimizer_success'],flush=True)
    pd.DataFrame(model.rows).to_csv(case/'assigned_likelihood_observations.csv',index=False)
    pd.DataFrame(model.unknown_rows).to_csv(case/'unassigned_minimum_likelihood_observations.csv',index=False)
    report(case,ctx,assigned,props,model)
    return name

def map_curves(model,system,x):
    requests=[(system,c,float(v) if c==0 else float(1-v)) for c in [0,1] for v in x]
    with torch.no_grad():
        t,f=model.evaluate(torch.tensor(model.map,dtype=torch.float64),model.pack(requests),True)
    return t.numpy().reshape(2,len(x)),f.numpy().reshape(2,len(x))

def refs(system):
    stem=slug(system)
    gp=pd.read_csv(GP/'02_ideal_mean/02_reported_plus_2K_SD/descriptor/plots'/(stem+'_phase_curve.csv'))
    constant=pd.read_csv(GP/'01_soft_monotonicity/02_reported_plus_2K_SD/descriptor/plots'/(stem+'_phase_curve.csv'))
    shape=pd.read_csv(STRUCT/'01_ideal_guidance/descriptor/plots'/(stem+'_phase_curve.csv'))
    return gp,constant,shape

def plot_phase(ctx,system,table,case,gp,constant,shape,teacher,path,law):
    fig,(ax,res)=plt.subplots(2,1,figsize=(11,8),layout='constrained',sharex=True,gridspec_kw=dict(height_ratios=[3,1]))
    ax.plot(teacher.x1,teacher.stable_liquidus_K,'k:',label='Code 11 sparse reference',lw=1.3)
    ax.plot(gp.x1,gp.stable_liquidus_K,c='tab:blue',ls='--',label='GP T: ideal mean, descriptor, +2 K SD')
    ax.plot(constant.x1,constant.stable_liquidus_K,c='gray',ls=':',label='GP T: constant mean, descriptor, +2 K SD')
    ax.plot(shape.x1,shape.stable_liquidus_K,c='tab:purple',ls='-.',label='Structural shape expert: ideal guidance')
    raw=ctx['raw'][system]
    if system!=HOLDOUT:
        ax.fill_between(table.x1,table.stable_lower_95_K,table.stable_upper_95_K,color='tab:red',alpha=.15,label='Unvalidated local Gaussian sensitivity envelope')
        ax.plot(table.x1,table.stable_liquidus_K,c='tab:red',lw=2,label='NRTL MAP stable liquidus')
        for c,color in [(0,'tab:orange'),(1,'tab:green')]:
            ax.plot(table.x1,table['branch_'+str(c)+'_K'],c=color,lw=1.2,label=ctx['metadata'][(system,c)]['solid_name']+' NRTL branch')
        res.scatter(raw.x1,np.interp(raw.x1,table.x1,table.stable_liquidus_K)-raw.T_K,c='tab:red',s=20,label='NRTL')
    ax.scatter(raw.x1,raw.T_K,c='black',s=24,zorder=8,label='Observed SLE')
    for label,curve,color in [('GP T ideal',gp,'tab:blue'),('GP T constant',constant,'gray'),('Structural',shape,'tab:purple')]:
        res.scatter(raw.x1,np.interp(raw.x1,curve.x1,curve.stable_liquidus_K)-raw.T_K,c=color,s=15,label=label)
    res.axhline(0,c='black',lw=.8);res.set(xlabel='Stored component-1 mole fraction x1',ylabel='Prediction - observed / K')
    notice='Held-out mixture: NRTL intentionally unfitted' if system==HOLDOUT else 'Dense mixture-specific fit; in-sample diagnostic'
    flags=[ctx['flags'][(system,c)] for c in [0,1]]
    if any(f['code11_optimizer_warning'] for f in flags):notice+='; Code 11 optimizer warning'
    if any(f['numerically_fragile_reference'] for f in flags):notice+='; ill-conditioned Code 11'
    ax.set(title=system+'\nNRTL '+law+', alpha=.3; '+notice+'\nShading is local parameter sensitivity, not a validated posterior credible interval.',ylabel='Temperature / K')
    ax.legend(fontsize=6.5);res.legend(fontsize=6)
    for a in [ax,res]:a.grid(alpha=.2);a.set_xlim(0,1)
    fig.savefig(path,dpi=125);plt.close(fig)

def plot_gap(ctx,system,table,gp,shape,path,law):
    raw=ctx['raw'][system];x=table.x1.to_numpy()
    curves=[np.interp(x,gp.x1,gp.stable_liquidus_K),np.interp(x,shape.x1,shape.stable_liquidus_K),table.stable_liquidus_K.to_numpy()]
    finite=np.concatenate([v[np.isfinite(v)] for v in curves])
    temp=np.linspace(min(finite.min(),raw.T_K.min())-20,max(finite.max(),raw.T_K.max())+20,90)
    xx,tt=np.meshgrid(x,temp);limit=max(float(np.nanmax(np.abs(tt-v))) for v in curves if np.isfinite(v).any())
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained',sharey=True)
    for ax,v,title in zip(axes,curves,['GP T: ideal +2 K SD','Structural temperature expert','NRTL: '+law]):
        if np.isfinite(v).any():
            cf=ax.contourf(xx,tt,tt-v,levels=np.linspace(-limit,limit,31),cmap='coolwarm',extend='both')
            ax.contour(xx,tt,tt-v,levels=[0],colors='black')
            fig.colorbar(cf,ax=ax,label='Display T - model liquidus / K')
        else:ax.text(.5,.5,'NRTL unfitted for held-out mixture',ha='center',transform=ax.transAxes)
        ax.scatter(raw.x1,raw.T_K,c='gray',s=15,edgecolors='white')
        ax.set(title=title,xlabel='Stored component-1 mole fraction x1',ylabel='Display temperature / K')
    fig.suptitle(system+'\nTemperature-gap maps; not activity coefficients. Display T is not a GP input.',fontsize=10)
    fig.savefig(path,dpi=115);plt.close(fig)

def report(case,ctx,assigned,props,model):
    plots=case/'plots';plots.mkdir(exist_ok=True)
    links=[];predictions=[];diagnostics=[];parameter_rows=[];property_rows=[]
    draws=model.sample();zdraws=draws['parameters']
    for j,system in enumerate(model.systems):
        for c in [0,1]:
            k=2*j+c
            parameter_rows.append(dict(system=system,direction='0_to_1' if c==0 else '1_to_0',
                MAP_reference_tau=float(model.map[k]),local_mean_reference_tau=float(zdraws[:,k].mean()),
                local_SD_reference_tau=float(zdraws[:,k].std(ddof=1)),
                reference_temperature_K=TREF,alpha=model.alpha,
                MAP_interaction_energy_J_mol=float(model.map[k]*R*TREF) if model.law=='energy_over_RT' else None,
                MAP_at_parameter_bound=bool(abs(model.map[k])>9.999)))
    for key,spec in model.property_specs.items():
        p=props[key]
        for name in ['Tm','Hfus']:
            item=spec[name]
            values=np.full(len(zdraws),item['value']) if item['index'] is None else np.exp(item['log_center']+item['log_scale']*zdraws[:,item['index']])
            central=item['value'] if item['index'] is None else float(np.exp(item['log_center']+item['log_scale']*model.map[item['index']]))
            property_rows.append(dict(compound=p['component_name'],property=name,
                unit='K' if name=='Tm' else 'J/mol',source_selected_value=item['value'],
                source_reported_SD=p['Tm_std_K'] if name=='Tm' else p['Hfus_std_J_per_mol'],
                inference_policy=item['policy'],MAP_value=central,local_posterior_mean=float(values.mean()),
                local_posterior_SD=float(values.std(ddof=1)),
                MAP_at_numerical_bound=False if item['index'] is None else bool(min(abs(model.map[item['index']]-v) for v in model.bounds[item['index']])<1e-5),
                source_type=p['Tm_source_type'] if name=='Tm' else p['Hfus_source_type'],
                contains_SLE_estimate=name=='Hfus' and p['Hfus_contains_explicit_SLE_estimate']))
    pd.DataFrame(parameter_rows).to_csv(case/'binary_parameters.csv',index=False)
    pd.DataFrame(property_rows).to_csv(case/'source_and_posterior_pure_properties.csv',index=False)
    source_map={s:{int(r.source_row):int(r.component_index) for r in g.itertuples(index=False)} for s,g in assigned.groupby('system')}
    for system in sorted({s for s,c in ctx['metadata']}):
        print('REPORT NRTL',model.law,system,flush=True)
        x=np.linspace(0,1,201);stem=slug(system)
        gp,constant,shape=refs(system);teacher=reference_curve(ctx,system);raw=ctx['raw'][system]
        for label,ref in [('gp_ideal',gp),('gp_constant',constant),('structural',shape),('code11',teacher)]:
            ref.to_csv(plots/(stem+'_'+label+'_reference.csv'),index=False)
        if system!=HOLDOUT:
            central,closure=map_curves(model,system,x)
            samples,residuals=model.curves(system,x)
            valid=np.abs(residuals)<1e-7
            absent=(samples<=TMIN+1e-6)&(residuals< -1e-7)
            central_valid=np.abs(closure)<1e-7
            central_absent=(central<=TMIN+1e-6)&(closure< -1e-7)
            stable_central=np.where(central_valid|central_absent,central,np.nan)
            stable_samples=np.maximum(np.where(valid|absent,samples,np.nan)[0],np.where(valid|absent,samples,np.nan)[1])
            stable_samples[np.all(absent,axis=0)]=np.nan
            stable_samples[0]=np.where(valid[1,0],samples[1,0],np.nan)
            stable_samples[-1]=np.where(valid[0,-1],samples[0,-1],np.nan)
            stable=np.maximum(stable_central[0],stable_central[1])
            stable[np.all(central_absent,axis=0)]=np.nan
            stable[0]=central[1,0];stable[-1]=central[0,-1]
            samples=np.where(valid,samples,np.nan)
            central=np.where(central_valid,central,np.nan)
            central[0,0]=np.nan;central[1,-1]=np.nan
            low,high=np.nanquantile(stable_samples,[.025,.975],axis=1)
            table=pd.DataFrame(dict(x1=x,branch_0_K=central[0],branch_1_K=central[1],
                stable_liquidus_K=stable,stable_lower_95_K=low,stable_upper_95_K=high,
                valid_joint_sample_fraction=np.isfinite(stable_samples).mean(axis=1),
                branch_0_valid_sample_fraction=valid[0].mean(axis=1),
                branch_1_valid_sample_fraction=valid[1].mean(axis=1)))
            j=model.system_ids[system];tm,h=model.pure(torch.tensor(model.map,dtype=torch.float64))
            tm=tm.numpy();h=h.numpy()
            for c in [0,1]:
                key=model.key_ids[ctx['metadata'][(system,c)]['primary_key']]
                ownx=x if c==0 else 1-x
                a=model.map[2*j+c];b=model.map[2*j+1-c]
                lng=log_gamma_own(np.maximum(ownx,1e-8),np.maximum(stable,1.),a,b,model.alpha,model.law)
                table['ln_gamma_'+str(c)+'_at_stable_T']=lng
            # Multiple temperature-root screening at representative interior compositions.
            scanx=np.linspace(.05,.95,19);temperatures=np.geomspace(TMIN,TMAX,401)
            multiple=0;missing=0
            for c in [0,1]:
                key=model.key_ids[ctx['metadata'][(system,c)]['primary_key']]
                own=scanx if c==0 else 1-scanx
                f=np.log(own[:,None])+log_gamma_own(own[:,None],temperatures[None,:],
                    model.map[2*j+c],model.map[2*j+1-c],model.alpha,model.law)+h[key]/R*(1/temperatures[None,:]-1/tm[key])
                counts=((f[:,:-1]*f[:,1:])<0).sum(axis=1)
                multiple+=int((counts>1).sum());missing+=int((counts==0).sum())
            # Local liquid stability is only a spinodal screen, not a global LLE calculation.
            xx=x[1:-1];tt=stable[1:-1];eps=1e-4
            def gmix(v):
                lg0=log_gamma_own(v,tt,model.map[2*j],model.map[2*j+1],model.alpha,model.law)
                lg1=log_gamma_own(1-v,tt,model.map[2*j+1],model.map[2*j],model.alpha,model.law)
                return v*np.log(v)+(1-v)*np.log1p(-v)+v*lg0+(1-v)*lg1
            curvature=(gmix(xx+eps)-2*gmix(xx)+gmix(xx-eps))/eps**2
            instability=int((curvature< -1e-5).sum())
            diagnostics.append(dict(system=system,heldout_system=False,mixture_fitted=True,
                MAP_root_failure_grid_points=int((~(central_valid|central_absent)[:,1:-1]).sum()),
                below_domain_absent_branch_grid_points=int(central_absent[:,1:-1].sum()),
                multiple_root_scan_points=multiple,missing_root_scan_points=missing,
                minimum_valid_joint_sample_fraction=float(table.valid_joint_sample_fraction.min()),
                local_liquid_spinodal_grid_points=instability,
                full_LLE_stability_evaluation='Not performed; local curvature screen only',
                minimum_branch0_slope=float(np.nanmin(np.gradient(central[0,1:-1],x[1:-1]))),
                minimum_branch1_own_slope=float(np.nanmin(np.gradient(central[1,1:-1][::-1],x[1:-1])))))
            np.savez_compressed(plots/(stem+'_parameter_uncertainty_curves.npz'),branch0_K=samples[0].T,
                branch1_K=samples[1].T,stable_K=stable_samples.T,valid=valid)
            exact,exact_closure=map_curves(model,system,raw.x1.to_numpy())
            exact_valid=np.abs(exact_closure)<1e-7
            exact_absent=(exact<=TMIN+1e-6)&(exact_closure< -1e-7)
            stable_exact=np.where(exact_valid|exact_absent,exact,np.nan)
            exact_stable=np.maximum(stable_exact[0],stable_exact[1])
            exact_stable[np.all(exact_absent,axis=0)]=np.nan
            exact=np.where(exact_valid,exact,np.nan)
        else:
            table=pd.DataFrame(dict(x1=x,branch_0_K=np.nan,branch_1_K=np.nan,stable_liquidus_K=np.nan,
                stable_lower_95_K=np.nan,stable_upper_95_K=np.nan,valid_joint_sample_fraction=np.nan))
            exact=np.full((2,len(raw)),np.nan);exact_stable=np.full(len(raw),np.nan)
            diagnostics.append(dict(system=system,heldout_system=True,mixture_fitted=False,
                status='No NRTL parameters fit; no transfer model requested'))
        table.to_csv(plots/(stem+'_phase_curve.csv'),index=False)
        for k,(_,r) in enumerate(raw.iterrows()):
            c=source_map[system].get(int(r['Source Row']))
            group='heldout_system' if system==HOLDOUT else ('training_assigned_branch' if c is not None else 'training_unassigned_minimum')
            comparisons=[('NRTL '+model.law,exact_stable[k]),('GP ideal descriptor +2K',np.interp(r.x1,gp.x1,gp.stable_liquidus_K)),
                ('GP constant descriptor +2K',np.interp(r.x1,constant.x1,constant.stable_liquidus_K)),
                ('Structural ideal descriptor',np.interp(r.x1,shape.x1,shape.stable_liquidus_K)),
                ('Code 11 sparse reference',np.interp(r.x1,teacher.x1,teacher.stable_liquidus_K))]
            for label,pred in comparisons:
                predictions.append(dict(system=system,source_row=int(r['Source Row']),x1=r.x1,
                    observed_T_K=r.T_K,model=label,evaluation_group=group,predicted_T_K=pred,error_K=pred-r.T_K,
                    own_branch_error_K=exact[c,k]-r.T_K if label.startswith('NRTL') and c is not None else None,
                    competing_branch_overtop_K=max(0.,exact[1-c,k]-r.T_K) if label.startswith('NRTL') and c is not None and system!=HOLDOUT else None,
                    code11_optimizer_warning=any(ctx['flags'][(system,q)]['code11_optimizer_warning'] for q in [0,1]),
                    numerically_fragile_reference=any(ctx['flags'][(system,q)]['numerically_fragile_reference'] for q in [0,1])))
        image=stem+'_phase_comparison.png';plot_phase(ctx,system,table,case,gp,constant,shape,teacher,plots/image,model.law)
        links.append((system+' SLE phase diagram','plots/'+image))
        image=stem+'_temperature_gap_contours.png';plot_gap(ctx,system,table,gp,shape,plots/image,model.law)
        links.append((system+' temperature-gap maps','plots/'+image))
    data=pd.DataFrame(predictions);data.to_csv(case/'liquidus_predictions.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(case/'root_and_stability_diagnostics.csv',index=False)
    scores=[]
    for (label,group),g in data.groupby(['model','evaluation_group']):
        finite=np.isfinite(g.error_K)
        scores.append(dict(model=label,evaluation_group=group,n_total=len(g),n_finite=int(finite.sum()),
            RMSE_K=float(np.sqrt(np.mean(g.error_K**2))) if finite.all() else None,
            finite_only_RMSE_K=float(np.sqrt(np.mean(g.error_K[finite]**2))) if finite.any() else None))
    score=pd.DataFrame(scores);score.to_csv(case/'liquidus_summary.csv',index=False)
    per_mix=[]
    for system,g in data[data.model.str.startswith('NRTL')&data.evaluation_group.ne('heldout_system')].groupby('system'):
        own=g.own_branch_error_K.dropna()
        per_mix.append(dict(system=system,stable_liquidus_RMSE_K=float(np.sqrt(np.mean(g.error_K**2))) if np.isfinite(g.error_K).all() else None,
            failed_stable_roots=int((~np.isfinite(g.error_K)).sum()),
            own_assigned_branch_RMSE_K=float(np.sqrt(np.mean(own**2))),
            max_abs_error_K=float(g.error_K.abs().max()),competing_branch_violations_over_1K=int(g.competing_branch_overtop_K.gt(1).sum())))
    pd.DataFrame(per_mix).to_csv(case/'per_mixture_fit.csv',index=False)
    record=dict(model.fit_record,parameter_draw_clipping_fraction=draws['clipping_fraction'],
        samples_with_clipping=draws['samples_with_clipping'],
        roots='Energy model uses damped inverse-temperature Newton roots, initialized from ideal SLE. Root failures and multiple-root screens remain explicit.',
        interpretation='Bands are local Gaussian parameter uncertainty, not MCMC; bounds and nonlinear root failures can affect them. No GP transfer of NRTL parameters performed.')
    dump(case/'inference_diagnostics.json',record)
    write_index(case/'index.html','Uncertain direct-SLE NRTL: '+model.law,
        'Thirty binary mixtures fitted with shared compound-level pure properties. The designated held-out mixture remains unfitted. alpha=.3 is fixed; each binary has two interaction parameters. Both solid branches use one coupled NRTL model. Metastable branches below the 1 K numerical domain are absent, not measured zero-temperature points. Observed temperatures, not inferred gamma labels, are fitted. Same reported-plus-2 K observation noise as retained GP fits. Gaussian parameter bands are local approximations, not MCMC. Training metrics are in-sample, not proof of predictive reliability. Root multiplicity and local liquid-instability flags require scientific review.',
        [('Liquidus scores','liquidus_summary.csv'),('Per-mixture branch and stable fit','per_mixture_fit.csv'),
            ('Interaction parameters','binary_parameters.csv'),('Pure source values and posterior','source_and_posterior_pure_properties.csv'),
            ('Root and local stability flags','root_and_stability_diagnostics.csv'),('Inference warnings and starts','inference_diagnostics.json'),
            ('All point predictions','liquidus_predictions.csv')]+links,score.to_html(index=False))
    dump(case/'COMPLETED.json',dict(fitted_mixtures=30,unfitted_heldout_mixtures=1,phase_plots=31,temperature_gap_maps=31))

def finish(root):
    tables=[];mixtures=[];diagnostics=[]
    for name,law in CASES:
        case=root/name
        d=pd.read_csv(case/'liquidus_summary.csv');d['nrtl_case']=law;tables.append(d)
        d=pd.read_csv(case/'per_mixture_fit.csv');d['nrtl_case']=law;mixtures.append(d)
        d=pd.read_csv(case/'root_and_stability_diagnostics.csv');d['nrtl_case']=law;diagnostics.append(d)
    scores=pd.concat(tables,ignore_index=True);scores.to_csv(root/'liquidus_summary.csv',index=False)
    pd.concat(mixtures,ignore_index=True).to_csv(root/'per_mixture_fit.csv',index=False)
    pd.concat(diagnostics,ignore_index=True).to_csv(root/'root_and_stability_diagnostics.csv',index=False)
    torch.set_num_threads(1);ctx=context(2)
    folder=root/'all_nrtl_phase_comparisons';folder.mkdir(exist_ok=True);links=[]
    for system in sorted({s for s,c in ctx['metadata']}):
        fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained',sharey=True)
        gp,constant,shape=refs(system);teacher=reference_curve(ctx,system);raw=ctx['raw'][system]
        for ax,(name,law) in zip(axes,CASES):
            curve=pd.read_csv(root/name/'plots'/(slug(system)+'_phase_curve.csv'))
            ax.plot(gp.x1,gp.stable_liquidus_K,c='tab:blue',ls='--',label='GP ideal descriptor +2 K SD')
            ax.plot(shape.x1,shape.stable_liquidus_K,c='purple',ls='-.',label='Structural temperature expert')
            ax.plot(teacher.x1,teacher.stable_liquidus_K,'k:',label='Code 11 sparse reference')
            if system!=HOLDOUT:
                ax.plot(curve.x1,curve.stable_liquidus_K,c='tab:red',lw=2,label='NRTL MAP liquidus')
                ax.fill_between(curve.x1,curve.stable_lower_95_K,curve.stable_upper_95_K,color='tab:red',alpha=.14)
                ax.plot(curve.x1,curve.branch_0_K,c='tab:orange',lw=1)
                ax.plot(curve.x1,curve.branch_1_K,c='tab:green',lw=1)
            else:ax.text(.5,.95,'NRTL intentionally unfitted',transform=ax.transAxes,ha='center')
            ax.scatter(raw.x1,raw.T_K,c='black',s=19,zorder=7,label='Observed SLE')
            ax.set(title=law,xlabel='Stored component-1 mole fraction',ylabel='Temperature / K',xlim=(0,1))
            ax.legend(fontsize=7);ax.grid(alpha=.2)
        fig.suptitle(system+'\nShared uncertain pure properties; same mixture-noise setting; NRTL bands are local approximations.',fontsize=10)
        image=slug(system)+'.png';fig.savefig(folder/image,dpi=125);plt.close(fig);links.append((system,image))
    write_index(folder/'index.html','NRTL versus current temperature models',
        'Same training-mixture observations and held-out system. NRTL has no fitted parameters for the held-out binary. Sparse Code 11 uses fewer local data.',links)
    write_index(root/'index.html','Uncertain NRTL fitted directly to SLE temperatures',
        'Two NRTL forms are fitted to 30 training binaries, with a common uncertain pure-property variable per compound. The designated held-out binary remains unfitted. The same reported mixture-temperature scale and assumed extra 2 K SD are retained. Missing source SD stays unassigned; source-derived estimates are not counted as independent measurements. Parameters are fitted with multiple starts and weighted least-squares/MAP. Bands use a local Gauss-Newton Gaussian approximation, not MCMC. These are descriptive training fits, not validated predictive reliability. Temperature-root multiplicity, bounds, source-property shifts and local liquid-instability flags are exposed. No GP parameter-transfer model is built.',
        [(name,name+'/index.html') for name,law in CASES]+[
            ('All NRTL/GP phase comparisons','all_nrtl_phase_comparisons/index.html'),
            ('Scores','liquidus_summary.csv'),('Per-mixture fits','per_mixture_fit.csv'),
            ('Root and stability flags','root_and_stability_diagnostics.csv'),
            ('Method and assumptions','METHOD.md'),('Run manifest','run_manifest.json')])
    inventory=dict(nrtl_forms=2,fitted_binary_mixtures_per_form=30,unfitted_holdout_per_form=1,
        phase_plots=len(list(root.glob('0*/plots/*_phase_comparison.png'))),
        temperature_gap_maps=len(list(root.glob('0*/plots/*_temperature_gap_contours.png'))),
        overlay_plots=len(list(folder.glob('*.png'))))
    dump(root/'COMPLETED.json',inventory);print('COMPLETED',json.dumps(inventory),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=args.output or ROOT/'data/output/20261201'/('uncertain_nrtl_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S'))
    root=root.resolve();root.mkdir(parents=True,exist_ok=True);print('OUTPUT',root,flush=True)
    ctx,assignments,assigned,props,model=build('constant_tau')
    inp=root/'inputs';inp.mkdir(exist_ok=True)
    assigned.to_csv(inp/'unchanged_assigned_observations.csv',index=False)
    assignments.to_csv(inp/'unchanged_branch_assignments.csv',index=False)
    pd.DataFrame(props.values()).to_csv(inp/'selected_pure_property_provenance.csv',index=False)
    pd.DataFrame(inputs(ctx).values()).to_csv(inp/'mixture_temperature_uncertainty_provenance.csv',index=False)
    files=[ROOT/'data/input/mixture_literature.xlsx',ROOT/'data/input/pure_component_literature.xlsx',ROOT/'data/input/pure_component_literature_averaged.xlsx']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if (root/'run_manifest.json').exists() and json.loads((root/'run_manifest.json').read_text())['source_hashes']!=hashes:
        raise ValueError('Source workbooks changed; start a new output folder')
    manifest=dict(date='2026-12-01',source_hashes=hashes,cases=CASES,alpha=.3,reference_temperature_K=400.,
        model='Standard binary NRTL with one ordered parameter pair per mixture, shared by both activity coefficients',
        laws='constant_tau: temperature-independent dimensionless tau; energy_over_RT: tau(T)=c*(400 K/T), constant interaction energy R*400*c',
        training='253 assigned branch temperatures and 30 unknown-solid minima; 30 training mixtures',
        heldout_system=HOLDOUT,heldout='No NRTL pair parameters fitted; no claim of zero-shot prediction or local held-out fit',
        likelihood='Direct branch-temperature Gaussian residuals; unknown minima use max of two branches. Assigned phase labels add a competing-solid undersaturation probit at the fitted own-branch temperature, with temperature-equivalent 1 K model softness. No competing-solid root is demanded.',
        noise='Reported u(T)<1 K represented conservatively by Gaussian 1 K scale where available; extra assumed SD 2 K; separate .1 K numerical nugget. Missing reported SD remains missing.',
        pure_properties='Supported independent source spreads are positive lognormal latent priors, shared once per compound across mixtures. Literature properties without SD are fixed conditionally. SLE-derived Tm and fusion compilations containing SLE estimates have no independent measurement prior and are inferred within numerical bounds.',
        numerical_bounds='Reference tau [-10,10], weak Gaussian prior SD5; free derived Tm 100-2000 K, free SLE-derived fusion H 1000-100000 J/mol; supported source latent z in [-5,5]; temperature root domain 1-5000 K. Bound hits exposed.',
        optimizer='Five predeclared multi-start trust-region least-squares fits to joint MAP; analytic implicit-root derivatives; numerical root-closure penalty only when root solution fails',
        uncertainty='512 local Gauss-Newton Gaussian parameter draws, bounded at fitting limits; clipping, root failures and multiple-root flags reported. Not MCMC; local bands can miss other modes.',
        stability='Local liquid Gibbs-curvature spinodal screen at MAP liquidus temperatures. Global LLE flash and extra solid phases not modeled.',
        comparisons='Retain current GP ideal/constant descriptor +2 K SD, monotone structural ideal descriptor, and Code 11 sparse references. GP curves interpolated from saved grids; NRTL observed-point predictions exact temperature roots. No GP refits or parameter-transfer work.',
        evaluation='Training comparisons are in-sample. Existing held-out mixture stays excluded. No new cross-validation split or holdout tuning.',
        references=['https://www.scm.com/doc/COSMO-RS/Examples/NRTL_regression.html','https://trc.nist.gov/TDE/TDE_Help/ActivityCoefficientModels.htm'],
        tests='No tests added or run. Requested scientific fitting and reporting only.')
    dump(root/'run_manifest.json',manifest)
    shutil.copy2(ROOT/'models/UNCERTAIN_NRTL_SLE.md',root/'METHOD.md')
    for f in ['models/uncertain_nrtl_sle.py','models/UNCERTAIN_NRTL_SLE.md','data_processing/run_uncertain_nrtl_study.py',
        'data_processing/run_component_expert_study.py','data_processing/run_mixture_temperature_noise.py','data_processing/run_partner_sharing_study.py',
        'data_processing/repeat_step1_with_pure_temperatures.py']:
        target=root/'source_snapshot'/f;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,target)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(run_case,(root,name,law)) for name,law in CASES]):
            print('CASE COMPLETE',future.result(),flush=True)
    finish(root)
    after={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    dump(root/'source_preservation.json',dict(before=hashes,after=after,workbooks_unchanged=after==hashes))

if __name__=='__main__':main()
