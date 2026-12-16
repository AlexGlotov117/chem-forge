"""Retrospective, split-locked mixture generalization with shared pure-property spread."""
import argparse,hashlib,json,shutil,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from scipy.special import logsumexp
from models.mixture_transfer_assessment import TransferExpert,TransferCollection,JointActivityCollection,fit_teacher,activity_targets,ideal
from models.uncertain_nrtl_sle import roots,log_gamma_own,R,TREF,TMIN,TMAX
from data_processing.run_partner_sharing_study import context,slug,dump,write_index,HOLDOUT,reference_curve
from data_processing.run_component_expert_study import prepare,coordinate,request
from data_processing.run_mixture_temperature_noise import inputs,soften_factors
NPROP=64
CONFIGS=[
 dict(id='T_constant_ID',kind='temperature_constant',descriptor=False,pooled=False,smooth=.25),
 dict(id='T_ideal_ID',kind='temperature_ideal',descriptor=False,pooled=False,smooth=.25),
 dict(id='T_ideal_MR',kind='temperature_ideal',descriptor=True,pooled=False,smooth=.25),
 dict(id='T_ideal_MR_pooled',kind='temperature_ideal',descriptor=True,pooled=True,smooth=.25),
 dict(id='T_ideal_MR_smooth',kind='temperature_ideal',descriptor=True,pooled=False,smooth=.5)]
LAWS=['constant_tau','energy_over_RT']

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def get_properties():
    torch.set_num_threads(1);ctx=context(2);assignments,assigned,props=prepare(ctx)
    return ctx,assignments,assigned,props

def property_draws(props):
    keys=sorted(props);rng=np.random.default_rng(20261201)
    z=rng.standard_normal((NPROP//2,len(keys),2));z=np.concatenate([z,-z],axis=0)
    variants=[];rows=[]
    for j in range(NPROP):
        result={}
        for k,key in enumerate(keys):
            p=dict(props[key])
            for column,sdcol,index in [('Tm_K','Tm_std_K',0),('Hfus_J_per_mol','Hfus_std_J_per_mol',1)]:
                mean=p[column];sd=p[sdcol]
                if sd is not None and sd>0:
                    sigma=np.sqrt(np.log1p((sd/mean)**2));p[column]=float(np.exp(np.log(mean)-.5*sigma*sigma+sigma*z[j,k,index]))
                rows.append(dict(draw=j,primary_key=key,compound=p['component_name'],property=column,
                    value=p[column],source_mean=mean,source_SD=sd,SD_available=sd is not None))
            result[key]=p
        variants.append(result)
    return variants,pd.DataFrame(rows)

def teacher_library(payload):
    out,systems,law,phase=payload
    ctx,a,d,props=get_properties();noise=inputs(ctx);variants,_=property_draws(props)
    cache=out/'teacher_cache'/law;cache.mkdir(parents=True,exist_ok=True)
    central={};draws=[{} for _ in range(NPROP)]
    for system in sorted(systems):
        path=cache/(slug(system)+'.json')
        if path.exists():
            saved=json.loads(path.read_text());central[system]=saved['central']
            for j,record in enumerate(saved['draws']):draws[j][system]=record
            print('TEACHER REUSED',law,system,flush=True);continue
        frame=d[d.system.eq(system)];raw=ctx['raw'][system]
        best=fit_teacher(system,raw,frame,props,ctx['metadata'],noise,law)
        records=[]
        for j,pp in enumerate(variants):
            item=fit_teacher(system,raw,frame,pp,ctx['metadata'],noise,law,warm=best['parameters'])
            records.append(item)
            if (j+1)%16==0:print('PROPERTY TEACHER',law,system,j+1,flush=True)
        dump(path,dict(central=best,draws=records,fit_systems=[system],phase_first_created=phase,
            note='Independent mixture teacher; given pure properties. No other mixture outcomes used.'))
        central[system]=best
        for j,item in enumerate(records):draws[j][system]=item
        print('TEACHER FIT',law,system,best['stable_RMSE_K'],flush=True)
    return law,central,draws

def direct_frame(frame,noise):
    f=frame.copy();f['target']=f.T_K
    f['sigma_K']=[np.sqrt((noise[(r.system,r.source_row)]['reported_model_sd_K'] or 0.)**2+4.+.01) for r in f.itertuples(index=False)]
    return f

def fit_experts(frame,props,config,folder,noise_cov=None):
    logdesc=np.log(np.maximum(frame.partner_descriptor.to_numpy(),1e-8))
    scaling=(float(logdesc.mean()),max(float(logdesc.std()),.1))
    experts={};records=[]
    for key,g in frame.groupby('primary_key',sort=True):
        subcov=None if noise_cov is None else noise_cov[np.ix_(g.index.to_numpy(),g.index.to_numpy())]
        e=TransferExpert(g,props[key],config['kind'],config['descriptor'],config['pooled'],scaling,config['smooth'],subcov)
        filename=folder/(slug(e.name)+'.json')
        if filename.exists():
            saved=json.loads(filename.read_text());e.theta=np.array(saved['parameters']);e.fit_record=saved['fit']
        else:
            e.fit();dump(filename,dict(compound=e.name,parameters=e.theta.tolist(),fit=e.fit_record,
                config=config,training_systems=sorted(g.system.unique()),descriptor_scaling=scaling))
        experts[key]=e;records.append(dict(compound=e.name,training_mixtures=g.system.nunique(),**e.fit_record))
    return experts,records

def train_models(out,phase,systems,libraries,ctx,assignments,assigned,props):
    noise=inputs(ctx);frame=direct_frame(assigned[assigned.system.isin(systems)].copy(),noise).reset_index(drop=True)
    models={};activity_frames={}
    for config in CONFIGS:
        folder=out/phase/'models'/config['id'];folder.mkdir(parents=True,exist_ok=True)
        experts,records=fit_experts(frame,props,config,folder)
        base=TransferCollection(experts,props,config['kind'])
        print('CONDITION TEMPERATURE',phase,config['id'],flush=True)
        # Important: filter BOTH assigned rows AND unknown-minimum rows to this fitting split.
        aa=assignments[assignments.mixture.isin(systems)].copy()
        coordinated=coordinate(ctx,base,aa,frame,folder,monotonicity=False,
            factor_transform=lambda f:soften_factors(f,noise,2.))
        if any(f['kind']=='unassigned_liquidus' and f.get('observation_sd_K',0)<2 for f in coordinated.factors):
            raise ValueError('Minimum-point likelihood noise inconsistent with protocol')
        coordinated.central_white_mean=coordinated.white_mean.copy()
        models[config['id']]=dict(object=coordinated,config=config,family='temperature')
        pd.DataFrame(records).to_csv(folder/'fit_records.csv',index=False)
    for law,(central,drawlib) in libraries.items():
        labels,cov=activity_targets(frame,central,props,ctx['metadata'])
        labels=labels.reset_index(drop=True);activity_frames[law]=(labels,cov)
        labels.to_csv(out/phase/('teacher_targets_'+law+'.csv'),index=False)
        np.save(out/phase/('teacher_target_covariance_'+law+'.npy'),cov)
        for descriptor in [False,True]:
            name='G_'+law+('_MR' if descriptor else '_ID')
            config=dict(id=name,kind='activity',descriptor=descriptor,pooled=False,smooth=.25)
            folder=out/phase/'models'/name;folder.mkdir(parents=True,exist_ok=True)
            experts,records=fit_experts(labels,props,config,folder,cov)
            obj=JointActivityCollection(experts,props,labels,cov)
            models[name]=dict(object=obj,config=config,family='activity',law=law)
            pd.DataFrame(records).to_csv(folder/'fit_records.csv',index=False)
    audit=dict(phase=phase,training_systems=sorted(systems),training_source_rows=[dict(system=r.system,source_row=int(r.source_row)) for r in frame.itertuples(index=False)],
        unknown_minimum_source_rows=[dict(system=r.mixture,source_row=int(r['Source Row'])) for _,r in assignments[assignments.mixture.isin(systems)&assignments.branch_component_index.isna()].iterrows()],
        activity_teacher_systems={law:sorted(lib[0]) for law,lib in libraries.items()})
    raw_keys={(s,int(r)) for s in systems for r in ctx['raw'][s]['Source Row']}
    used={(r['system'],r['source_row']) for r in audit['training_source_rows']+audit['unknown_minimum_source_rows']}
    if raw_keys!=used:raise ValueError('Training-point coverage mismatch')
    for law,lib in libraries.items():
        if set(lib[0])!=set(systems):raise ValueError('Teacher split mismatch')
    audit['all_training_SLE_points_used']=True;dump(out/phase/'fit_data_audit.json',audit)
    return models,frame

def update_properties(model,pp,activity_values=None):
    obj=model['object']
    if model['family']=='temperature':
        base=obj.base;base.props=pp
        for key,e in base.experts.items():e.set_property(pp[key])
        current=base.predict(obj.requests,False)[0]
        delta=solve_triangular(obj.cholesky,current-obj.initial_mean,lower=True,check_finite=False)
        obj.white_mean=obj.central_white_mean+(obj.white_covariance-np.eye(len(delta)))@delta
    else:obj.update_targets(activity_values,pp)

def to_temperatures(gamma,system,pp,metadata,x):
    output=[];valid=[]
    for c in [0,1]:
        p=pp[metadata[(system,c)]['primary_key']]
        own=np.maximum(x if c==0 else 1-x,1e-8)
        den=1/p['Tm_K']-R/p['Hfus_J_per_mol']*(np.log(own)+gamma[c])
        t=1/np.maximum(den,1e-12)
        ok=(den>0)&np.isfinite(t)&(t<=TMAX)
        output.append(np.where(ok,t,np.nan));valid.append(ok)
    return np.array(output),np.array(valid)

def stable_values(branches):
    values=branches.copy()
    values[0,0]=np.nan;values[1,-1]=np.nan
    stable=np.maximum(values[0],values[1]);stable[0]=values[1,0];stable[-1]=values[0,-1]
    return stable

def project_nrtl(gamma,variance,system,pp,metadata,x,law,warm=None):
    grid=np.linspace(.1,.95,18);targets=[];temps=[];weights=[]
    for c in [0,1]:
        gx=x if c==0 else (1-x)[::-1]
        if not np.all(np.diff(gx)>0):raise ValueError('Projection interpolation requires increasing own-component mole fraction')
        y=gamma[c] if c==0 else gamma[c][::-1]
        var=variance[c] if c==0 else variance[c][::-1]
        target=np.interp(grid,gx,y)
        p=pp[metadata[(system,c)]['primary_key']]
        den=1/p['Tm_K']-R/p['Hfus_J_per_mol']*(np.log(grid)+target)
        t=1/np.maximum(den,1e-12)
        targets.append(target);temps.append(t);weights.append(np.maximum(.05,np.sqrt(np.maximum(np.interp(grid,gx,var),0.))))
    targets=np.array(targets);temps=np.array(temps);weights=np.array(weights)
    valid=np.isfinite(temps)&(temps>=TMIN)&(temps<=TMAX)
    if law=='constant_tau':valid[:]=True
    if valid.sum()<18:return None,dict(success=False,reason='Too few valid generated gamma/SLE projection points')
    def residual(v):
        pred=np.array([log_gamma_own(grid,temps[c],v[c],v[1-c],.3,law) for c in [0,1]])
        return np.r_[((pred-targets)/weights)[valid],v/5.]
    starts=[warm] if warm is not None else [[0.,0.],[-2.,-2.],[-3.,1.]]
    best=None
    for start in starts:
        fit=least_squares(residual,np.clip(start,-9.999,9.999),bounds=(-10,10),max_nfev=70 if warm is not None else 120,
            ftol=1e-7,xtol=1e-7,gtol=1e-6)
        if best is None or fit.cost<best.cost:best=fit
    return best.x,dict(success=bool(best.success),cost=float(best.cost),
        projected_ln_gamma_RMSE=float(np.sqrt(np.mean((residual(best.x)[:-2]*weights[valid])**2))),
        at_bound=bool((np.abs(best.x)>9.999).any()),projection_valid_points=int(valid.sum()))

def nrtl_prediction(parameters,system,pp,metadata,x,law):
    out=[];fails=[]
    for c in [0,1]:
        p=pp[metadata[(system,c)]['primary_key']];own=np.maximum(x if c==0 else 1-x,1e-8)
        t,f=roots(own,p['Tm_K'],p['Hfus_J_per_mol'],parameters[c],parameters[1-c],.3,law)
        ok=(np.abs(f)<1e-7)|((t<=TMIN+1e-6)&(f<0))
        out.append(np.where(ok,t,np.nan));fails.append(~ok)
    return np.array(out),np.array(fails)

def evaluate_stage(out,phase,systems,fit_systems,models,frame,libraries,ctx,assigned,props):
    variants,_=property_draws(props);allprops=[props]+variants
    labels={}
    for law,(central,drawlib) in libraries.items():
        label0,_=activity_targets(frame,central,props,ctx['metadata'])
        rows=[label0.target.to_numpy()]
        for pp,teacher in zip(variants,drawlib):
            lab,_=activity_targets(frame,teacher,pp,ctx['metadata'])
            rows.append(lab.target.to_numpy())
        labels[law]=rows
    predictions=[];curvemetrics=[];projection_rows=[]
    x=np.linspace(0,1,101)
    folder=out/phase/'predictions';folder.mkdir(parents=True,exist_ok=True)
    for system in systems:
        print('PREDICT MIXTURE',phase,system,flush=True)
        req=[request(ctx,system,c,v if c==0 else 1-v) for c in [0,1] for v in x]
        outputs={}
        idealpaths=[]
        for pp in variants:
            branches=np.array([ideal(np.maximum(x if c==0 else 1-x,1e-8),
                pp[ctx['metadata'][(system,c)]['primary_key']]['Tm_K'],pp[ctx['metadata'][(system,c)]['primary_key']]['Hfus_J_per_mol']) for c in [0,1]])
            idealpaths.extend([branches,branches])
        central_ideal=np.array([ideal(np.maximum(x if c==0 else 1-x,1e-8),props[ctx['metadata'][(system,c)]['primary_key']]['Tm_K'],
            props[ctx['metadata'][(system,c)]['primary_key']]['Hfus_J_per_mol']) for c in [0,1]])
        outputs['Ideal_SLE']=dict(paths=np.array(idealpaths),central=central_ideal,family='ideal')
        for name,record in models.items():
            obj=record['object']
            central_targets=None if record['family']=='temperature' else labels[record['law']][0]
            update_properties(record,props,central_targets)
            mu,cov,_=obj.predict(req,True)
            cov=(cov+cov.T)/2;ev,vec=np.linalg.eigh(cov);factor=vec*np.sqrt(np.maximum(ev,0))
            seed=int(hashlib.sha256((phase+system+name).encode()).hexdigest()[:8],16)
            normals=np.random.default_rng(seed).standard_normal((len(req),NPROP))
            noise=factor@normals
            central_gamma=mu.reshape(2,len(x))
            if record['family']=='temperature':central=central_gamma
            else:central=to_temperatures(central_gamma,system,props,ctx['metadata'],x)[0]
            paths=[];projected=[];params=[];central_projection=None;warm=None
            if record['family']=='activity':
                law=record['law'];variance=np.diag(cov).reshape(2,len(x))
                v,details=project_nrtl(central_gamma,variance,system,props,ctx['metadata'],x,law)
                if v is not None:
                    warm=v;central_projection=nrtl_prediction(v,system,props,ctx['metadata'],x,law)[0]
                else:central_projection=np.full((2,len(x)),np.nan)
                projection_rows.append(dict(phase=phase,system=system,model=name,property_draw=-1,path_sign=0,
                    parameters=None if v is None else v.tolist(),**details))
            for j,pp in enumerate(variants):
                update_properties(record,pp,None if record['family']=='temperature' else labels[record['law']][j+1])
                m=obj.predict(req,False)[0]
                for sign in [-1,1]:
                    sample=(m+sign*noise[:,j]).reshape(2,len(x))
                    if record['family']=='temperature':t=sample
                    else:t=to_temperatures(sample,system,pp,ctx['metadata'],x)[0]
                    paths.append(t)
                    if record['family']=='activity':
                        v,details=project_nrtl(sample,variance,system,pp,ctx['metadata'],x,law,warm=warm)
                        if v is None:tt=np.full_like(t,np.nan)
                        else:tt=nrtl_prediction(v,system,pp,ctx['metadata'],x,law)[0]
                        projected.append(tt);params.append([np.nan,np.nan] if v is None else v)
                        projection_rows.append(dict(phase=phase,system=system,model=name,property_draw=j,path_sign=sign,
                            parameters=None if v is None else v.tolist(),**details))
            method=name if record['family']=='temperature' else name+'_direct_SLE'
            outputs[method]=dict(paths=np.array(paths),central=central,family=record['family'])
            if record['family']=='activity':
                outputs[name+'_projected_NRTL']=dict(paths=np.array(projected),central=central_projection,family='projected_nrtl')
                np.save(folder/(slug(system)+'_'+name+'_projected_parameters.npy'),np.array(params))
        raw=ctx['raw'][system]
        role=pd.read_csv(out/'inputs/mixture_quality_and_split.csv').set_index('system').loc[system,'role']
        for name,output in outputs.items():
            paths=output['paths'];stable=np.array([stable_values(v) for v in paths])
            finite=np.isfinite(stable)&(stable>0)
            stable=np.where(finite,stable,np.nan)
            count=np.isfinite(stable).sum(axis=0)
            mean=np.nansum(stable,axis=0)/np.maximum(count,1)
            mean[count<.8*len(stable)]=np.nan
            low,high=np.nanquantile(stable,[.025,.975],axis=0)
            branch_mean=np.nanmean(paths,axis=0)
            table=pd.DataFrame(dict(x1=x,branch_0_K=branch_mean[0],branch_1_K=branch_mean[1],
                stable_liquidus_K=mean,stable_lower_95_K=low,stable_upper_95_K=high,
                central_property_stable_K=stable_values(output['central']),valid_fraction=count/len(stable)))
            table.to_csv(folder/(slug(system)+'_'+name+'_curve.csv'),index=False)
            np.savez_compressed(folder/(slug(system)+'_'+name+'_draws.npz'),branch_0_K=paths[:,0,:],branch_1_K=paths[:,1,:],stable_K=stable)
            # Diagnostics on observed branch domains are assessment only, never fitting inputs.
            downward=[];turns=[];own_error=[]
            for c in [0,1]:
                g=assigned[assigned.system.eq(system)&assigned.component_index.eq(c)]
                xx=x if c==0 else 1-x
                yy=branch_mean[c]
                order=np.argsort(xx);xx=xx[order];yy=yy[order]
                mask=(xx>=g.x_i.min())&(xx<=g.x_i.max())
                val=yy[mask];slope=np.gradient(val,xx[mask]) if len(val)>1 else np.zeros(1)
                downward.append(float(np.nanmax(np.maximum.accumulate(val)-val)) if len(val) else np.nan)
                turns.append(int((slope[1:]*slope[:-1]<0).sum()))
                own_error.extend((np.interp(g.x_i,xx,yy)-g.T_K).to_list())
            for _,r in raw.iterrows():
                samples=np.array([np.interp(r.x1,x,v) for v in stable])
                vv=np.isfinite(samples)
                sigma=np.sqrt((inputs_cached(ctx)[(system,int(r['Source Row']))]['reported_model_sd_K'] or 0.)**2+4.+.01)
                predicted=float(np.interp(r.x1,x,mean))
                seed=int(r['Source Row'])+20261201
                obs_samples=samples+np.random.default_rng(seed).normal(0,sigma,len(samples))
                lower,upper=np.nanquantile(obs_samples,[.025,.975])
                ll=logsumexp(-.5*((r.T_K-samples[vv])/sigma)**2-np.log(sigma*np.sqrt(2*np.pi)))-np.log(max(1,vv.sum())) if vv.any() else np.nan
                values=obs_samples[np.isfinite(obs_samples)]
                crps=float(np.mean(np.abs(values-r.T_K))-.5*np.mean(np.abs(values[:,None]-values[None,:]))) if len(values) else np.nan
                predictions.append(dict(phase=phase,role=role,system=system,source_row=int(r['Source Row']),
                    model=name,family=output['family'],information='zero_mixture_labels',
                    x1=r.x1,observed_T_K=r.T_K,predicted_T_K=predicted,error_K=predicted-r.T_K,
                    central_property_prediction_K=float(np.interp(r.x1,x,table.central_property_stable_K)),
                    observation_sigma_K=sigma,predictive_lower_95_K=lower,predictive_upper_95_K=upper,
                    covered_95=bool(lower<=r.T_K<=upper),predictive_interval_width_K=upper-lower,
                    valid_sample_fraction=float(vv.mean()),negative_log_predictive_density=-ll,CRPS_K=crps))
            first=np.nanmean(stable[:NPROP],axis=0);full=np.nanmean(stable,axis=0)
            curvemetrics.append(dict(phase=phase,role=role,system=system,model=name,family=output['family'],
                mean_branch_downward_excursion_K=float(np.mean(downward)),slope_sign_changes=sum(turns),
                own_branch_RMSE_K=float(np.sqrt(np.mean(np.array(own_error)**2))),
                minimum_curve_valid_fraction=float((count/len(stable)).min()),
                property_MC_half_vs_full_max_mean_change_K=float(np.nanmax(np.abs(first-full)))))
        # Local Code 11 references use labels in the target mixture and are not ranked zero-shot.
        reference=reference_curve(ctx,system);reference.to_csv(folder/(slug(system)+'_Code11_local_curve.csv'),index=False)
        for _,r in raw.iterrows():
            value=float(np.interp(r.x1,reference.x1,reference.stable_liquidus_K))
            predictions.append(dict(phase=phase,role=role,system=system,source_row=int(r['Source Row']),
                model='Code11_local_2pt_per_branch',family='local_reference',information='local_selected_SLE_labels',
                x1=r.x1,observed_T_K=r.T_K,predicted_T_K=value,error_K=value-r.T_K))
    df=pd.DataFrame(predictions);df.to_csv(out/phase/'point_predictions.csv',index=False)
    pd.DataFrame(curvemetrics).to_csv(out/phase/'curve_diagnostics.csv',index=False)
    pd.DataFrame(projection_rows).to_csv(out/phase/'NRTL_projection_diagnostics.csv',index=False)
    return df,pd.DataFrame(curvemetrics)

_NOISE=None
def inputs_cached(ctx):
    global _NOISE
    if _NOISE is None:_NOISE=inputs(ctx)
    return _NOISE

def scores(point,curves):
    rows=[]
    for (model,role,system),g in point.groupby(['model','role','system']):
        finite=np.isfinite(g.error_K)
        cc=curves[curves.model.eq(model)&curves.system.eq(system)]
        rmse=float(np.sqrt(np.mean(g.error_K**2))) if finite.all() else np.nan
        fail=1-float(g.valid_sample_fraction.mean()) if 'valid_sample_fraction' in g and g.valid_sample_fraction.notna().any() else 0.
        rebound=float(cc.mean_branch_downward_excursion_K.mean()) if len(cc) else np.nan
        rows.append(dict(model=model,role=role,system=system,family=g.family.iloc[0],
            information=g.information.iloc[0],n_points=len(g),n_finite=int(finite.sum()),RMSE_K=rmse,
            MAE_K=float(g.error_K.abs().mean()),max_abs_error_K=float(g.error_K.abs().max()),
            coverage_95=float(g.covered_95.mean()) if 'covered_95' in g and g.covered_95.notna().any() else np.nan,
            mean_interval_width_K=float(g.predictive_interval_width_K.mean()) if 'predictive_interval_width_K' in g else np.nan,
            mean_negative_log_predictive_density=float(g.negative_log_predictive_density.mean()) if 'negative_log_predictive_density' in g else np.nan,
            mean_CRPS_K=float(g.CRPS_K.mean()) if 'CRPS_K' in g else np.nan,
            invalid_draw_fraction=fail,mean_rebound_K=rebound,
            validation_selection_score=1e6 if not finite.all() else rmse+.05*(rebound if np.isfinite(rebound) else 0)+50*fail))
    result=pd.DataFrame(rows)
    macro=result.groupby(['model','role','family','information']).agg(mixtures=('system','size'),
        macro_RMSE_K=('RMSE_K',lambda x:float(x.mean()) if x.notna().all() else np.nan),failed_mixtures=('RMSE_K',lambda x:int(x.isna().sum())),macro_MAE_K=('MAE_K','mean'),coverage_95=('coverage_95','mean'),
        mean_interval_width_K=('mean_interval_width_K','mean'),mean_CRPS_K=('mean_CRPS_K','mean'),
        mean_negative_log_predictive_density=('mean_negative_log_predictive_density','mean'),
        invalid_draw_fraction=('invalid_draw_fraction','mean'),mean_rebound_K=('mean_rebound_K','mean'),
        validation_selection_score=('validation_selection_score','mean')).reset_index()
    return result,macro

def run_stage(out,phase,fit_systems,evaluate_systems,ctx,assignments,assigned,props,workers):
    directory=out/phase;directory.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(teacher_library,(out,fit_systems,law,phase)) for law in LAWS]
        libraries={}
        for future in as_completed(futures):
            law,central,draws=future.result();libraries[law]=(central,draws)
    models,frame=train_models(out,phase,set(fit_systems),libraries,ctx,assignments,assigned,props)
    pd.DataFrame([dict(teacher,law=law) for law,lib in libraries.items() for teacher in lib[0].values()]).to_csv(directory/'NRTL_teacher_fit_summary.csv',index=False)
    point,curves=evaluate_stage(out,phase,evaluate_systems,fit_systems,models,frame,libraries,ctx,assigned,props)
    per,macro=scores(point,curves);per.to_csv(directory/'per_mixture_scores.csv',index=False);macro.to_csv(directory/'macro_scores.csv',index=False)
    return point,curves,per,macro

def select_models(out,macro):
    eligible=macro[macro.role.eq('validation')&macro.information.eq('zero_mixture_labels')].copy()
    chosen={}
    for family in ['temperature','activity','projected_nrtl']:
        g=eligible[eligible.family.eq(family)].sort_values(['validation_selection_score','model'])
        chosen[family]=str(g.iloc[0].model)
    allmodels=eligible[eligible.family.ne('ideal')].sort_values(['validation_selection_score','model'])
    lock=dict(protocol_sha256=digest(out/'protocol.json'),selected_by_family=chosen,
        overall_validation_choice=str(allmodels.iloc[0].model),
        rule='Only validation macro RMSE + .05*mean rebound K +50*invalid stable draw fraction. No outer-test outcomes.',
        candidate_validation_results=json.loads(eligible.to_json(orient='records')))
    dump(out/'selection_lock.json',lock);(out/'selection_lock.sha256').write_text(digest(out/'selection_lock.json'))
    return lock

def plots_and_report(out,ctx,assigned,props,protocol,lock):
    point=pd.read_csv(out/'final/point_predictions.csv');curves=pd.read_csv(out/'final/curve_diagnostics.csv')
    per=pd.read_csv(out/'final/per_mixture_scores.csv');macro=pd.read_csv(out/'final/macro_scores.csv')
    val=pd.read_csv(out/'validation/macro_scores.csv')
    selected=list(dict.fromkeys(['Ideal_SLE',lock['selected_by_family']['temperature'],
        lock['selected_by_family']['activity'],lock['selected_by_family']['projected_nrtl']]))
    gallery=out/'figures';gallery.mkdir(exist_ok=True);links=[]
    systems=protocol['primary_test']+protocol['conditional_property_challenge']+protocol['cold_component_challenge']+protocol['legacy_external_challenge']
    for system in systems:
        fig,(ax,res)=plt.subplots(2,1,figsize=(11,8),layout='constrained',sharex=True,gridspec_kw=dict(height_ratios=[3,1]))
        for method,color in zip(selected,['black','tab:blue','tab:orange','tab:purple']):
            table=pd.read_csv(out/'final/predictions'/(slug(system)+'_'+method+'_curve.csv'))
            ax.plot(table.x1,table.stable_liquidus_K,c=color,lw=1.8,label=method)
            if method!='Ideal_SLE':
                ax.fill_between(table.x1,table.stable_lower_95_K,table.stable_upper_95_K,color=color,alpha=.09)
                for c in [0,1]:ax.plot(table.x1,table['branch_'+str(c)+'_K'],c=color,lw=.7,ls=':')
            g=point[point.system.eq(system)&point.model.eq(method)]
            res.scatter(g.x1,g.error_K,c=color,s=18,label=method)
        ref=reference_curve(ctx,system);ax.plot(ref.x1,ref.stable_liquidus_K,c='gray',ls='--',label='Code 11 LOCAL reference: 2 points per branch')
        raw=ctx['raw'][system];ax.scatter(raw.x1,raw.T_K,c='black',s=26,zorder=8,label='Withheld observations')
        res.axhline(0,c='black',lw=.7);role=point[point.system.eq(system)].role.iloc[0]
        ax.set(title=system+'\n'+role+'; validation-selected models; dotted lines are individual solid branches',ylabel='Temperature / K')
        res.set(xlabel='Stored component-1 mole fraction x1',ylabel='Prediction - withheld / K')
        for a in [ax,res]:a.grid(alpha=.2);a.set_xlim(0,1)
        ax.legend(fontsize=6);fig.savefig(gallery/(slug(system)+'_selected_phase.png'),dpi=130);plt.close(fig)
        links.append((system+' — selected-model SLE comparison',slug(system)+'_selected_phase.png'))
        fig,axes=plt.subplots(1,len(selected),figsize=(4.4*len(selected),4.8),layout='constrained',sharey=True)
        temperature=np.linspace(raw.T_K.min()-50,raw.T_K.max()+80,90)
        for ax,method in zip(axes,selected):
            t=pd.read_csv(out/'final/predictions'/(slug(system)+'_'+method+'_curve.csv'))
            xx,tt=np.meshgrid(t.x1,temperature);field=tt-t.stable_liquidus_K.to_numpy()[None,:]
            cf=ax.contourf(xx,tt,field,levels=np.linspace(-200,200,31),cmap='coolwarm',extend='both')
            ax.contour(xx,tt,field,levels=[0],colors='black');ax.scatter(raw.x1,raw.T_K,c='gray',s=14,edgecolors='white')
            ax.set(title=method,xlabel='Component-1 mole fraction',ylabel='Display T / K')
            fig.colorbar(cf,ax=ax,label='Display T - prediction / K')
        fig.suptitle(system+'\nPhase-boundary temperature gaps; not activity coefficients.',fontsize=10)
        image=slug(system)+'_temperature_gaps.png';fig.savefig(gallery/image,dpi=115);plt.close(fig);links.append((system+' — temperature-gap maps',image))
        candidates=per[per.system.eq(system)&per.information.eq('zero_mixture_labels')].model.tolist()
        fig,ax=plt.subplots(figsize=(12,7),layout='constrained')
        for method in candidates:
            t=pd.read_csv(out/'final/predictions'/(slug(system)+'_'+method+'_curve.csv'))
            ax.plot(t.x1,t.stable_liquidus_K,lw=1,label=method,alpha=.75)
        ax.scatter(raw.x1,raw.T_K,c='black',zorder=8,s=24)
        ax.set(title=system+' — all predeclared zero-shot candidates',xlabel='Component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
        ax.legend(fontsize=6,ncol=2);ax.grid(alpha=.2)
        image=slug(system)+'_all_candidates.png';fig.savefig(gallery/image,dpi=125);plt.close(fig);links.append((system+' — all candidates',image))
    write_index(gallery/'index.html','Held-out phase diagrams and all candidate curves',
        'Transfer methods see no target-mixture SLE labels. Code 11 is a local sparse reference, not ranked zero-shot. Property spread and conditional GP uncertainty are propagated with approximate model-generated intervals.',links)
    primary=per[per.role.eq('primary_test')&per.information.eq('zero_mixture_labels')]
    names=sorted(primary.model.unique());systems=protocol['primary_test'];rng=np.random.default_rng(20261201)
    indices=rng.integers(0,len(systems),size=(10000,len(systems)))
    matrix=np.array([[float(primary[primary.model.eq(n)&primary.system.eq(s)].RMSE_K.iloc[0]) for s in systems] for n in names])
    samples=matrix[:,indices].mean(axis=2);boot=[]
    for i,n in enumerate(names):
        boot.append(dict(model=n,macro_RMSE_K=float(np.mean(matrix[i])),
            bootstrap_lower_K=float(np.quantile(samples[i],.025)),bootstrap_upper_K=float(np.quantile(samples[i],.975))))
    pd.DataFrame(boot).to_csv(out/'primary_system_bootstrap.csv',index=False)
    np.savez_compressed(out/'primary_bootstrap_resamples.npz',indices=indices,models=np.array(names),macro_RMSE_samples=samples)
    secondary=[]
    for (model,role),g in point[point.information.eq('zero_mixture_labels')].groupby(['model','role']):
        e=g.central_property_prediction_K-g.observed_T_K
        secondary.append(dict(model=model,role=role,central_property_pooled_RMSE_K=float(np.sqrt(np.mean(e**2))),
            propagated_property_pooled_RMSE_K=float(np.sqrt(np.mean(g.error_K**2)))))
    pd.DataFrame(secondary).to_csv(out/'central_vs_propagated_property_scores.csv',index=False)
    generate_markdown(out,ctx,assigned,props,protocol,lock,val,macro,per,curves,pd.DataFrame(boot))

def md_table(df,columns=None):
    if columns is not None:df=df[columns]
    headers=list(df.columns)
    def cell(v):
        if pd.isna(v):return '—'
        return str(round(v,3)) if isinstance(v,(float,np.floating)) else str(v).replace('|','/')
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(cell(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))

def generate_markdown(out,ctx,assigned,props,protocol,lock,val,macro,per,curves,boot):
    quality=pd.read_csv(out/'inputs/mixture_quality_and_split.csv')
    primary=macro[macro.role.eq('primary_test')&macro.information.eq('zero_mixture_labels')].copy()
    primary=primary.merge(val[val.information.eq('zero_mixture_labels')][['model','validation_selection_score']],on='model',suffixes=('','_validation'))
    primary=primary.sort_values('validation_selection_score_validation')
    teachers=pd.read_csv(out/'final/NRTL_teacher_fit_summary.csv')
    ts=teachers.groupby('law').agg(mixtures=('system','size'),median_fit_RMSE_K=('stable_RMSE_K','median'),
        maximum_fit_RMSE_K=('stable_RMSE_K','max'),unsuccessful_optimizers=('selected_success',lambda x:int((~x).sum()))).reset_index()
    projection=pd.read_csv(out/'final/NRTL_projection_diagnostics.csv')
    ps=projection[projection.property_draw.ge(0)].groupby('model').agg(projections=('success','size'),
        optimizer_success_fraction=('success','mean'),median_projection_ln_gamma_RMSE=('projected_ln_gamma_RMSE','median'),bound_fraction=('at_bound','mean')).reset_index()
    coverage=pd.read_csv(out/'inputs/compound_coverage_v2.csv')
    text='# Retrospective assessment of mixture generalization\n\n'
    text+='## Scope and decision rule\n\nThis compares composition/partner experts fitted to SLE temperatures with GPs trained on NRTL-derived ln(activity coefficient) targets. Primary tests are new **binary pairs of known compounds**, with given pure properties and their source spreads. It does not establish transfer to new primary compounds. No GP predicts NRTL parameters directly.\n\n'
    text+='The validation-selected overall method, frozen before final refitting/test scoring, is **'+lock['overall_validation_choice']+'**. Family choices: '+str(lock['selected_by_family'])+'. The selection score is validation macro RMSE + 0.05 times mean branch downward excursion (K) + 50 times invalid stable-draw fraction. Missing point predictions receive a 1e6 score. Test outcomes do not alter this choice.\n\n'
    text+='## Qualification and splits\n\nFrozen historical ideal-mean descriptor temperature-GP diagnostics define eligibility: own RMSE <=2 K, stable RMSE <=3 K, at least two assigned points per branch, no >1 K competing overtop, and no observed-span negative slopes or reversals. These are model-based screening criteria, not proof of correct experimental phase labels. Code 11 optimizer warnings do not alone reject measurements.\n\n'
    text+=md_table(quality[['system','role','quality_eligible','own_branch_RMSE_K','stable_RMSE_K']])+'\n\n'
    text+='Primary test pure values use independently sourced selected properties. SLE-inferred fusion values remain explicitly flagged in training/validation and conditional challenges. This does not create a prospective blind test: eligibility used historical full-data fits and these systems were examined in previous analyses. The benchmark is **retrospective, quality-conditioned and conditional on the supplied property distributions**. Some training properties themselves derive from SLE, which can transmit empirical bias. An initial split and its pre-model property-provenance revision are preserved.\n\n'
    text+=md_table(coverage)+'\n\nEvery SLE point in a fitting mixture is used: assigned points in their branch likelihood and unknown minima in a max-of-two likelihood or local NRTL fit. No new solid labels are invented. Cold-compound, conditional-property and legacy challenges are separate from the primary four-system score.\n\n'
    text+='## Temperature GP methods\n\nEach compound has one expert across partners; inputs are its own fraction and partner identity or the existing molar-refractivity descriptor. Exact Matérn-5/2 Gaussian conditioning uses shared/private partner covariance. Residuals are multiplied by (1-x), enforcing the supplied pure melting endpoint for every partner. Predeclared candidates cover constant/ideal means, identity/descriptor sharing, pooled descriptor sharing, and a stronger length-scale prior. Descriptor scaling is training-only. Training-only minima/stability/intersection factors use a Gaussian EP approximation; monotonicity is not guaranteed. Temperature is not a feature.\n\n'
    text+='## NRTL-assisted activity route\n\nFresh local NRTL teachers use **only fitting mixtures**, all their SLE points, and given pure inputs. Two laws are evaluated: constant dimensionless tau and constant interaction energy, with alpha fixed at .3. Targets are ln(gamma) evaluated at actual training x,T. These are model-inferred quantities, not measurements; no dense pseudo-observation grid inflates the training set. Parameter-Jacobian covariance couples both component labels and is retained by joint Gaussian activity-GP conditioning. A separate teacher-discrepancy floor, minimum .03 ln(gamma), reflects teacher misfit. Hyperparameters use marginal expert likelihoods, followed by joint target conditioning.\n\n'
    text+='The activity GP uses (1-x)^2 times a latent GP, enforcing gamma=1 and zero first derivative at purity. Two outcomes are compared: direct SLE reconstruction from predicted activities, and projection onto one coupled NRTL parameter pair on a fixed target-data-free composition grid. The projected parameters then generate NRTL liquidus branches with the given pure properties. Temperature-dependent projection uses temperatures reconstructed from the GP activities, never withheld measured temperatures. These targets follow one-dimensional paths and do not identify a full gamma(x,T) surface. Projection distortion and parameter-bound/solver flags remain visible.\n\n'
    text+='## Uncertainty treatment\n\nPrimary scores include **64 shared positive lognormal compound-property draws**, preserving available source means/SDs. A compound draw is common across its mixtures and methods. Tm/Hfus priors are independent where source covariance is unavailable. Missing source SD stays unassigned and that value is fixed conditionally. The supplied property distributions are not updated using target-mixture SLE data. Training NRTL teachers are refitted for each property draw.\n\n'
    text+='Temperature GP residuals are reconditioned for each draw with central empirical-Bayes hyperparameters and Gaussian phase sites frozen. Activity targets are regenerated with central kernel and teacher-covariance approximations frozen. Two antithetic GP paths per property draw give 128 joint curves. Thus this is **modular propagated-input and conditional model uncertainty**, not full Bayesian or MCMC inference. Intervals are approximate model-generated prediction envelopes. Training noise retains reported scale, assumed extra 2 K SD and separate .1 K nugget. Observed-temperature coverage adds observation noise. The half-versus-full property-draw mean-change diagnostic reveals Monte Carlo sensitivity; large values limit confidence in rankings.\n\n'
    text+='## Validation and locked choices\n\n'+md_table(val.sort_values(['information','validation_selection_score']),['model','family','information','macro_RMSE_K','mean_rebound_K','invalid_draw_fraction','validation_selection_score'])+'\n\n'
    text+='## Primary held-out performance\n\nSystems are weighted equally (macro). Rows follow validation-selection order, not favorable test ordering. This is a workflow comparison with different architectures and model priors, not a one-hyperparameter ablation.\n\n'
    text+=md_table(primary,['model','family','macro_RMSE_K','macro_MAE_K','coverage_95','mean_interval_width_K','mean_CRPS_K','invalid_draw_fraction','mean_rebound_K'])+'\n\n'
    chosen=primary[primary.model.eq(lock['overall_validation_choice'])].iloc[0];best=primary.sort_values('macro_RMSE_K').iloc[0]
    text+='The validation-selected method has primary macro RMSE **'+str(round(chosen.macro_RMSE_K,2))+' K**. The lowest descriptive test macro RMSE is '+str(round(best.macro_RMSE_K,2))+' K for '+best.model+'. That test outcome does not change selection.\n\n'
    text+=md_table(boot.sort_values('macro_RMSE_K'))+'\n\nThe paired bootstrap resamples only four chemical systems. It describes sensitivity to this small chosen panel, not a population-generalization guarantee or independent validation. Resampling indices and draws are saved. Pointwise observations within one mixture are correlated.\n\n'
    text+='## Mixture-level outcomes and challenges\n\n'+md_table(per[per.model.isin([lock['overall_validation_choice'],*lock['selected_by_family'].values(),'Ideal_SLE','Code11_local_2pt_per_branch'])],
        ['system','role','model','information','RMSE_K','coverage_95','mean_interval_width_K','mean_rebound_K'])+'\n\n'
    text+='Code 11 uses two selected target-mixture SLE points per branch. It is a **local few-shot reference**, never ranked as a zero-shot method or considered for selection. Its historical optimizer/covariance flags remain in the input context. No target labels enter any transfer method or NRTL projection. No test-mixture NRTL oracle supplies training labels.\n\n'
    text+='## Teacher quality and projection distortion\n\n'+md_table(ts)+'\n\n'+md_table(ps)+'\n\n'
    text+='A close local temperature GP does not ensure an accurate NRTL teacher. Fixed alpha, limited temperature dependence, empirical pure fusion inputs and local parameter ambiguity can bias activity targets. Direct-activity SLE is a control for the additional NRTL projection distortion. Smoother curves need not have smaller withheld errors. The local teacher covariance is approximate; these inferred activities are not experimentally validated activity measurements.\n\n'
    text+='## Implications for method choice and a paper\n\nBase a method decision on the validation-locked choice, all primary mixture outcomes, uncertainty coverage/width, teacher/projection bias, and branch anomalies. If the chosen method performs poorly on test, report that failure rather than reselecting on the same test panel. Preserve unsuccessful methods and exclusions. Good retrospective performance can motivate a method for this dataset and prospective experiments, but cannot establish universal superiority, accurate activities, or blind prediction for entirely new borohydride primary compounds. Such compounds need their own branch data or a different cross-compound model. The cold-compound case uses an explicit thermodynamic prior fallback for the untrained expert.\n\n'
    text+='Independent held-out measurements and more chemical systems are required before a strong journal claim. This evidence package is intended to make that limitation and the method tradeoffs reviewable, not to manufacture a preferred conclusion.\n\n'
    text+='## Reproduction and artifacts\n\nRun Python on data_processing/run_mixture_generalization_assessment.py with --output '+str(out.relative_to(ROOT))+' and --workers 2 from Eutectics. Protocol/selection hashes, fit-data audits, teacher caches, shared property draws, source snapshots and package versions are saved. Source workbooks are unchanged. Central-property-only scores are secondary; primary scores include supplied spread.\n\n'
    text+='- [Held-out plots](figures/index.html)\n- [Primary and challenge scores](final/macro_scores.csv)\n- [All point predictions](final/point_predictions.csv)\n- [Teacher fits](final/NRTL_teacher_fit_summary.csv)\n- [NRTL projection diagnostics](final/NRTL_projection_diagnostics.csv)\n- [Protocol](protocol.json)\n- [Selection lock](selection_lock.json)\n- [Central versus propagated properties](central_vs_propagated_property_scores.csv)\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    write_index(out/'index.html','Retrospective mixture-generalization assessment',
        'Validation-locked choices, supplied property spread, known-compound primary holdouts and separate challenges. No target SLE labels enter transfer predictions.',
        [('Markdown report','REPORT.md'),('Held-out plots','figures/index.html'),('Final scores','final/macro_scores.csv'),('Protocol','protocol.json'),('Selection lock','selection_lock.json')])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();out=args.output.resolve();protocol=json.loads((out/'protocol.json').read_text())
    ctx,assignments,assigned,props=get_properties()
    _,drawtable=property_draws(props);drawtable.to_csv(out/'inputs/shared_property_draws.csv',index=False)
    sourcefiles=[ROOT/'data/input/mixture_literature.xlsx',ROOT/'data/input/pure_component_literature.xlsx',ROOT/'data/input/pure_component_literature_averaged.xlsx']
    before={str(p.relative_to(ROOT)):digest(p) for p in sourcefiles}
    manifest=dict(protocol_sha256=digest(out/'protocol.json'),source_hashes=before,configs=CONFIGS,teacher_laws=LAWS,
        property_draws=NPROP,GP_paths_per_property=2,phase_uncertainty='Frozen hyperparameter/phase-site modular propagation; teachers refit under shared property draws; covariance approximation frozen centrally',
        given_property_spread_in_primary_scores=True)
    if (out/'run_manifest.json').exists() and json.loads((out/'run_manifest.json').read_text())!=manifest:
        raise ValueError('Study configuration changed; use a new output folder')
    dump(out/'run_manifest.json',manifest)
    train=protocol['train'];dev=train+protocol['validation']
    target=protocol['primary_test']+protocol['conditional_property_challenge']+protocol['cold_component_challenge']+protocol['legacy_external_challenge']
    if set(train)&set(protocol['validation']) or set(dev)&set(target):raise ValueError('Split overlap')
    coverage=[]
    for phase,ss,tt in [('validation',train,protocol['validation']),('final',dev,target)]:
        for system in tt:
            for c in [0,1]:
                key=ctx['metadata'][(system,c)]['primary_key'];p=props[key]
                count=assigned[assigned.system.isin(ss)&assigned.primary_key.eq(key)].system.nunique()
                coverage.append(dict(phase=phase,system=system,component_index=c,compound=p['component_name'],
                    training_partners=int(count),seen_compound=bool(count),Tm_source=p['Tm_source_type'],
                    Hfus_contains_SLE_estimate=p['Hfus_contains_explicit_SLE_estimate']))
    pd.DataFrame(coverage).to_csv(out/'inputs/compound_coverage_v2.csv',index=False)
    if not (out/'selection_lock.json').exists():
        _,_,_,macro=run_stage(out,'validation',train,protocol['validation'],ctx,assignments,assigned,props,args.workers)
        lock=select_models(out,macro)
    else:
        lock=json.loads((out/'selection_lock.json').read_text())
        if lock['protocol_sha256']!=digest(out/'protocol.json'):raise ValueError('Selection protocol mismatch')
    print('SELECTION LOCKED',lock['selected_by_family'],flush=True);lock_hash=digest(out/'selection_lock.json')
    run_stage(out,'final',dev,target,ctx,assignments,assigned,props,args.workers)
    if digest(out/'selection_lock.json')!=lock_hash:raise ValueError('Selection changed after test')
    plots_and_report(out,ctx,assigned,props,protocol,lock)
    after={str(p.relative_to(ROOT)):digest(p) for p in sourcefiles}
    dump(out/'source_preservation.json',dict(before=before,after=after,workbooks_unchanged=before==after))
    import scipy,gpytorch
    dump(out/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,gpytorch=gpytorch.__version__))
    files=['models/mixture_transfer_assessment.py','data_processing/run_mixture_generalization_assessment.py','models/uncertain_nrtl_sle.py',
        'models/component_liquidus_experts.py','data_processing/run_component_expert_study.py','data_processing/run_partner_sharing_study.py','data_processing/run_mixture_temperature_noise.py']
    hashes={}
    for f in files:
        p=out/'source_snapshot'/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,p);hashes[f]=digest(p)
    dump(out/'source_snapshot/hashes.json',hashes)
    dump(out/'COMPLETED.json',dict(primary_test_mixtures=len(protocol['primary_test']),validation_mixtures=len(protocol['validation']),
        training_mixtures_before_validation=len(train),final_training_mixtures=len(dev),challenge_mixtures=len(target)-len(protocol['primary_test']),
        protocol_sha256=digest(out/'protocol.json'),selection_sha256=lock_hash,source_workbooks_unchanged=before==after))
    print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
