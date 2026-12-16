"""Conditional Code 11 seven-parameter NRTL fits on retained dense SLE data.

Uses the unchanged reference fitting function. No uncertainty is fitted or sampled.
The historical sparse GP benchmark and prior uncertain NRTL outputs stay immutable.
"""
import argparse, contextlib, hashlib, io, json, multiprocessing, shutil, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'reference/ACAL/Code'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from lib import thermoAux as upstream
from data_processing.refit_nrtl_without_minima import setup
from data_processing.run_partner_sharing_study import slug, dump, write_index, reference_curve, HOLDOUT
from data_processing.run_mixture_generalization_assessment import md_table
from models.uncertain_nrtl_sle import log_gamma_own

R=8.31446
BASE=ROOT/'data/output/20261202/source_only_uncertainty_comparison/02_source_only_uncertainty/nrtl'
PARAMETERS=['a12','b12','c12','a21','b21','c21','alpha']

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def ln_gamma(parameters,x1,T,component):
    a,b,c,d,e,f,alpha=np.asarray(parameters)
    tau12=(a+1e-3*b*T+1e-5*c*T*T)/(R*T)
    tau21=(d+1e-3*e*T+1e-5*f*T*T)/(R*T)
    own=np.asarray(x1) if component==0 else 1-np.asarray(x1)
    aa,bb=(tau12,tau21) if component==0 else (tau21,tau12)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        lx=np.log(own);ly=np.log1p(-own)
        d21=np.logaddexp(lx,ly-alpha*bb)
        d12=np.logaddexp(ly,lx-alpha*aa)
        value=bb*np.exp(2*(ly-alpha*bb-d21))+aa*np.exp(2*ly-alpha*aa-2*d12)
    return np.where(own==1.,0.,value)

def branch_curves(parameters,pure,x,observed_T):
    """Find roots over 1--5000 K; follow the nearest root from each pure endpoint.

    This root enumeration replaces only the display solver, not the original fit.
    All multiple roots and invalid regions are exported, never replaced with zero.
    """
    lo=max(1.,min(observed_T.min(),min(p['Tm_K'] for p in pure))-100.)
    hi=min(5000.,max(observed_T.max(),max(p['Tm_K'] for p in pure))+200.)
    grid=np.unique(np.concatenate([np.geomspace(1.,5000.,501),np.linspace(lo,hi,501),[p['Tm_K'] for p in pure]]))
    branches=np.full((2,len(x)),np.nan);counts=np.zeros((2,len(x)),dtype=int)
    absent=np.zeros((2,len(x)),dtype=bool)
    allroots=[];selected=[]
    for component in [0,1]:
        own=x if component==0 else 1-x
        tm=pure[component]['Tm_K'];h=pure[component]['Hfus_J_per_mol']
        def fun(xx,t):
            v=xx if component==0 else 1-xx
            return np.log(v)+ln_gamma(parameters,xx,t,component)+h/R*(1/t-1/tm)
        with np.errstate(divide='ignore',invalid='ignore'):
            fg=fun(x[:,None],grid[None,:])
        order=range(len(x)-1,-1,-1) if component==0 else range(len(x))
        previous=tm
        for i in order:
            if own[i]==0: continue
            if own[i]==1:
                branches[component,i]=tm;counts[component,i]=1
                allroots.append(dict(component_index=component,x1=float(x[i]),T_K=tm,selected=True,pure_endpoint=True))
                continue
            ids=np.flatnonzero(np.isfinite(fg[i,:-1])&np.isfinite(fg[i,1:])&(np.signbit(fg[i,:-1])!=np.signbit(fg[i,1:])))
            roots=[]
            for k in ids:
                try: roots.append(float(brentq(lambda t:float(fun(x[i],t)),grid[k],grid[k+1],xtol=1e-9)))
                except (ValueError,RuntimeError): pass
            roots.extend(float(grid[k]) for k in np.flatnonzero(np.isfinite(fg[i])&(np.abs(fg[i])<1e-12)))
            roots=sorted(set(round(v,8) for v in roots))
            counts[component,i]=len(roots)
            if not roots:
                absent[component,i]=bool(np.isfinite(fg[i]).all() and (fg[i]<0).all())
                continue
            value=min(roots,key=lambda v:abs(v-previous));branches[component,i]=value;previous=value
            for v in roots:
                allroots.append(dict(component_index=component,x1=float(x[i]),T_K=v,selected=v==value,pure_endpoint=False))
            step=max(1e-5,1e-6*value)
            slope=float((fun(x[i],value+step)-fun(x[i],value-step))/(2*step))
            selected.append(dict(component_index=component,x1=float(x[i]),T_K=value,closure=float(fun(x[i],value)),root_count=len(roots),dF_dT_per_K=slope))
    candidate=branches.copy();candidate[absent]=-np.inf;candidate[0,x==0]=-np.inf;candidate[1,x==1]=-np.inf
    stable=np.maximum(candidate[0],candidate[1]);stable[~np.isfinite(stable)]=np.nan
    displayed=np.where(np.isfinite(branches)&(branches>=stable[None,:]-1e-7),branches,np.nan)
    table=pd.DataFrame(dict(x1=x,full_branch0_K=branches[0],full_branch1_K=branches[1],
        displayed_branch0_K=displayed[0],displayed_branch1_K=displayed[1],stable_liquidus_K=stable,
        root_count0=counts[0],root_count1=counts[1],undersaturated_no_root0=absent[0],undersaturated_no_root1=absent[1]))
    return table,pd.DataFrame(allroots),pd.DataFrame(selected)

def fit_one(payload):
    folder,system,frame,pure,raw,excluded,seed=payload
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    xs=[];ys=[];targets=[]
    for component in [0,1]:
        p=pure[component];prop=[p['component_name'],p['Tm_K'],p['Hfus_J_per_mol'],0.,0.]
        g=pd.DataFrame(frame);g=g[g.component_index.eq(component)]
        x=g[['x1','T_K']].to_numpy();y=upstream.get_Gammas_from_SLE(x,prop,component+1)[:,2:3]
        xs.append(x);ys.append(y)
        g=g.copy();g['gamma_inferred_fixed_pure']=y[:,0];targets.append(g)
    targets=pd.concat(targets,ignore_index=True);targets.to_csv(folder/'fitting_activity_coefficients.csv',index=False)
    recordpath=folder/'fit.json'
    if recordpath.exists():
        record=json.loads(recordpath.read_text());parameters=np.asarray(record['parameters'])
    else:
        np.random.seed(seed);start=time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            parameters_frame,result=upstream.NRTL_Binary_fit(xs[0],ys[0],xs[1],ys[1],[p['component_name'] for p in pure])
        parameters=np.asarray(result.x)
        record=dict(system=system,seed=seed,parameters=parameters.tolist(),parameter_names=PARAMETERS,
            success=bool(result.success),message=str(result.message),status=int(result.status),
            objective_half_gamma_SSE=float(result.fun),nfev=int(result.nfev),nit=int(result.nit),
            runtime_seconds=time.monotonic()-start,warnings=sorted(set(str(w.message) for w in caught)),
            function='Unchanged reference/ACAL/Code/lib/thermoAux.py:NRTL_Binary_fit',
            initialization='One upstream random scalar shared by six coefficients; initial alpha=0 outside [0.1,0.6], clipped by SciPy',
            uncertainty='Conditional deterministic fit; fixed supplied central pure properties; no posterior')
        dump(recordpath,record);parameters_frame.to_csv(folder/'upstream_parameter_table.csv',index=False)
    predictions=[]
    for c,g in targets.groupby('component_index'):
        c=int(c);pred=np.array([upstream.NRTL_Binary_getGamma(pd.read_csv(folder/'upstream_parameter_table.csv'),float(row.x1),float(row.T_K))[c] for row in g.itertuples()])
        a=g.copy();a['gamma_NRTL_at_observed_T']=pred;a['gamma_residual']=pred-a.gamma_inferred_fixed_pure
        predictions.append(a)
    targets=pd.concat(predictions,ignore_index=True);targets.to_csv(folder/'gamma_fit_residuals.csv',index=False)
    raw=pd.DataFrame(raw);excluded=pd.DataFrame(excluded)
    xx=np.unique(np.r_[np.linspace(0,1,401),raw.x1.to_numpy()])
    phase,allroots,closure=branch_curves(parameters,pure,xx,raw.T_K.to_numpy())
    phase.to_csv(folder/'phase_curves.csv',index=False);allroots.to_csv(folder/'all_temperature_roots.csv',index=False)
    closure.to_csv(folder/'selected_root_closures.csv',index=False)
    # Also retain the exact upstream temperature-solver output, including any zeros.
    props=[[p['component_name'],p['Tm_K'],p['Hfus_J_per_mol'],0.,0.] for p in pure]
    upstream_table=pd.read_csv(folder/'upstream_parameter_table.csv')
    funcs=[lambda x,t,c=c:upstream.NRTL_Binary_getGamma(upstream_table,x,t)[c] for c in [0,1]]
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter('always')
        original,_=upstream.compute_Tx_SLE_Binary(funcs,*props,x1_range=np.linspace(0,1,101))
    pd.DataFrame(original,columns=['x1','upstream_T_K']).to_csv(folder/'upstream_solver_unmodified.csv',index=False)
    record['upstream_solver_warnings']=sorted(set(str(w.message) for w in caught))
    record['upstream_solver_nonpositive_grid_points']=int((original[:,1]<=0).sum())
    t=np.linspace(max(1.,min(raw.T_K.min(),min(p['Tm_K'] for p in pure))-10),max(raw.T_K.max(),max(p['Tm_K'] for p in pure))+10,201)
    a,b,c,d,e,f,alpha=parameters
    dg12=a+1e-3*b*t+1e-5*c*t*t;dg21=d+1e-3*e*t+1e-5*f*t*t
    pd.DataFrame(dict(T_K=t,tau12=dg12/(R*t),tau21=dg21/(R*t),delta_g12_J_mol=dg12,delta_g21_J_mol=dg21,alpha=alpha)).to_csv(folder/'parameter_functions.csv',index=False)
    scores=[];pointrows=[]
    phase_lookup=phase.set_index('x1');excluded_rows=set(excluded.source_row)
    for _,row in raw.iterrows():
        q=phase_lookup.loc[row.x1];source_row=int(row['Source Row']);fit=targets[targets.source_row.eq(source_row)]
        component=None if fit.empty else int(fit.iloc[0].component_index)
        own=np.nan if component is None else q['full_branch'+str(component)+'_K']
        pointrows.append(dict(system=system,source_row=source_row,x1=row.x1,T_observed_K=row.T_K,
            group='excluded_minimum_observations' if source_row in excluded_rows else 'retained_fit_observations',
            component_index=component,T_stable_K=q.stable_liquidus_K,T_assigned_branch_K=own,
            stable_residual_K=q.stable_liquidus_K-row.T_K,assigned_residual_K=own-row.T_K))
    points=pd.DataFrame(pointrows);points.to_csv(folder/'temperature_residuals.csv',index=False)
    for group,g in points.groupby('group'):
        error=g.stable_residual_K.to_numpy();own=g.assigned_residual_K.to_numpy()
        scores.append(dict(system=system,group=group,n_points=len(g),n_finite=int(np.isfinite(error).sum()),
            RMSE_K=float(np.sqrt(np.mean(error**2))) if np.isfinite(error).all() else None,
            finite_only_RMSE_K=float(np.sqrt(np.nanmean(error**2))) if np.isfinite(error).any() else None,
            assigned_branch_RMSE_K=float(np.sqrt(np.mean(own**2))) if np.isfinite(own).all() else None,
            max_abs_error_K=float(np.max(np.abs(error))) if np.isfinite(error).all() else None))
    record.update(n_retained_points=len(targets),n_parameters=7,fewer_points_than_parameters=len(targets)<7,
        alpha_at_bound=bool(min(abs(alpha-.1),abs(alpha-.6))<1e-5),
        coefficient_near_bound=bool(np.any(np.abs(parameters[:6])>999990)),
        multi_root_component_grid_points=int(((phase.root_count0>1).sum()+(phase.root_count1>1).sum())),
        missing_selected_branch_grid_points=int(phase.full_branch0_K.isna().sum()+phase.full_branch1_K.isna().sum()-2),
        missing_stable_grid_points=int(phase.stable_liquidus_K.isna().sum()),
        undersaturated_no_root_component_grid_points=int(phase.undersaturated_no_root0.sum()+phase.undersaturated_no_root1.sum()),
        selected_roots_with_nonnegative_dF_dT=int((closure.dF_dT_per_K>=0).sum()),
        gamma_RMSE=float(np.sqrt(np.mean(targets.gamma_residual.to_numpy()**2))),
        max_selected_root_closure=float(closure.closure.abs().max()))
    dump(recordpath,record)
    print('FITTED',system,'success',record['success'],'gamma_RMSE',record['gamma_RMSE'],'missing_phase',record['missing_stable_grid_points'],flush=True)
    return record,scores

def render(out,ctx,props,model,omitted,records,scores):
    plots=out/'phase_diagrams';plots.mkdir(exist_ok=True);links=[];comparison=[]
    prior={name:pd.read_csv(BASE/name/'fit_and_excluded_point_scores.csv') for name in ['01_constant_tau','02_constant_energy']}
    scores=pd.DataFrame(scores)
    for system in model.systems:
        folder=out/'mixtures'/slug(system);phase=pd.read_csv(folder/'phase_curves.csv');funcs=pd.read_csv(folder/'parameter_functions.csv')
        gamma=pd.read_csv(folder/'gamma_fit_residuals.csv');record=records[system];p=record['parameters']
        pure=[props[ctx['metadata'][(system,c)]['primary_key']] for c in [0,1]]
        raw=ctx['raw'][system];ex=omitted[omitted.system.eq(system)];keep=~raw['Source Row'].isin(ex.source_row)
        ss=scores[scores.system.eq(system)];ret=ss[ss.group.eq('retained_fit_observations')].iloc[0]
        fig=plt.figure(figsize=(16,13),layout='constrained');grid=fig.add_gridspec(4,2,height_ratios=[3,1.2,1.5,1.5]);left=fig.add_subplot(grid[0,0]);right=fig.add_subplot(grid[0,1],sharey=left)
        for c,color in [(0,'tab:orange'),(1,'tab:green')]:
            left.plot(phase.x1,phase['displayed_branch'+str(c)+'_K'],color=color,lw=2,label=pure[c]['component_name']+' solid')
        teacher=reference_curve(ctx,system)
        left.plot(teacher.x1,teacher.stable_liquidus_K.where(teacher.stable_liquidus_K>0),c='gray',ls=':',lw=1,label='Preserved sparse Code 11 GP benchmark')
        original=pd.read_csv(folder/'upstream_solver_unmodified.csv')
        left.plot(original.x1,original.upstream_T_K.where(original.upstream_T_K>0),color='tab:red',ls=':',lw=1.2,label='Same fit: original Code 11 SLE solver (zeros omitted)')
        right.plot(phase.x1,phase.stable_liquidus_K,c='tab:blue',lw=2,label='Fixed properties: Code 11 seven-parameter NRTL')
        for name,label,color in [('01_constant_tau','Uncertain pure: constant tau','tab:orange'),('02_constant_energy','Uncertain pure: constant energy','tab:green')]:
            before=pd.read_csv(BASE/name/'curves'/(slug(system)+'_phase.csv'))
            right.plot(before.x1,before.stable_liquidus_K,color=color,ls='--',label=label)
            old=prior[name];old=old[old.system.eq(system)&old.group.eq('retained_fit_observations')].iloc[0]
            comparison.append(dict(system=system,method=name,RMSE_K=old.RMSE_K,n_points=old.n_points,n_finite=old.n_finite))
        comparison.append(dict(system=system,method='fixed_code11_7_parameters',RMSE_K=ret.RMSE_K,n_points=ret.n_points,n_finite=ret.n_finite))
        for ax in [left,right]:
            ax.scatter(raw.loc[keep,'x1'],raw.loc[keep,'T_K'],c='black',s=24,zorder=8,label='Retained fitting points')
            ax.scatter(ex.x1,ex.T_K,c='red',marker='X',s=65,zorder=9,label='Excluded observed minimum')
            ax.scatter([0,1],[pure[1]['Tm_K'],pure[0]['Tm_K']],marker='D',s=35,facecolors='white',edgecolors='black',label='Fixed pure melting points')
            ax.set(xlabel='Stored component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=6.5)
        left.set_title('Fixed-property Code 11 NRTL: retained-point RMSE '+('unavailable' if pd.isna(ret.RMSE_K) else f'{ret.RMSE_K:.2f} K'))
        right.set_title('Comparison with latest source-only uncertain NRTL\nDifferent parameterization and objective; descriptive fits')
        ax=fig.add_subplot(grid[1,0]);ax.axis('off')
        text='Code 11 parameters (component order as title):\n'+'\n'.join(f'{k}={v:.7g}' for k,v in zip(PARAMETERS,p))
        ax.text(.01,.98,text,va='top',fontsize=8.5,family='monospace')
        ax=fig.add_subplot(grid[1,1]);ax.axis('off')
        text='Fixed supplied central properties:\n'+'\n'.join(f'{i+1}: Tm={q["Tm_K"]:.4g} K; Hfus={q["Hfus_J_per_mol"]:.6g} J/mol' for i,q in enumerate(pure))
        text+=f'\nOptimizer success: {record["success"]}; gamma RMSE: {record["gamma_RMSE"]:.4g}\nRetained observations: {record["n_retained_points"]}; fitted parameters: 7\nMultiple-root locations: {record["multi_root_component_grid_points"]}; missing phase grid points: {record["missing_stable_grid_points"]}\nNo uncertainty bands: all pure values fixed conditionally.'
        ax.text(.01,.98,text,va='top',fontsize=8.5,family='monospace')
        for col,fields,ylabel in [(0,['tau12','tau21'],'Dimensionless interaction parameter'),(1,['delta_g12_J_mol','delta_g21_J_mol'],'Interaction energy difference / (J/mol)')]:
            ax=fig.add_subplot(grid[2,col])
            for field in fields:ax.plot(funcs.T_K,funcs[field],label=field)
            ax.set(xlabel='Temperature / K',ylabel=ylabel);ax.grid(alpha=.2);ax.legend(fontsize=8)
        for c in [0,1]:
            ax=fig.add_subplot(grid[3,c]);g=gamma[gamma.component_index.eq(c)]
            ax.scatter(g.x_i,g.gamma_inferred_fixed_pure,c='black',s=27,label='Direct SLE, fixed pure properties')
            ax.scatter(g.x_i,g.gamma_NRTL_at_observed_T,c='tab:blue',marker='x',s=40,label='Code 11 NRTL at observed T')
            ax.scatter([1],[1],marker='D',facecolors='white',edgecolors='black',label='Pure limit (automatic in NRTL)')
            ax.set(xlabel='Own-component mole fraction',ylabel='Activity coefficient gamma',title=pure[c]['component_name']);ax.grid(alpha=.2);ax.legend(fontsize=7)
        warnings_text=(' [OPTIMIZER DID NOT CONVERGE]' if not record['success'] else '')
        if record['multi_root_component_grid_points']:warnings_text+=' [MULTIPLE TEMPERATURE ROOTS: inspect CSV]'
        fig.suptitle(system+'\nComponent 1: '+pure[0]['component_name']+'; component 2: '+pure[1]['component_name']+'\nConditional local fits; sub-liquidus continuations hidden; no held-out-system prediction'+warnings_text,fontsize=11)
        filename=slug(system)+'.png';fig.savefig(plots/filename,dpi=135);plt.close(fig);links.append((system,filename))
    write_index(plots/'index.html','Fixed-property Code 11 NRTL phase diagrams','Thirty dense local fits; same retained observations and minimum exclusions as the latest uncertain fits. Parameters, temperature functions and gamma residuals appear beneath each phase diagram.',links)
    comparison=pd.DataFrame(comparison);comparison.to_csv(out/'comparison_scores.csv',index=False)
    wide=comparison.pivot(index='system',columns='method',values='RMSE_K').sort_values('fixed_code11_7_parameters')
    wide.to_csv(out/'mixture_ranking.csv')
    fig,ax=plt.subplots(figsize=(13,12),layout='constrained')
    y=np.arange(len(wide))
    for delta,(column,label,color) in zip([-.22,0,.22],[('fixed_code11_7_parameters','Fixed Code 11, seven parameters','tab:blue'),('01_constant_tau','Uncertain, two constant taus','tab:orange'),('02_constant_energy','Uncertain, two constant energies','tab:green')]):
        ax.scatter(wide[column],y+delta,label=label,color=color,s=26)
    ax.set_yticks(y,wide.index,fontsize=7);ax.invert_yaxis();ax.set(xlabel='Retained-point stable-liquidus RMSE / K',title='Dense local-fit comparison: same retained observations\nParameterization, objective and pure-property treatment differ');ax.grid(axis='x',alpha=.2);ax.legend(fontsize=9)
    fig.savefig(out/'RMSE_comparison.png',dpi=150);plt.close(fig)
    summary=[]
    for method,g in comparison.groupby('method'):
        valid=g[g.n_finite.eq(g.n_points)&g.RMSE_K.notna()]
        summary.append(dict(method=method,complete_mixtures=len(valid),total_mixtures=len(g),mean_mixture_RMSE_K=valid.RMSE_K.mean(),median_mixture_RMSE_K=valid.RMSE_K.median(),pooled_RMSE_K=np.sqrt(np.average(valid.RMSE_K**2,weights=valid.n_points)) if len(valid) else np.nan,mixtures_RMSE_at_most_3K=int((valid.RMSE_K<=3).sum())))
    summary=pd.DataFrame(summary);summary.to_csv(out/'summary.csv',index=False)
    common=wide.dropna().index
    paired=comparison[comparison.system.isin(common)].groupby('method').agg(n_mixtures=('system','size'),mean_mixture_RMSE_K=('RMSE_K','mean'),median_mixture_RMSE_K=('RMSE_K','median')).reset_index()
    paired.to_csv(out/'matched_complete_mixture_summary.csv',index=False)
    report='# Fixed-property Code 11 NRTL fits\n\n'
    report+='## Scope and fitting method\n\nThirty previously modeled mixtures use the same 253 retained, branch-assigned observations as the latest source-only NRTL comparison. The same 30 observed minima remain excluded; the designated legacy held-out system remains unfitted. This is an in-sample local-fit diagnostic, not cross-mixture validation. Historical branch assignments and some pure-property estimates use the full literature data, so the excluded minima are not a pristine blind holdout.\n\n'
    report+='The unchanged upstream `NRTL_Binary_fit` is called once per mixture with a recorded random seed (42 plus sorted mixture index). It minimizes half the summed raw-gamma squared error using bounded Nelder-Mead, the original random shared starting coefficient and initial alpha=0. The initial alpha lies outside [0.1,0.6]; SciPy clips it and emits the recorded upstream warning. Six coefficients have bounds +/-1e6. Upstream maximum iterations is 1e9; actual iteration counts and optimizer outcomes are retained. No multi-start selection or additional priors are introduced.\n\n'
    report+='The equations are delta_g12(T)=a12+1e-3*b12*T+1e-5*c12*T^2 and the analogous 21 equation; tau_ij=delta_g_ij/(R*T), R=8.31446 J/(mol K), alpha fitted in [0.1,0.6]. delta_g is in J/mol; stored b and c multiply the explicit numerical scale factors, with T in K. These interaction energies are distinct from fusion enthalpies. All seven parameters are printed below each figure and exported with component ordering.\n\n'
    report+='Pure Tm and Hfus are fixed at the supplied selected central values, not a previous posterior MAP. Supplied pure spreads, mixture uncertainty metadata and provenance remain in the exported inputs but are deliberately unused by this unweighted conditional fit. Gamma labels are inferred from SLE at observed T under immiscible pure solids, simple eutectic equilibrium and negligible heat-capacity correction; they are not measured activities. No solid-transition data are supplied in the current curated property interface, so Tss=Hss=0, consistent with the current comparison workflow. This run adds no arbitrary uncertainty, confidence intervals or GP fits.\n\n'
    report+='## Summary\n\n'+md_table(summary)+'\n\n'
    report+='Summary means above include only mixtures with every retained temperature prediction available; missing predictions are not assigned zero error. The matched table below uses the same fully predicted mixture subset for all three methods.\n\n'+md_table(paired)+'\n\n'
    report+='## Reading the phase diagrams\n\nOnly the dominant branches are shown; sub-liquidus continuations remain in CSVs. For reliable display without zero-temperature placeholders, roots are bracketed on a mixed 1--5000 K grid and continued by nearest temperature from each fixed pure endpoint. Multiple temperature roots, missing roots, selected-root temperature slopes and closure residuals are exported. A component that is undersaturated at every scanned temperature and has no root does not mask a finite liquidus of the other component. If neither component has a root, the phase curve remains missing. This classification applies only over the scanned domain. This enumerates sign-changing roots; a tangential root between grid nodes can still be missed. An unresolved stable liquidus is a gap, never zero. Selected roots with nonnegative dF/dT do not have the usual local melting-on-heating direction and are explicitly counted; their physical interpretation is unresolved. The exact original 101-point upstream temperature solver is also run and saved separately, including its zeros and warnings, for traceability. Root-selection ambiguity or multiple roots is not repaired by forcing a preferred shape. Physical validity outside measured temperatures is not established.\n\n'
    report+='## Comparison limits\n\nThe orange/green curves are the latest source-only uncertain two-parameter NRTL fits (no extra 2 K mixture SD). The new blue curve differs in seven-versus-two parameter flexibility, gamma-versus-temperature loss, fixed-versus-uncertain pure properties and optimizer. Any improvement cannot be attributed to fixing properties alone. The preserved sparse Code 11 GP benchmark is shown contextually on the left and uses fewer points; it is not a matched-data competitor.\n\n'
    report+='Seven coefficients can be weakly identified even with more than seven observations because x and T vary together along each branch. A converged fit is not proof of unique parameters, credible extrapolation or valid uncertainty. The single original start can also select a local optimum. Large coefficients, alpha bounds, additional roots and poor SLE reproduction must remain visible. A fair uncertainty ablation would retain this seven-parameter law, data and likelihood while changing only property uncertainty; that is not the current experiment.\n\n'
    report+='[Phase diagrams and fitted parameters](phase_diagrams/index.html) | [Mixture ranking](mixture_ranking.csv) | [Summary figure](RMSE_comparison.png)\n\n'+md_table(wide.reset_index())+'\n'
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    write_index(out/'index.html','Fixed-property Code 11 NRTL comparison','Original seven-parameter fitting routine; supplied central pure values fixed; same 253 retained observations and 30 excluded minima.',[('Phase diagrams, parameters and functions','phase_diagrams/index.html'),('Report and limitations','REPORT.md'),('RMSE comparison figure','RMSE_comparison.png'),('Mixture ranking','mixture_ranking.csv'),('Fit status and diagnostics','fit_diagnostics.csv'),('Fixed pure properties with provenance','inputs/fixed_pure_properties.csv')])
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=3);args=parser.parse_args()
    out=args.output.resolve()
    if ROOT not in out.parents: raise ValueError('Output must stay inside Eutectics')
    out.mkdir(parents=True,exist_ok=True);(out/'inputs').mkdir(exist_ok=True)
    ctx,props,model,omitted=setup('constant_tau',extra_mixture_sd_K=0,pure_policy='source_only')
    originals=[ROOT/'data/input'/name for name in ['mixture_literature.xlsx','pure_component_literature.xlsx','pure_component_literature_averaged.xlsx']]
    originals += [BASE/name/'nrtl_posterior.npz' for name in ['01_constant_tau','02_constant_energy']]
    originals += [ROOT/'reference/ACAL/Code/lib/thermoAux.py',ROOT/'reference/ACAL/Code/11_AL_Binary_SLE_Experimental_2022.py']
    originals += [ctx['reference']/(slug(system)+'_code11_phase_curve.csv') for system in model.systems]
    before={str(p.relative_to(ROOT)):digest(p) for p in originals}
    protocol=dict(method='Unchanged original Code 11 seven-parameter NRTL fitting routine',seed_rule='42 + index in sorted system list',
        fixed_properties='Supplied selected central Tm and Hfus, no latent pure properties',
        observed_data='All retained branch-assigned observations, not the sparse active-learning-selected subset',
        excluded_minimum_count=len(omitted),retained_observations=len(model.training),legacy_holdout_unfitted=HOLDOUT,
        extra_variance='None; unweighted raw-gamma SSE; no source uncertainty propagated',comparison_root=str(BASE),source_hashes=before)
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Existing protocol differs; choose a new output folder')
    dump(out/'protocol.json',protocol)
    pd.DataFrame(props.values()).to_csv(out/'inputs/fixed_pure_properties.csv',index=False)
    model.training.to_csv(out/'inputs/retained_observations.csv',index=False);omitted.to_csv(out/'inputs/excluded_minima.csv',index=False)
    pd.DataFrame(model.rows).to_csv(out/'inputs/uncertainty_metadata_unused_in_unweighted_fit.csv',index=False)
    payloads=[]
    for j,system in enumerate(model.systems):
        pure=[props[ctx['metadata'][(system,c)]['primary_key']] for c in [0,1]]
        payloads.append((str(out/'mixtures'/slug(system)),system,model.training[model.training.system.eq(system)].to_dict('records'),pure,
            ctx['raw'][system].to_dict('records'),omitted[omitted.system.eq(system)].to_dict('records'),42+j))
    records={};scores=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(fit_one,p) for p in payloads]
        for future in as_completed(futures):
            record,ss=future.result();records[record['system']]=record;scores.extend(ss)
            dump(out/'progress.json',dict(completed_mixtures=len(records),total_mixtures=len(payloads),latest=record['system']))
    pd.DataFrame([dict(system=s,**{k:v for k,v in r.items() if k not in ['system','parameters','warnings','parameter_names','upstream_solver_warnings']}) for s,r in records.items()]).to_csv(out/'fit_diagnostics.csv',index=False)
    parameters=[]
    for s in model.systems:
        row=dict(system=s,component1=ctx['metadata'][(s,0)]['solid_name'],component2=ctx['metadata'][(s,1)]['solid_name']);row.update(zip(PARAMETERS,records[s]['parameters']));parameters.append(row)
    pd.DataFrame(parameters).to_csv(out/'binary_parameters.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'fit_and_excluded_point_scores.csv',index=False)
    summary=render(out,ctx,props,model,omitted,records,scores)
    after={str(p.relative_to(ROOT)):digest(p) for p in originals};dump(out/'source_preservation.json',dict(before=before,after=after,unchanged=before==after))
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for source in [Path(__file__),ROOT/'reference/ACAL/Code/lib/thermoAux.py']:
        shutil.copy2(source,snapshot/source.name)
    dump(out/'COMPLETED.json',dict(mixtures=len(records),retained_points=len(model.training),excluded_minima=len(omitted),
        converged_mixtures=sum(r['success'] for r in records.values()),source_data_and_prior_outputs_unchanged=before==after))
    print(summary.to_string(index=False),flush=True);print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
