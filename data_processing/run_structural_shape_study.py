"""Thermodynamically guided monotone component experts with limited curvature."""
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
from scipy.special import expit
from models.monotone_bernstein_experts import MonotoneBernsteinExperts
from data_processing.run_partner_sharing_study import context,slug,dump,write_index,HOLDOUT,reference_curve
from data_processing.run_component_expert_study import prepare
from data_processing.repeat_step1_with_pure_temperatures import endpoint_policy
from data_processing.run_mixture_temperature_noise import inputs
BASE=ROOT/'data/output/20261201/mixture_temperature_noise_170619'
ORIGINAL=ROOT/'data/output/20261201/monotonic_mean_comparison'
CASES=[('01_ideal_guidance','ideal','02_ideal_mean'),('02_van_laar_guidance','van_laar','03_van_laar_mean')]

def fit_case(payload):
    root,name,kind,oldcase,mode=payload;torch.set_num_threads(1)
    ctx=context(2);assignments,assigned,properties=prepare(ctx)
    properties=endpoint_policy(ctx,assigned,properties);training=assigned[~assigned.heldout_system]
    pairtable=pd.read_csv(ORIGINAL/'03_van_laar_mean'/mode/'van_laar_training_pair_parameters.csv')
    pairs={r['system']:r for r in pairtable.to_dict('records')}
    model=MonotoneBernsteinExperts(training,properties,ctx['metadata'],pairs,kind,mode)
    model.configure(assignments,inputs(ctx),HOLDOUT)
    directory=root/name/mode;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'structural_posterior.npz').exists():
        saved=np.load(directory/'structural_posterior.npz')
        if not np.array_equal(saved['initial'],model.initial):
            raise ValueError('Checkpoint initial configuration differs')
        model.map=saved['map'];model.covariance=saved['covariance']
        model.fit_record=json.loads((directory/'fit.json').read_text())
        if model.fit_record.get('covariance_approximation')!='residual_Gauss_Newton_v1':
            model.refresh_covariance();model.save(directory)
        print('REUSED',name,mode,flush=True)
    else:
        print('FIT STRUCTURAL',name,mode,'parameters',len(model.initial),flush=True)
        model.fit();model.save(directory)
    if model.fit_record.get('map_solver')!='residual_trust_region_v2':
        print('REFINE STRUCTURAL',name,mode,flush=True)
        model.refine_map();model.save(directory)
    print('FIT COMPLETE',name,mode,model.fit_record['objective'],model.fit_record.get('final_optimizer_success',False),flush=True)
    pd.DataFrame(model.brackets).to_csv(directory/'training_intersection_brackets.csv',index=False)
    pairtable.to_csv(directory/'frozen_van_laar_reference_parameters.csv',index=False)
    report(directory,ctx,model,assigned,properties,oldcase,mode)
    return name,mode

def phase(model,system):
    x=np.linspace(0,1,201)
    req=[model.request(system,c,float(v) if c==0 else float(1-v)) for c in (0,1) for v in x]
    draws=model.draws(req).reshape(2,len(x),-1)
    mu=draws.mean(axis=2)
    draws[0,0,:]=np.nan;draws[1,-1,:]=np.nan;mu[0,0]=np.nan;mu[1,-1]=np.nan
    stable=np.fmax(draws[0],draws[1])
    low,high=np.quantile(stable,[.025,.975],axis=1)
    table=pd.DataFrame(dict(x1=x,branch_0_K=mu[0],branch_1_K=mu[1],
        stable_liquidus_K=np.fmax(mu[0],mu[1]),stable_posterior_mean_K=stable.mean(axis=1),
        stable_lower_95_K=low,stable_upper_95_K=high))
    return table,draws,stable

def plot_phase(ctx,system,table,reference,old,assigned,properties,path,kind,mode):
    fig,(ax,res)=plt.subplots(2,1,figsize=(11,8),layout='constrained',sharex=True,gridspec_kw=dict(height_ratios=[3,1]))
    ax.plot(reference.x1,reference.stable_liquidus_K,'k:',lw=1.4,label='Code 11 sparse 2-point reference')
    ax.plot(old.x1,old.stable_liquidus_K,c='gray',ls='--',label='Previous GP: reported + 2 K SD')
    ax.fill_between(table.x1,table.stable_lower_95_K,table.stable_upper_95_K,color='tab:purple',alpha=.15,label='Local Gauss-Newton 95% latent interval')
    ax.plot(table.x1,table.stable_liquidus_K,c='tab:purple',lw=2,label='Structural max of mean branches')
    rows=assigned[assigned.system.eq(system)]
    for c,color in [(0,'tab:orange'),(1,'tab:green')]:
        g=rows[rows.component_index.eq(c)];mask=table.x1.between(g.x1.min(),g.x1.max())
        y=table['branch_'+str(c)+'_K']
        ax.plot(table.x1,np.where(mask,y,np.nan),c=color,lw=2,label=ctx['metadata'][(system,c)]['solid_name']+' branch')
        ax.plot(table.x1,np.where(~mask,y,np.nan),c=color,ls=':',lw=1.1)
        ax.scatter(g.x1,g.T_K,c=color,s=24,marker='^' if c==0 else 'v',zorder=6)
        p=properties[ctx['metadata'][(system,c)]['primary_key']]
        if p['Tm_source_type']=='literature':
            ax.errorbar([1. if c==0 else 0.],[p['Tm_K']],yerr=None if p['Tm_std_K'] is None else [p['Tm_std_K']],
                fmt='D',mfc='white',mec='black',ecolor='black',capsize=3,zorder=7,
                label='Literature pure Tm; bars use source SD where available' if c==0 else None)
    raw=ctx['raw'][system];unknown=raw[~raw['Source Row'].isin(rows.source_row)]
    ax.scatter(unknown.x1,unknown.T_K,marker='D',c='black',s=24,label='Observed minimum; phase unassigned',zorder=7)
    for label,t,color in [('Structural',table,'tab:purple'),('Previous GP',old,'gray'),('Code 11',reference,'black')]:
        res.scatter(raw.x1,np.interp(raw.x1,t.x1,t.stable_liquidus_K)-raw.T_K,s=17,c=color,label=label)
    res.axhline(0,c='black',lw=.7);res.set(xlabel='Stored component-1 mole fraction x1',ylabel='Prediction - observed / K')
    notice='Held-out system; Code 11 used local data' if system==HOLDOUT else 'Training mixture'
    flags=[ctx['flags'][(system,c)] for c in (0,1)]
    if any(f['code11_optimizer_warning'] for f in flags): notice+='; Code 11 optimizer warning'
    if any(f['numerically_fragile_reference'] for f in flags): notice+='; ill-conditioned Code 11 reference'
    ax.set(title=system+'\n'+kind+' / '+mode+'; '+notice+'\nMonotone quartic branches: at most two inflections. Dotted portions are extrapolations.',ylabel='Temperature / K')
    for a in [ax,res]: a.grid(alpha=.2);a.set_xlim(0,1)
    ax.legend(fontsize=6.5);fig.savefig(path,dpi=125);plt.close(fig)

def plot_gap(ctx,system,table,reference,old,path,kind,mode):
    raw=ctx['raw'][system];x=table.x1.to_numpy()
    curves=[np.interp(x,reference.x1,reference.stable_liquidus_K),np.interp(x,old.x1,old.stable_liquidus_K),table.stable_liquidus_K.to_numpy()]
    temp=np.linspace(min(raw.T_K.min(),*(np.min(v) for v in curves))-20,max(raw.T_K.max(),*(np.max(v) for v in curves))+20,90)
    xx,tt=np.meshgrid(x,temp);limit=max(float(np.max(np.abs(tt-v))) for v in curves)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained',sharey=True)
    for ax,v,title in zip(axes,curves,['Code 11 sparse reference','Previous GP: 2 K assumed SD','Monotone limited-curvature expert']):
        field=tt-v;cf=ax.contourf(xx,tt,field,levels=np.linspace(-limit,limit,31),cmap='coolwarm',extend='both')
        ax.contour(xx,tt,field,levels=[0],colors='black');ax.scatter(raw.x1,raw.T_K,s=12,c='gray',edgecolors='white')
        ax.set(title=title,xlabel='Stored component-1 mole fraction',ylabel='Display temperature / K')
        fig.colorbar(cf,ax=ax,label='Display T - predicted liquidus / K')
    fig.suptitle(system+' — '+kind+' / '+mode+'\nTemperature-gap maps, not activity coefficients. Display T is not an input. Training budgets differ.',fontsize=10)
    fig.savefig(path,dpi=115);plt.close(fig)

def report(directory,ctx,model,assigned,properties,oldcase,mode):
    plots=directory/'plots';plots.mkdir(exist_ok=True)
    links=[];predictions=[];shape=[];phase_rows=[];pure=[]
    sample=model.sample()
    for system in sorted({s for s,c in ctx['metadata']}):
        print('REPORT STRUCTURAL',model.mean_kind,mode,system,flush=True)
        stem=slug(system);table,draws,stable_draws=phase(model,system)
        table.to_csv(plots/(stem+'_phase_curve.csv'),index=False)
        np.savez_compressed(plots/(stem+'_constrained_curve_draws.npz'),branch_0_K=draws[0].T,branch_1_K=draws[1].T,stable_liquidus_K=stable_draws.T)
        reference=reference_curve(ctx,system);reference.to_csv(plots/(stem+'_code11_reference.csv'),index=False)
        old=pd.read_csv(BASE/oldcase/'02_reported_plus_2K_SD'/mode/'plots'/(stem+'_phase_curve.csv'))
        old.to_csv(plots/(stem+'_previous_gp_reference.csv'),index=False)
        raw=ctx['raw'][system];g=assigned[assigned.system.eq(system)]
        known={int(r.source_row):int(r.component_index) for r in g.itertuples(index=False)}
        req=[model.request(system,c,float(x) if c==0 else float(1-x)) for c in (0,1) for x in raw.x1]
        exact=model.draws(req).reshape(2,len(raw),-1).mean(axis=2)
        stable=np.maximum(exact[0],exact[1])
        for k,(_,r) in enumerate(raw.iterrows()):
            c=known.get(int(r['Source Row']))
            group='heldout_system' if system==HOLDOUT else ('training_assigned_branch' if c is not None else 'training_unassigned_minimum')
            for label,pred in [('Structural',stable[k]),('Previous GP + 2 K SD',np.interp(r.x1,old.x1,old.stable_liquidus_K)),('Code 11 sparse reference',np.interp(r.x1,reference.x1,reference.stable_liquidus_K))]:
                predictions.append(dict(system=system,source_row=int(r['Source Row']),x1=r.x1,T_observed_K=r.T_K,
                    evaluation_group=group,model=label,predicted_K=pred,error_K=pred-r.T_K,
                    own_branch_predicted_K=exact[c,k] if label=='Structural' and c is not None else None,
                    own_branch_error_K=exact[c,k]-r.T_K if label=='Structural' and c is not None else None,
                    competing_branch_overtop_K=max(0.,exact[1-c,k]-r.T_K) if label=='Structural' and c is not None else None,
                    code11_optimizer_warning=any(ctx['flags'][(system,j)]['code11_optimizer_warning'] for j in (0,1)),
                    numerically_fragile_reference=any(ctx['flags'][(system,j)]['numerically_fragile_reference'] for j in (0,1))))
        delta=(table.branch_0_K-table.branch_1_K).to_numpy()
        phase_rows.append(dict(system=system,heldout_system=system==HOLDOUT,
            mean_branch_intersections=int((delta[1:-2]*delta[2:-1]<=0).sum()),
            nonpositive_stable_predictions=int(table.stable_liquidus_K.le(0).sum())))
        for c in (0,1):
            m=ctx['metadata'][(system,c)];j=model.keys.index(m['primary_key'])
            z=sample['coefficient'][(m['primary_key'],m['partner_key'])]
            logits=np.column_stack((z[:,1:],np.zeros(len(z))));logits-=logits.max(axis=1)[:,None]
            w=np.exp(logits);w/=w.sum(axis=1)[:,None]
            depth=(sample['Tm'][:,j]-1)*expit(z[:,0])
            coeff=4*np.mean(depth[:,None]*w,axis=0)
            d=np.diff(coeff);poly=3*np.array([d[0]-2*d[1]+d[2],-2*d[0]+2*d[1],d[0]])
            roots=np.roots(np.trim_zeros(poly,'f')) if np.any(np.abs(poly)>1e-10) else []
            inflections=[float(r.real) for r in roots if abs(r.imag)<1e-7 and 0<r.real<1]
            grid=np.linspace(0,1,501);req=[dict(model.request(system,c,x),op=1) for x in grid]
            ds=model.draws(req)
            shape.append(dict(system=system,component_index=c,solid_name=m['solid_name'],heldout_system=system==HOLDOUT,
                minimum_sampled_slope_K_per_fraction=float(ds.min()),mean_curve_inflections=len(inflections),
                inflection_locations=json.dumps(sorted(inflections)),mathematical_limit=2,
                monotonicity='Guaranteed by positive Bernstein slope coefficients on [0,1]'))
            boundary=model.draws([model.request(system,c,1.)])[0]
            pure.append(dict(system=system,component_index=c,compound=m['solid_name'],
                pure_T_posterior_mean_K=float(boundary.mean()),pure_T_posterior_SD_K=float(boundary.std(ddof=1)),
                source_Tm_K=properties[m['primary_key']]['Tm_K'],source_Tm_SD_K=properties[m['primary_key']]['Tm_std_K'],
                source_type=properties[m['primary_key']]['Tm_source_type']))
        image=stem+'_phase_comparison.png';plot_phase(ctx,system,table,reference,old,assigned,properties,plots/image,model.mean_kind,mode)
        links.append((system+' phase diagram','plots/'+image))
        image=stem+'_temperature_gap_contours.png';plot_gap(ctx,system,table,reference,old,plots/image,model.mean_kind,mode)
        links.append((system+' temperature-gap map','plots/'+image))
    data=pd.DataFrame(predictions);data.to_csv(directory/'liquidus_predictions.csv',index=False)
    scores=[]
    for (label,group),g in data.groupby(['model','evaluation_group']):
        scores.append(dict(model=label,evaluation_group=group,n=len(g),RMSE_K=float(np.sqrt(np.mean(g.error_K**2))),max_abs_error_K=float(g.error_K.abs().max())))
    summary=pd.DataFrame(scores);summary.to_csv(directory/'liquidus_summary.csv',index=False)
    pd.DataFrame(shape).to_csv(directory/'shape_diagnostics.csv',index=False)
    pd.DataFrame(phase_rows).to_csv(directory/'phase_diagnostics.csv',index=False)
    pd.DataFrame(pure).to_csv(directory/'pure_boundary_posteriors.csv',index=False)
    props=[]
    for j,key in enumerate(model.keys):
        p=properties[key]
        props.append(dict(compound=p['component_name'],Tm_source_mean_K=p['Tm_K'],Tm_source_SD_K=p['Tm_std_K'],
            Tm_posterior_mean_K=float(sample['Tm'][:,j].mean()),Tm_posterior_SD_K=float(sample['Tm'][:,j].std(ddof=1)),
            Hfus_source_mean_J_mol=p['Hfus_J_per_mol'],Hfus_source_SD_J_mol=p['Hfus_std_J_per_mol'],
            Hfus_posterior_mean_J_mol=float(sample['Hfus'][:,j].mean()),Hfus_posterior_SD_J_mol=float(sample['Hfus'][:,j].std(ddof=1)),
            source_Tm_type=p['Tm_source_type'],fusion_contains_SLE_estimate=p['Hfus_contains_explicit_SLE_estimate'],
            missing_SD_policy='Fixed conditional literature mean; missing source SD not fabricated',
            derived_Tm_policy='If SLE-derived: free logTm within numerical 100-2000 K bounds; no independent literature anchor'))
    pd.DataFrame(props).to_csv(directory/'source_and_posterior_pure_properties.csv',index=False)
    for key,g in assigned[~assigned.heldout_system].groupby('primary_key'):
        fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
        for k,(partner,rows) in enumerate(g.groupby('partner_key')):
            row=rows.iloc[0];x=np.linspace(.005,1,201)
            req=[dict(primary_key=key,partner_key=partner,partner_descriptor=row.partner_descriptor,x_i=float(v)) for v in x]
            draw=model.draws(req);mu=draw.mean(axis=1);low,high=np.quantile(draw,[.025,.975],axis=1)
            color=plt.get_cmap('tab10')(k%10);mask=x>=rows.x_i.min()
            ax.plot(x,np.where(mask,mu,np.nan),c=color,label=row.partner_name)
            ax.plot(x,np.where(~mask,mu,np.nan),c=color,ls=':')
            ax.fill_between(x,low,high,color=color,alpha=.07);ax.scatter(rows.x_i,rows.T_K,c=[color],s=20)
        ax.set(title=g.solid_name.iloc[0]+' — '+model.mean_kind+' / '+mode,xlabel='Expert-own mole fraction x_i',ylabel='Temperature / K',xlim=(0,1))
        ax.grid(alpha=.2);ax.legend(fontsize=7)
        image='expert_'+slug(g.solid_name.iloc[0])+'.png';fig.savefig(plots/image,dpi=120);plt.close(fig)
        links.append((g.solid_name.iloc[0]+' across partners','plots/'+image))
    diagnostic=dict(model.fit_record,bounded_laplace_clipping_fraction=sample['bounded_laplace_clipping_fraction'],
        samples_with_any_clipping=sample['samples_with_any_clipping'],
        shape='Positive cubic slope; quartic T; at most two inflections for each draw and posterior mean',
        uncertainty='Local residual Gauss-Newton approximation. Model-conditioned source-property posterior values do not replace literature measurements.',
        fit_warning='Inspect optimizer status, property shifts and Hessian floor. Limited flexibility may underfit non-simple branches.')
    dump(directory/'posterior_diagnostics.json',diagnostic)
    write_index(directory/'index.html',model.mean_kind+' guided structural experts — '+mode,
        'One expert per compound. Own fraction and partner information; Gaussian sharing of four latent curve coefficients. A constrained quartic replaces the unrestricted composition GP. Positive slope and at most two inflections hold throughout [0,1] and in posterior samples. Thermodynamics guides the curve and pure slope without being imposed exactly. Same reported-plus-2 K noise and held-out system. Training diagnostics are in-sample; Code 11 uses sparse local data. Local Gauss-Newton uncertainty is approximate.',
        [('Scores','liquidus_summary.csv'),('Shape diagnostics','shape_diagnostics.csv'),('Optimizer and posterior limits','posterior_diagnostics.json'),
            ('Source properties versus posterior','source_and_posterior_pure_properties.csv'),('All predictions','liquidus_predictions.csv'),
            ('Phase diagnostics','phase_diagnostics.csv')]+links,summary.to_html(index=False))
    dump(directory/'COMPLETED.json',dict(mixtures=31,experts=19,phase_plots=31,temperature_maps=31))

def finish(root):
    scores=[];shapes=[];fits=[]
    for name,kind,oldcase in CASES:
        links=[]
        for mode in ['identity','descriptor']:
            case=root/name/mode
            for filename,collector in [('liquidus_summary.csv',scores),('shape_diagnostics.csv',shapes)]:
                d=pd.read_csv(case/filename);d['guidance']=kind;d['partner_mode']=mode;collector.append(d)
            info=json.loads((case/'posterior_diagnostics.json').read_text())
            fits.append(dict(guidance=kind,partner_mode=mode,optimizer_success=info.get('final_optimizer_success',info['any_optimizer_success']),
                minimum_observed_hessian_eigenvalue=info['laplace_minimum_hessian_eigenvalue'],
                minimum_gauss_newton_information_eigenvalue=info['gauss_newton_minimum_eigenvalue'],
                initial_observed_hessian_floored_directions_not_used=info['laplace_floored_eigenvalues'],
                bounded_laplace_clipping_fraction=info['bounded_laplace_clipping_fraction']))
            links.append((mode+' plots and scores',mode+'/index.html'))
        write_index(root/name/'index.html',kind+' guided structural experts',
            'Monotonicity and limited curvature are structural; thermodynamics guides the permitted curves.',links)
    summary=pd.concat(scores);summary.to_csv(root/'liquidus_summary.csv',index=False)
    shape=pd.concat(shapes);shape.to_csv(root/'shape_diagnostics.csv',index=False)
    pd.DataFrame(fits).to_csv(root/'posterior_diagnostics.csv',index=False)
    comparison=root/'structural_phase_comparisons';comparison.mkdir(exist_ok=True);links=[]
    torch.set_num_threads(1);ctx=context(2)
    for mode in ['identity','descriptor']:
        for system in sorted({s for s,c in ctx['metadata']}):
            fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained',sharey=True)
            for ax,(name,kind,oldcase) in zip(axes,CASES):
                stem=slug(system);t=pd.read_csv(root/name/mode/'plots'/(stem+'_phase_curve.csv'))
                old=pd.read_csv(BASE/oldcase/'02_reported_plus_2K_SD'/mode/'plots'/(stem+'_phase_curve.csv'))
                ref=reference_curve(ctx,system)
                ax.plot(old.x1,old.stable_liquidus_K,c='gray',ls='--',label='Previous GP with 2 K SD')
                ax.plot(ref.x1,ref.stable_liquidus_K,'k:',label='Code 11 sparse reference')
                ax.fill_between(t.x1,t.stable_lower_95_K,t.stable_upper_95_K,color='purple',alpha=.13)
                ax.plot(t.x1,t.stable_liquidus_K,c='purple',lw=2,label='Structural stable liquidus')
                ax.plot(t.x1,t.branch_0_K,c='tab:orange',lw=1,label='Component 0 solid branch')
                ax.plot(t.x1,t.branch_1_K,c='tab:green',lw=1,label='Component 1 solid branch')
                raw=ctx['raw'][system];ax.scatter(raw.x1,raw.T_K,c='black',s=19,zorder=6,label='Observed SLE')
                ax.set(title=kind+' guidance',xlabel='Stored component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
                ax.legend(fontsize=7);ax.grid(alpha=.2)
            fig.suptitle(system+' — '+mode+(' — held-out system' if system==HOLDOUT else '')+
                '\nTwo monotone branches, at most two inflections each; a sharp eutectic corner is allowed.',fontsize=10)
            image=slug(system)+'_'+mode+'.png';fig.savefig(comparison/image,dpi=125);plt.close(fig);links.append((system+' / '+mode,image))
    write_index(comparison/'index.html','Structural shape versus previous GP and Code 11',
        'Same designated split and mixture-noise assumption. Architecture, property inference and priors change together; not a single-parameter ablation.',links)
    inventory=dict(structural_models=4,mixtures_per_model=31,experts_per_model=19,
        phase_plots=len(list(root.glob('0*/*/plots/*_phase_comparison.png'))),
        temperature_maps=len(list(root.glob('0*/*/plots/*_temperature_gap_contours.png'))),
        expert_plots=len(list(root.glob('0*/*/plots/expert_*.png'))),overlay_plots=len(list(comparison.glob('*.png'))),
        max_posterior_mean_inflections=int(shape.mean_curve_inflections.max()),
        minimum_sampled_slope_K_per_fraction=float(shape.minimum_sampled_slope_K_per_fraction.min()))
    dump(root/'COMPLETED.json',inventory)
    write_index(root/'index.html','Monotone, limited-curvature component experts',
        'Each expert retains its own compound fraction and partner information. Positive slope and at most two inflections are built into every branch. Ideal or van Laar guidance informs the curve, near-pure slope and Gaussian partner-coefficient means. Same reported-plus-2 K mixture noise and held-out system. Source/property uncertainty uses positive latent properties and a local Gauss-Newton approximation. Limited quartic flexibility can underfit; all errors, property shifts and numerical warnings remain visible.',
        [(name,name+'/index.html') for name,kind,oldcase in CASES]+[
            ('Before/after phase gallery','structural_phase_comparisons/index.html'),('All scores','liquidus_summary.csv'),
            ('Shape diagnostics','shape_diagnostics.csv'),('Optimizer and Laplace warnings','posterior_diagnostics.csv'),
            ('Scientific assumptions','METHOD.md'),('Run manifest','run_manifest.json')])
    print('COMPLETED',json.dumps(inventory),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=args.output or ROOT/'data/output/20261201'/('structural_shape_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S'))
    root=root.resolve();root.mkdir(parents=True,exist_ok=True);print('OUTPUT',root,flush=True)
    torch.set_num_threads(1);ctx=context(2);assignments,assigned,properties=prepare(ctx)
    properties=endpoint_policy(ctx,assigned,properties)
    inp=root/'inputs';inp.mkdir(exist_ok=True)
    assigned.to_csv(inp/'unchanged_assigned_observations.csv',index=False)
    assignments.to_csv(inp/'unchanged_branch_assignments.csv',index=False)
    pd.DataFrame(properties.values()).to_csv(inp/'pure_property_policy.csv',index=False)
    shutil.copy2(BASE/'inputs/temperature_uncertainty_provenance.csv',inp/'temperature_uncertainty_provenance.csv')
    sources=[ROOT/'data/input/mixture_literature.xlsx',ROOT/'data/input/pure_component_literature.xlsx',ROOT/'data/input/pure_component_literature_averaged.xlsx']
    before={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if (root/'run_manifest.json').exists() and json.loads((root/'run_manifest.json').read_text())['source_hashes']!=before:
        raise ValueError('Source files changed; start new folder')
    manifest=dict(date='2026-12-01',cases=CASES,source_hashes=before,heldout_system=HOLDOUT,
        training_assigned_temperatures=253,training_unassigned_minima=30,heldout_temperatures=11,
        structure='Tm - D sum(w_k I_k(x)); w=softmax, D=(Tm-1 K)*sigmoid; I integrals of cubic Bernstein densities',
        guarantees='Positive own-fraction slope; at most two inflections throughout [0,1] for every parameter sample; common compound pure endpoint',
        partner_prior='Gaussian process over four curve coefficients: covariance 1.5^2*(.8 identity + .2 shared RBF or constant); training-only descriptor scaling; fixed hyperparameters',
        physics='Constant-Hfus ideal/van Laar temperature guidance at x=.1,...,.9 with 30 K model prior scale; near-pure log-slope ratio prior SD .5; source-property priors. Model regularizers, not extra observations.',
        phase='Training-only other-branch probits, max-of-two likelihood for unassigned minima and soft intersection-bracket inequalities; source phase labels unchanged',
        noise='Reported u(T)<1 K conservatively represented by 1 K scale where available, plus assumed 2 K SD and separate .1 K nugget',
        properties='Supported Tm/Hfus spreads: positive lognormal latent priors. Missing literature SD stays missing; mean fixed conditionally. SLE-derived Tm has no independent endpoint anchor and is inferred within numerical 100-2000 K bounds.',
        uncertainty='Local residual Gauss-Newton approximation; nonlinear bounded samples preserve shape. Eigenvalue floors and clipping recorded. No additive source/shape variance decomposition claimed.',
        transfer='Unseen coefficients use conditional Gaussian partner prior and ideal thermodynamic center; withheld temperatures never fitted or tuned',
        interpretation='Constrained finite-dimensional branch model with Gaussian partner sharing replaces unrestricted composition GP. No gamma targets or new chemical features.',
        comparisons='Retain previous 2 K-noise GP and sparse Code 11. Architecture and priors change together; training diagnostics in-sample, held-out system independent, Code 11 has fewer local data.',
        tests='No tests added or run. Requested scientific fitting and reporting only.')
    dump(root/'run_manifest.json',manifest)
    shutil.copy2(ROOT/'models/MONOTONE_BERNSTEIN_EXPERTS.md',root/'METHOD.md')
    files=['models/monotone_bernstein_experts.py','models/MONOTONE_BERNSTEIN_EXPERTS.md','data_processing/run_structural_shape_study.py',
        'data_processing/run_component_expert_study.py','data_processing/run_partner_sharing_study.py',
        'data_processing/repeat_step1_with_pure_temperatures.py','data_processing/run_mixture_temperature_noise.py','models/thermodynamic_mean_experts.py']
    for f in files:
        dest=root/'source_snapshot'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
    dump(root/'source_snapshot/hashes.json',{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        tasks=[(root,name,kind,oldcase,mode) for name,kind,oldcase in CASES for mode in ['identity','descriptor']]
        for future in as_completed([executor.submit(fit_case,t) for t in tasks]): print('CASE COMPLETE',future.result(),flush=True)
    finish(root)
    after={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    dump(root/'source_preservation.json',dict(before=before,after=after,workbooks_unchanged=before==after))

if __name__=='__main__': main()
