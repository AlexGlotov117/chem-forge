"""Compare no-temperature GPs against retained x,T fits and Code 11."""
import argparse
import hashlib
import json
import multiprocessing
import shutil
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from models.composition_partner_gp import CompositionPartnerGP,collapse_anchors,fit_private_x
from models.pure_property_uncertainty import PurePropertyResponse,response_moments
from data_processing.propagate_melting_point_std import SOURCE
from data_processing.run_partner_sharing_study import context,slug,write_index,dump,reference_curve,HOLDOUT,R
from data_processing.melting_point_std_inputs import source_hashes

BASELINE=ROOT/'data/output/20261201/pure_property_std_092646_565305'
FILES=['models/composition_partner_gp.py','data_processing/compare_composition_partner_gp.py',
    'models/COMPOSITION_PARTNER_GP.md','models/partner_sharing_gp.py','models/pure_property_uncertainty.py',
    'data_processing/run_partner_sharing_study.py','data_processing/pure_property_std_inputs.py',
    'data_processing/melting_point_std_inputs.py','data_processing/calculate_activity_coefficients.py']


def original_case(points,mode):
    return SOURCE/('02_partner_identity_sharing' if mode=='identity' else '03_descriptor_sharing')/('points_'+str(points))


def phase_from_means(x1,means,props):
    branches=[]
    for c in (0,1):
        xi=x1 if c==0 else 1-x1
        p=props[c]
        denominator=np.full(np.shape(means[c]),np.nan)
        interior=(xi>0)&(xi<1)
        denominator[...,interior]=1/p['Tm_K']-R/p['Hfus_J_per_mol']*(np.log(xi[interior])+means[c][...,interior])
        branch=np.full_like(denominator,np.nan)
        np.divide(1.,denominator,out=branch,where=np.isfinite(denominator)&(denominator>0))
        branch[...,xi==1]=p['Tm_K']
        branches.append(branch)
    return branches,np.fmax(branches[0],branches[1])


def sampled_phase(x1,mean,coef,p,tm_draws,h_draws):
    du=1/tm_draws-1/p['Tm_K'];dh=h_draws-p['Hfus_J_per_mol']
    conditional=mean[None,:]+du[:,None]*coef[:,0]+dh[:,None]*coef[:,1]+(du*dh)[:,None]*coef[:,2]
    denominator=1/tm_draws[:,None]-R/h_draws[:,None]*(np.log(x1)[None,:]+conditional)
    result=np.full_like(denominator,np.nan)
    np.divide(1.,denominator,out=result,where=np.isfinite(denominator)&(denominator>0))
    return result


def plot_contour(ctx,key,grid,path,mode):
    nx,nt=grid.x_i.nunique(),grid.T_K.nunique()
    xx=grid.x_i.to_numpy().reshape(nt,nx);tt=grid.T_K.to_numpy().reshape(nt,nx)
    limit=max(.1,float(grid.code11_ln_gamma_mean.abs().max()))
    sdlimit=max(.001,float(max(grid.code11_ln_gamma_sd.max(),grid.current_ln_gamma_sd.max(),grid.x_only_ln_gamma_sd.max())))
    propmax=max(.001,float(np.nanmax(np.r_[grid.current_property_SD,grid.x_only_property_SD]))) if grid.x_only_property_SD.notna().any() else .001
    fig,axes=plt.subplots(3,3,figsize=(15,11),layout='constrained',sharex=True,sharey=True)
    titles=['Code 11 reference','Current GP(x,T,'+mode+')','New GP(x,'+mode+'), no T']
    prefix=['code11','current','x_only']
    chosen=ctx['chosen'][ctx['chosen'].system.eq(key[0])&ctx['chosen'].component_index.eq(key[1])]
    observed=ctx['observed'][ctx['observed'].system.eq(key[0])&ctx['observed'].component_index.eq(key[1])]
    for col in range(3):
        for row in range(3):
            ax=axes[row,col]
            column=prefix[col]+('_ln_gamma_mean' if row==0 else '_ln_gamma_sd' if row==1 else '_property_SD')
            title=titles[col] if row==0 else 'Conditional GP latent SD' if row==1 else 'Pure Tm + Hfus contribution SD'
            if column not in grid or grid[column].isna().all():
                ax.text(.5,.5,'Property spread not assigned' if col else 'Benchmark kept unchanged',
                    transform=ax.transAxes,ha='center',va='center')
            else:
                values=grid[column].to_numpy().reshape(nt,nx)
                levels=np.linspace(-limit,limit,27) if row==0 else np.linspace(0,sdlimit if row==1 else propmax,27)
                cf=ax.contourf(xx,tt,values,levels=levels,cmap='coolwarm' if row==0 else 'viridis' if row==1 else 'magma',extend='both' if row==0 else 'max')
                fig.colorbar(cf,ax=ax,label='ln(gamma)' if row==0 else 'SD ln(gamma)')
                if row==0:
                    ax.scatter(observed.x_i,observed.T_K,c=observed.ln_gamma,cmap='coolwarm',norm=cf.norm,s=16,edgecolors='black',linewidths=.4)
                if key[0]!=HOLDOUT:
                    ax.scatter(chosen.x_i,chosen.T_K,marker='*',s=85,facecolors='none',edgecolors='lime')
            ax.set(title=title,xlabel='Primary mole fraction x_i',ylabel='Temperature / K')
    flags=ctx['flags'][key]
    notice=('Code 11 optimizer warning. ' if flags['code11_optimizer_warning'] else '')+('Ill-conditioned reference. ' if flags['numerically_fragile_reference'] else '')
    if key[0]==HOLDOUT:
        notice+='Held-out system: Code 11 used local data; partner models did not. '
    fig.suptitle(key[0]+' — '+ctx['metadata'][key]['solid_name']+'\n'+notice+
        '\nNo-T model is constant along T; temperature still enters target inference and SLE. Pure-property SD stays separate from GP SD.',fontsize=10)
    fig.savefig(path,dpi=120);plt.close(fig)


def plot_phase(ctx,system,current,new,path,mode):
    teacher=reference_curve(ctx,system)
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    ax.plot(teacher.x1,teacher.stable_liquidus_K,c='black',lw=2,label='Code 11 central reference')
    ax.plot(current.x1,current.central_liquidus_K,c='tab:blue',ls='--',lw=2,label='Current GP(x,T,'+mode+')')
    ax.plot(new.x1,new.stable_liquidus_K,c='tab:orange',lw=2,label='New GP(x,'+mode+'), no T')
    if current.property_lower_95_K.notna().any():
        ax.fill_between(current.x1,current.property_lower_95_K,current.property_upper_95_K,color='tab:blue',alpha=.12,label='Current: 95% pure-property spread')
    if new.property_lower_95_K.notna().any():
        ax.fill_between(new.x1,new.property_lower_95_K,new.property_upper_95_K,color='tab:orange',alpha=.2,label='No T: 95% pure-property spread')
    raw=ctx['raw'][system]
    ax.scatter(raw.x1,raw.T_K,s=22,c='gray',label='Observed SLE',zorder=5)
    if system!=HOLDOUT:
        chosen=ctx['chosen'][ctx['chosen'].system.eq(system)]
        ax.scatter(chosen.x1,chosen.T_K,marker='*',s=120,facecolors='none',edgecolors='black',label='Same selected training points',zorder=6)
    issues=[]
    if system==HOLDOUT:
        issues.append('Held-out system; Code 11 reference was locally trained')
    if any(ctx['flags'][(system,c)]['code11_optimizer_warning'] for c in (0,1)):
        issues.append('Code 11 optimizer warning')
    if new.root_coverage_fraction.notna().any() and new.root_coverage_fraction.min()<1:
        issues.append('Some property draws have no finite positive SLE solution')
    ax.set(title=system+'\n'+'; '.join(issues)+'\nSLE uses the same property draws in targets and equilibrium; no mixture-temperature uncertainty',
        xlabel='Original component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
    ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(path,dpi=140);plt.close(fig)


def score(predictions):
    rows=[]
    for keys,g in predictions.groupby(['model','heldout_system','used_for_fitting'],dropna=False):
        model,heldout,fitted=keys
        error=g.error_K.to_numpy(float);finite=np.isfinite(error)
        rows.append(dict(model=model,heldout_system=bool(heldout),used_for_fitting=bool(fitted),
            n_total=len(error),n_finite=int(finite.sum()),
            finite_only_RMSE_K=float(np.sqrt(np.mean(error[finite]**2))) if finite.any() else np.nan,
            RMSE_K=float(np.sqrt(np.mean(error**2))) if finite.all() else np.nan,
            finite_only_MAE_K=float(np.mean(np.abs(error[finite]))) if finite.any() else np.nan))
    return pd.DataFrame(rows)


def run_points(payload):
    root,points=payload
    torch.set_num_threads(1)
    out=root/('points_'+str(points));out.mkdir(exist_ok=True)
    ctx=context(points)
    from data_processing.run_partner_sharing_study import snapshot
    snapshot(ctx,out/'inputs')
    frame=collapse_anchors(ctx['training'])
    frame.to_csv(out/'compressed_conditioning_rows.csv',index=False)
    properties=pd.read_csv(BASELINE/'selected_properties_with_pure_property_SD.csv')
    props={(p.system,int(p.component_index)):p._asdict() for p in properties.itertuples(index=False)}
    sampled=pd.read_csv(BASELINE/'shared_property_draws.csv')
    n=len(sampled)
    private_dir=out/'private_x_fits';private_dir.mkdir(exist_ok=True)
    records={}
    for (system,c),group in frame.groupby(['system','component_index']):
        path=private_dir/(slug(system)+'_component'+str(c)+'.json')
        if path.exists():
            record=json.loads(path.read_text())
        else:
            record=fit_private_x(group);dump(path,record)
        records[(system,int(c))]=record
    for mode in ('identity','descriptor'):
        case=out/mode
        if (case/'COMPLETED.json').exists():
            print('REUSED CASE',points,mode,flush=True);continue
        case.mkdir(exist_ok=True);models_dir=case/'models';models_dir.mkdir(exist_ok=True)
        models={};fit_rows=[]
        for primary,group in frame.groupby('primary_key'):
            branch_records={g.partner_key.iloc[0]:records[(s,int(c))] for (s,c),g in group.groupby(['system','component_index'])}
            model=CompositionPartnerGP(group,branch_records,mode=='descriptor')
            name=group.solid_name.iloc[0];statepath=models_dir/(slug(name)+'.pt')
            jsonpath=models_dir/(slug(name)+'.json')
            if statepath.exists() and jsonpath.exists():
                state=torch.load(statepath,map_location='cpu',weights_only=True)
                if not torch.equal(state['train_x'],model.x) or not torch.equal(state['train_y'],model.y):
                    raise ValueError('Saved no-T training rows differ')
                model.model.load_state_dict(state['state_dict'])
                model.fit_record=json.loads(jsonpath.read_text())['fit']
                model.kernel.rho.requires_grad_(False);model.kernel.log_descriptor_scale.requires_grad_(False)
            else:
                print('FIT X ONLY',points,mode,name,flush=True);model.fit()
            models[primary]=model
            dump(jsonpath,model.record())
            torch.save(dict(state_dict=model.model.state_dict(),train_x=model.x,train_y=model.y),statepath)
            fit_rows.append(dict(primary_name=name,n_training_partners=len(branch_records),**model.fit_record))
        pd.DataFrame(fit_rows).to_csv(case/'fit_summary.csv',index=False)
        responses={primary:PurePropertyResponse(model,props) for primary,model in models.items()}
        plots=case/'plots';plots.mkdir(exist_ok=True)
        links=[];contour_metrics=[];phase_metrics=[];predictions=[];target_fits=[]
        for primary,model in models.items():
            for _,row in model.frame[model.frame.data_role.ne('virtual_pure_endpoint')].iterrows():
                mean,_=model.predict_x([row.x_i],row.partner_key,row.partner_descriptor,variance=False)
                target_fits.append(dict(system=row.system,component_index=row.component_index,
                    source_row=row.get('Source Row',np.nan),x_i=row.x_i,observed_ln_gamma=np.log(row.gamma),
                    predicted_ln_gamma=mean[0],error_ln_gamma=mean[0]-np.log(row.gamma)))
        pd.DataFrame(target_fits).to_csv(case/'selected_target_fit.csv',index=False)
        current_source=original_case(points,mode)
        for system in sorted({s for s,c in ctx['metadata']}):
            print('REPORT X ONLY',points,mode,system,flush=True)
            stem=slug(system)
            oldphase=pd.read_csv(BASELINE/('points_'+str(points))/mode/'plots'/(stem+'_property_uncertainty_phase_curve.csv'))
            oldphase.to_csv(plots/(stem+'_current_phase_curve.csv'),index=False)
            x1=oldphase.x1.to_numpy()
            mean_branches=[];draw_branches=[];has_sd=False
            for c in (0,1):
                key=(system,c);meta=ctx['metadata'][key];p=props[key]
                model=models[meta['primary_key']];response=responses[meta['primary_key']]
                xi=x1 if c==0 else 1-x1
                means,_=model.predict_x(xi,meta['partner_key'],meta['partner_descriptor'],variance=False)
                mean_branches.append(means)
                st=p['Tm_std_K'] if p['Tm_std_applied'] else 0.
                sh=p['Hfus_std_J_per_mol'] if p['Hfus_std_applied'] else 0.
                active=p['Tm_std_applied'] or p['Hfus_std_applied'];has_sd|=active
                tm_values=sampled[slug(p['component_name'])+'_Tm_K'].to_numpy() if p['Tm_std_applied'] else np.full(n,p['Tm_K'])
                h_values=sampled[slug(p['component_name'])+'_Hfus_J_per_mol'].to_numpy() if p['Hfus_std_applied'] else np.full(n,p['Hfus_J_per_mol'])
                interior=(xi>0)&(xi<1)
                mu,coef=response.predict(np.column_stack((xi[interior],np.ones(interior.sum()))),meta['partner_key'],meta['partner_descriptor'])
                branch=np.full((n,len(x1)),np.nan)
                branch[:,interior]=sampled_phase(xi[interior],mu,coef,p,tm_values,h_values)
                branch[:,-1 if c==0 else 0]=tm_values
                draw_branches.append(branch)
                grid=pd.read_csv(current_source/'plots'/(stem+'_component'+str(c)+'_contours.csv'),float_precision='round_trip')
                query=grid[['x_i','T_K']].to_numpy()
                newmean,newsd=model.predict_ln(query,meta['partner_key'],meta['partner_descriptor'])
                _,co=response.predict(query,meta['partner_key'],meta['partner_descriptor'])
                moments=response_moments(co[:,0],co[:,1],co[:,2],p['Tm_K'],st,sh)
                grid['current_ln_gamma_mean']=grid.full_ln_gamma_mean
                grid['current_ln_gamma_sd']=grid.full_ln_gamma_sd
                grid['x_only_ln_gamma_mean']=newmean;grid['x_only_ln_gamma_sd']=newsd
                oldunc=BASELINE/('points_'+str(points))/mode/'plots'/(stem+'_component'+str(c)+'_uncertainty_contours.csv')
                grid['current_property_SD']=pd.read_csv(oldunc).property_induced_ln_gamma_SD.to_numpy() if oldunc.exists() else np.nan
                grid['x_only_property_SD']=np.sqrt(moments['variance']) if active else np.nan
                grid['x_only_property_mean_shift']=moments['mean_shift'] if active else np.nan
                for field in ('Tm_variance','Hfus_variance','interaction_variance','variance'):
                    grid['x_only_property_'+field]=moments[field] if active else np.nan
                grid['x_only_combined_conditional_variance']=newsd**2+moments['variance'] if active else np.nan
                grid.to_csv(plots/(stem+'_component'+str(c)+'_contours.csv'),index=False)
                image=stem+'_component'+str(c)+'_contours.png'
                plot_contour(ctx,key,grid,plots/image,mode)
                links.append((system+' — '+meta['solid_name']+' contours','plots/'+image))
                contour_metrics.append(dict(system=system,component_index=c,
                    x_only_vs_code11_ln_gamma_RMSE=float(np.sqrt(np.mean((newmean-grid.code11_ln_gamma_mean)**2))),
                    current_vs_code11_ln_gamma_RMSE=float(np.sqrt(np.mean((grid.current_ln_gamma_mean-grid.code11_ln_gamma_mean)**2))),
                    max_T_axis_range=float(pd.DataFrame(dict(x=grid.x_i,y=newmean)).groupby('x').y.agg(lambda v:v.max()-v.min()).max()),
                    **ctx['flags'][key]))
            central_branches,stable=phase_from_means(x1,mean_branches,[props[(system,c)] for c in (0,1)])
            new=pd.DataFrame(dict(x1=x1,branch_0_K=central_branches[0],branch_1_K=central_branches[1],stable_liquidus_K=stable))
            stable_draws=np.fmax(draw_branches[0],draw_branches[1])
            if has_sd:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    low,high=np.nanquantile(stable_draws,[.025,.975],axis=0)
                    sd=np.nanstd(stable_draws,axis=0,ddof=1)
                new['property_lower_95_K']=low;new['property_upper_95_K']=high;new['property_SD_K']=sd
                new['root_coverage_fraction']=np.isfinite(stable_draws).mean(axis=0)
                for c in (0,1):
                    new['branch_'+str(c)+'_coverage_fraction']=np.isfinite(draw_branches[c]).mean(axis=0)
                np.savez_compressed(plots/(stem+'_property_draws.npz'),x1=x1,stable_liquidus_K=stable_draws,
                    branch_0_K=draw_branches[0],branch_1_K=draw_branches[1])
            else:
                for col in ('property_lower_95_K','property_upper_95_K','property_SD_K','root_coverage_fraction'):
                    new[col]=np.nan
            new.to_csv(plots/(stem+'_phase_curve.csv'),index=False)
            teacher=reference_curve(ctx,system)
            chosen_rows=set(ctx['chosen'].loc[ctx['chosen'].system.eq(system),'Source Row'].astype(int)) if system!=HOLDOUT else set()
            for row in ctx['raw'][system].itertuples(index=False,name=None):
                x,t,source_row=row
                exact_means=[]
                for c in (0,1):
                    meta=ctx['metadata'][(system,c)]
                    m,_=models[meta['primary_key']].predict_x([x if c==0 else 1-x],meta['partner_key'],meta['partner_descriptor'],variance=False)
                    exact_means.append(m)
                _,exact=phase_from_means(np.array([x]),exact_means,[props[(system,c)] for c in (0,1)])
                for name,pred in [('Code 11',np.interp(x,teacher.x1,teacher.stable_liquidus_K)),
                    ('Current x,T',np.interp(x,oldphase.x1,oldphase.central_liquidus_K)),
                    ('New x-only',np.interp(x,new.x1,new.stable_liquidus_K))]:
                    predictions.append(dict(system=system,source_row=int(source_row),x1=x,T_observed_K=t,
                        model=name,predicted_liquidus_K=pred,error_K=pred-t,
                        new_analytic_at_observed_x_K=float(exact[0]) if name=='New x-only' else np.nan,
                        heldout_system=system==HOLDOUT,used_for_fitting=int(source_row) in chosen_rows,
                        code11_optimizer_warning=any(ctx['flags'][(system,c)]['code11_optimizer_warning'] for c in (0,1))))
            phase_metrics.append(dict(system=system,n_central_finite=int(np.isfinite(stable).sum()),
                minimum_property_root_coverage=float(new.root_coverage_fraction.min()) if has_sd else np.nan,
                multiple_positive_SLE_roots=0,
                invalid_central_branch_grid_points=int(sum(np.sum(~np.isfinite(b[1:-1])) for b in central_branches)),
                property_uncertainty_assigned=has_sd,
                liquidus_vs_code11_RMSE_K=float(np.sqrt(np.mean((stable-teacher.stable_liquidus_K.to_numpy())**2)))))
            image=stem+'_sle.png';plot_phase(ctx,system,oldphase,new,plots/image,mode)
            links.append((system+' — phase comparison','plots/'+image))
            pd.DataFrame(predictions).to_csv(case/'experimental_liquidus_predictions.csv',index=False)
            pd.DataFrame(phase_metrics).to_csv(case/'phase_metrics.csv',index=False)
            pd.DataFrame(contour_metrics).to_csv(case/'contour_metrics.csv',index=False)
        scores=score(pd.DataFrame(predictions));scores.to_csv(case/'liquidus_summary.csv',index=False)
        write_index(case/'index.html',str(points)+' point(s): '+mode+' without GP temperature',
            'Same selected experiments, gamma targets, holdout, descriptor and pure-property draws. GP(x,partner) is independent of query T; T still enters target inference and SLE. Current x,T models and Code 11 remain visible. Primary metrics use the same 101-point phase grids; exact new-model values at observed x are an additional diagnostic. Code 11 used local data in the held-out system and is a reference there, not a held-out competitor.',
            [('Liquidus scores','liquidus_summary.csv'),('Predictions and split labels','experimental_liquidus_predictions.csv'),
             ('Phase coverage','phase_metrics.csv'),('Contour metrics','contour_metrics.csv'),('Selected target residuals','selected_target_fit.csv'),
             ('Fit status','fit_summary.csv')]+links,scores.to_html(index=False))
        dump(case/'COMPLETED.json',dict(mixtures=31,contour_plots=62,phase_plots=31))
    return str(out)


def summary_plot(summary,path):
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    groups=[(False,True,'Selected compositions'),(False,False,'Unselected compositions, known mixtures'),
            (True,False,'Held-out chemical system')]
    variants=[('Code 11','identity','Code 11','black'),
        ('Current x,T','identity','x,T + identity','tab:blue'),
        ('New x-only','identity','x + identity','tab:orange'),
        ('Current x,T','descriptor','x,T + descriptor','tab:cyan'),
        ('New x-only','descriptor','x + descriptor','goldenrod')]
    for row,p in enumerate((1,2)):
        for col,(heldout,fitted,title) in enumerate(groups):
            ax=axes[row,col];heights=[];coverage=[]
            for model,mode,label,color in variants:
                selected=summary[(summary.points_per_branch==p)&(summary.partner_mode==mode)&
                    (summary.model==model)&(summary.heldout_system==heldout)&(summary.used_for_fitting==fitted)]
                heights.append(float(selected.RMSE_K.iloc[0]) if len(selected) else np.nan)
                coverage.append((int(selected.n_finite.iloc[0]),int(selected.n_total.iloc[0])) if len(selected) else (0,0))
            bars=ax.bar(np.arange(5),heights,color=[v[3] for v in variants])
            ax.set_xticks(np.arange(5),[v[2] for v in variants],rotation=25,ha='right',fontsize=8)
            ax.set(title=str(p)+' point(s): '+title,ylabel='Liquidus RMSE / K')
            ax.bar_label(bars,labels=[format(v,'.2f') if np.isfinite(v) else 'missing' for v in heights],padding=3,fontsize=8)
            ax.margins(y=.18);ax.grid(axis='y',alpha=.2)
            ax.text(.02,.95,'Finite predictions: '+', '.join(str(a)+'/'+str(b) for a,b in coverage),
                transform=ax.transAxes,va='top',fontsize=7)
    fig.suptitle('Removing temperature from GP prediction — same sparse selections and evaluation splits\n'+
        'Pure-property central-value liquidus scores; Code 11 used local data in the held-out system and is a reference there.',fontsize=11)
    fig.savefig(path,dpi=140);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=args.output or ROOT/'data/output/20261201'/('composition_partner_gp_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=args.resume)
    print('OUTPUT',root,flush=True)
    before=source_hashes()
    comparison_inputs=root/'comparison_inputs';comparison_inputs.mkdir(exist_ok=True)
    input_records=[]
    for name in ('selected_properties_with_pure_property_SD.csv','shared_property_draws.csv',
                 'melting_point_SD_eligibility.csv','fusion_enthalpy_SD_eligibility.csv','run_manifest.json'):
        target=comparison_inputs/name;shutil.copy2(BASELINE/name,target)
        input_records.append(dict(file=name,source=str((BASELINE/name).relative_to(ROOT)),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    pd.DataFrame(input_records).to_csv(comparison_inputs/'source_hashes.csv',index=False)
    manifest=dict(date='2026-12-01',current_comparison=str(BASELINE.relative_to(ROOT)),
        original_models=str(SOURCE.relative_to(ROOT)),source_hashes_before=before,
        inputs='Primary mole fraction x_i plus partner identity or existing calculated molar refractivity. One GP per pure primary. No GP temperature coordinate.',
        labels='Same SLE-inferred central ln(gamma), same 1/2 point budgets, same gamma=1 constraints. Observed T is used to derive labels, not as GP input.',
        anchor_compression='Once T is removed, the 100 x=1 gamma=1 rows per branch coincide. Exact Gaussian compression preserves their fixed total noise precision; experimental rows unchanged.',
        fitting='One-dimensional private RQ kernels fitted by training-only penalized MLL, then frozen while rho/descriptor sharing is fitted with the retained architecture and priors. No holdout-based tuning.',
        uncertainty='Same 512 compound-wise Tm/Hfus positive input draws and eligibility as current comparison. Fixed-kernel target and phase propagation. No mixture T/x uncertainty; GP latent and property-induced SD separate.',
        sle='Algebraic positive-temperature solution from ln(gamma(x,partner)); at most one finite positive T per branch/x. Nonpositive inverse temperatures are left unresolved, not clipped.',
        comparison='Current x,T central fits/property bands and Code 11 kept intact. Code 11 is locally trained in designated held-out system; sharing models exclude that system.',
        evaluation='Same stored 101-point composition grids and interpolation at observed compositions for primary metrics, including missing predictions. Exact new analytic temperatures also recorded separately.',
        tests='No test suite added or run; requested model fits and scientific reporting executed.')
    dump(root/'run_manifest.json',manifest)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(run_points,(root,p)) for p in (1,2)]):
            print('POINT BUDGET COMPLETED',future.result(),flush=True)
    summaries=[];warning_scores=[]
    for p in (1,2):
        for mode in ('identity','descriptor'):
            case=root/('points_'+str(p))/mode
            s=pd.read_csv(case/'liquidus_summary.csv');s['points_per_branch']=p;s['partner_mode']=mode;summaries.append(s)
            predictions=pd.read_csv(case/'experimental_liquidus_predictions.csv')
            for warning,g in predictions.groupby('code11_optimizer_warning'):
                w=score(g);w['points_per_branch']=p;w['partner_mode']=mode;w['code11_optimizer_warning']=bool(warning);warning_scores.append(w)
    summary=pd.concat(summaries,ignore_index=True);summary.to_csv(root/'liquidus_summary.csv',index=False)
    pd.concat(warning_scores,ignore_index=True).to_csv(root/'liquidus_summary_by_code11_warning.csv',index=False)
    summary_plot(summary,root/'liquidus_comparison.png')
    after=source_hashes();dump(root/'source_preservation.json',dict(before=before,after=after,workbooks_unchanged=before==after))
    hashes=[]
    for relative in FILES:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target);hashes.append(dict(file=relative,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    pd.DataFrame(hashes).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    write_index(root/'index.html','Can GP temperature be removed?',
        'Additional composition/partner GPs alongside the retained x,T models and Code 11. Temperature is absent from GP prediction, but observed temperatures still determine inferred activity targets and SLE. Results are separated by selected compositions, unselected compositions within known mixtures and a held-out chemical system. Original models, source workbooks and uncertainty results remain unchanged.',
        [(str(p)+' point(s), '+m,'points_'+str(p)+'/'+m+'/index.html') for p in (1,2) for m in ('identity','descriptor')]+
        [('Retained x,T pure-property comparison','../'+BASELINE.name+'/index.html'),
         ('Liquidus comparison figure','liquidus_comparison.png'),('All liquidus scores','liquidus_summary.csv'),('Scores split by Code 11 warning','liquidus_summary_by_code11_warning.csv'),
         ('Assumptions and provenance','run_manifest.json'),('Source preservation','source_preservation.json'),
         ('Method documentation','source_snapshot/models/COMPOSITION_PARTNER_GP.md')],summary.to_html(index=False))
    dump(root/'COMPLETED.json',dict(cases=4,mixtures_per_case=31,contour_plots=248,phase_plots=124,workbooks_unchanged=before==after))
    print('COMPLETED',root,flush=True)


if __name__=='__main__':
    main()
