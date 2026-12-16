"""Direct SLE-temperature GPs compared with retained activity-coefficient GPs."""
import argparse
import hashlib
import json
import multiprocessing
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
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
from models.direct_liquidus_gp import DirectLiquidusGP,DirectTmResponse,fit_private_temperature,TEMPERATURE_SCALE_K
from data_processing.run_partner_sharing_study import context,slug,dump,write_index,reference_curve,HOLDOUT,snapshot
from data_processing.melting_point_std_inputs import source_hashes
from data_processing.compare_composition_partner_gp import score

BASELINE=ROOT/'data/output/20261201/pure_property_std_092646_565305'
PREVIOUS=ROOT/'data/output/20261201/composition_partner_gp_113302_075867'
FILES=['models/direct_liquidus_gp.py','data_processing/compare_direct_liquidus_gp.py',
    'models/DIRECT_LIQUIDUS_GP.md','models/composition_partner_gp.py','models/partner_sharing_gp.py',
    'data_processing/run_partner_sharing_study.py','data_processing/compare_composition_partner_gp.py',
    'data_processing/melting_point_std_inputs.py']


def temperature_frame(ctx,properties):
    props={(p.system,int(p.component_index)):p._asdict() for p in properties.itertuples(index=False)}
    rows=[]
    for system in sorted({s for s,c in ctx['metadata']}):
        if system==HOLDOUT:
            continue
        meta=ctx['metadata'][(system,0)];p0,p1=props[(system,0)],props[(system,1)]
        common=dict(system=system,primary_name=meta['solid_name'],partner_name=meta['partner_name'],
            primary_key=meta['primary_key'],partner_key=meta['partner_key'],
            partner_descriptor=meta['partner_descriptor'],primary_Tm_K=p0['Tm_K'],partner_Tm_K=p1['Tm_K'],primary_Tm_source_type=p0['Tm_source_type'],partner_Tm_source_type=p1['Tm_source_type'])
        chosen=ctx['chosen'][ctx['chosen'].system.eq(system)].drop_duplicates('Source Row')
        for _,row in chosen.iterrows():
            rows.append(dict(**common,x_i=float(row.x1),x1=float(row.x1),T_K=float(row.T_K),
                source_row=int(row['Source Row']),original_solid_component_index=int(row.component_index),
                data_role='training_observation'))
        for x,t in ((0.,p1['Tm_K']),(1.,p0['Tm_K'])):
            rows.append(dict(**common,x_i=x,x1=x,T_K=t,source_row=np.nan,original_solid_component_index=np.nan,
                data_role='pure_melting_endpoint'))
    frame=pd.DataFrame(rows)
    frame['endpoint_mean_K']=frame.x_i*frame.primary_Tm_K+(1-frame.x_i)*frame.partner_Tm_K
    frame['temperature_residual_scaled']=(frame.T_K-frame.endpoint_mean_K)/TEMPERATURE_SCALE_K
    return frame


def plot_phase(ctx,system,old,new,teacher,predictions,path,mode):
    fig,(ax,res)=plt.subplots(2,1,figsize=(11,8),gridspec_kw=dict(height_ratios=[3,1.3]),layout='constrained',sharex=True)
    ax.plot(teacher.x1,teacher.stable_liquidus_K,c='black',lw=2,label='Code 11')
    ax.plot(old.x1,old.central_liquidus_K,c='tab:blue',lw=2,ls='--',label='GP(x,T,'+mode+') -> ln(gamma) -> SLE')
    ax.plot(new.x1,new.direct_temperature_K,c='tab:orange',lw=2,label='GP(x,'+mode+') -> SLE T directly')
    if old.property_lower_95_K.notna().any():
        ax.fill_between(old.x1,old.property_lower_95_K,old.property_upper_95_K,color='tab:blue',alpha=.10,label='Activity GP: Tm + Hfus spread')
    ax.fill_between(new.x1,new.direct_temperature_K-1.96*new.conditional_GP_SD_K,
        new.direct_temperature_K+1.96*new.conditional_GP_SD_K,color='gray',alpha=.15,label='Direct GP: conditional +/-1.96 SD')
    if new.Tm_lower_95_K.notna().any():
        ax.fill_between(new.x1,new.Tm_lower_95_K,new.Tm_upper_95_K,color='tab:orange',alpha=.22,label='Direct GP: pure-Tm spread only')
    raw=ctx['raw'][system]
    ax.scatter(raw.x1,raw.T_K,c='gray',s=23,label='Observed SLE',zorder=5)
    if system!=HOLDOUT:
        chosen=ctx['chosen'][ctx['chosen'].system.eq(system)]
        ax.scatter(chosen.x1,chosen.T_K,marker='*',s=115,facecolors='none',edgecolors='black',label='Same selected experiments',zorder=6)
    for model,color in [('Code 11','black'),('Activity GP(x,T)','tab:blue'),('Direct temperature GP','tab:orange')]:
        group=predictions[predictions.model.eq(model)]
        res.scatter(group.x1,group.error_K,s=19,c=color,label=model)
    res.axhline(0,c='black',lw=.8);res.grid(alpha=.2)
    res.set(xlabel='Stored component-1 mole fraction x1',ylabel='Prediction - observed / K',xlim=(0,1))
    notice=[]
    if system==HOLDOUT:
        notice.append('Held-out system; Code 11 used local selected points')
    if any(ctx['flags'][(system,c)]['code11_optimizer_warning'] for c in (0,1)):
        notice.append('Code 11 optimizer warning')
    if any(ctx['flags'][(system,c)]['numerically_fragile_reference'] for c in (0,1)):
        notice.append('Ill-conditioned Code 11 reference')
    ax.set(title=system+'\n'+'; '.join(notice)+'\nDirect full-curve temperature regression; same sparse experiment budget',ylabel='Liquidus temperature / K')
    ax.grid(alpha=.2);ax.legend(fontsize=7,loc='best')
    fig.savefig(path,dpi=135);plt.close(fig)


def plot_gap_map(ctx,system,teacher,old,new,path,mode):
    raw=ctx['raw'][system];x=new.x1.to_numpy()
    low=min(float(raw.T_K.min()),float(new.direct_temperature_K.min()),float(teacher.stable_liquidus_K.min()))-30.
    high=max(float(raw.T_K.max()),float(new.direct_temperature_K.max()),float(old.central_liquidus_K.max()))+30.
    temps=np.linspace(low,high,90);xx,tt=np.meshgrid(x,temps)
    curves=[teacher.stable_liquidus_K.to_numpy(),old.central_liquidus_K.to_numpy(),new.direct_temperature_K.to_numpy()]
    fields=[tt-c[None,:] for c in curves]
    limit=max(1.,max(float(np.nanmax(np.abs(z))) for z in fields))
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained',sharex=True,sharey=True)
    labels=['Code 11 liquidus','Activity GP(x,T,'+mode+') liquidus','Direct GP(x,'+mode+') liquidus']
    for ax,label,z in zip(axes,labels,fields):
        cf=ax.contourf(xx,tt,z,levels=np.linspace(-limit,limit,31),cmap='coolwarm',extend='both')
        ax.contour(xx,tt,z,levels=[0.],colors='black',linewidths=2)
        ax.scatter(raw.x1,raw.T_K,s=16,c='gray',edgecolors='white',linewidths=.3)
        if system!=HOLDOUT:
            chosen=ctx['chosen'][ctx['chosen'].system.eq(system)]
            ax.scatter(chosen.x1,chosen.T_K,marker='*',s=85,facecolors='none',edgecolors='lime')
        ax.set(title=label,xlabel='Component-1 mole fraction x1',ylabel='Display temperature / K')
        fig.colorbar(cf,ax=ax,label='Display T - predicted liquidus T / K')
    notice='Held-out system: Code 11 was locally trained. ' if system==HOLDOUT else ''
    if any(ctx['flags'][(system,c)]['code11_optimizer_warning'] for c in (0,1)):
        notice+='Code 11 optimizer warning. '
    fig.suptitle(system+'\n'+notice+'\nSigned distance to the predicted liquidus; black zero line is the phase curve. Display T is not a direct-GP input.',fontsize=10)
    fig.savefig(path,dpi=125);plt.close(fig)


def summary_plot(summary,path):
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    variants=[('Code 11','identity','Code 11','black'),
        ('Activity GP(x,T)','identity','Activity + identity','tab:blue'),
        ('Direct temperature GP','identity','Direct T + identity','tab:orange'),
        ('Activity GP(x,T)','descriptor','Activity + descriptor','tab:cyan'),
        ('Direct temperature GP','descriptor','Direct T + descriptor','goldenrod')]
    for row,p in enumerate((1,2)):
        for col,(heldout,fitted,title) in enumerate([(False,True,'Selected compositions'),(False,False,'Unselected, known mixtures'),(True,False,'Held-out chemical system')]):
            ax=axes[row,col];values=[];n=[]
            for model,mode,label,color in variants:
                g=summary[(summary.points_per_branch==p)&(summary.partner_mode==mode)&(summary.model==model)&
                    (summary.heldout_system==heldout)&(summary.used_for_fitting==fitted)]
                values.append(float(g.RMSE_K.iloc[0]));n.append(str(int(g.n_finite.iloc[0]))+'/'+str(int(g.n_total.iloc[0])))
            bars=ax.bar(np.arange(5),values,color=[v[3] for v in variants])
            ax.set_xticks(np.arange(5),[v[2] for v in variants],rotation=25,ha='right',fontsize=8)
            ax.bar_label(bars,labels=[format(v,'.2f') for v in values],padding=3,fontsize=8)
            ax.set_title(str(p)+' point(s) per branch\n'+title,fontsize=11)
            ax.set_ylabel('Liquidus RMSE / K')
            ax.text(.02,.95,'Finite predictions: '+', '.join(n),transform=ax.transAxes,va='top',fontsize=7)
            ax.margins(y=.18);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Direct SLE-temperature GP versus activity-coefficient GP and Code 11\n'+
        'Same selected experiments and splits; Code 11 used local data in the held-out system and is a reference there.',fontsize=11)
    fig.savefig(path,dpi=140);plt.close(fig)


def run_points(payload):
    root,points=payload;torch.set_num_threads(1)
    out=root/('points_'+str(points));out.mkdir(exist_ok=True)
    ctx=context(points);snapshot(ctx,out/'baseline_inputs')
    properties=pd.read_csv(BASELINE/'selected_properties_with_pure_property_SD.csv')
    props={(p.system,int(p.component_index)):p._asdict() for p in properties.itertuples(index=False)}
    frame=temperature_frame(ctx,properties);frame.to_csv(out/'direct_temperature_training.csv',index=False)
    private_dir=out/'private_temperature_fits';private_dir.mkdir(exist_ok=True);records={}
    for system,group in frame.groupby('system'):
        path=private_dir/(slug(system)+'.json')
        record=json.loads(path.read_text()) if path.exists() else fit_private_temperature(group)
        dump(path,record);records[system]=record
    eligible=properties[properties.Tm_std_applied].drop_duplicates('component_name').sort_values('component_name')
    names=eligible.component_name.tolist();sd_tm=eligible.Tm_std_K.to_numpy(float)
    draws=pd.read_csv(BASELINE/'shared_property_draws.csv')
    deltas=np.column_stack([draws[slug(row.component_name)+'_Tm_K'].to_numpy()-row.Tm_K for row in eligible.itertuples(index=False)])
    for mode in ('identity','descriptor'):
        case=out/mode
        if (case/'COMPLETED.json').exists():
            print('REUSED CASE',points,mode,flush=True);continue
        case.mkdir(exist_ok=True);model_dir=case/'models';model_dir.mkdir(exist_ok=True)
        models={};fits=[];target_rows=[]
        for primary,group in frame.groupby('primary_key'):
            local={g.partner_key.iloc[0]:records[system] for system,g in group.groupby('system')}
            model=DirectLiquidusGP(group,local,mode=='descriptor');name=group.primary_name.iloc[0]
            path=model_dir/(slug(name)+'.pt');record_path=path.with_suffix('.json')
            if path.exists() and record_path.exists():
                state=torch.load(path,map_location='cpu',weights_only=True)
                if not torch.equal(state['train_x'],model.x) or not torch.equal(state['train_y'],model.y):
                    raise ValueError('Direct-temperature checkpoint training data differ')
                model.model.load_state_dict(state['state_dict']);model.fit_record=json.loads(record_path.read_text())['fit']
                model.kernel.rho.requires_grad_(False);model.kernel.log_descriptor_scale.requires_grad_(False)
            else:
                print('FIT DIRECT T',points,mode,name,flush=True);model.fit()
            models[primary]=model;dump(record_path,model.record())
            torch.save(dict(state_dict=model.model.state_dict(),train_x=model.x,train_y=model.y),path)
            fits.append(dict(primary_name=name,n_training_partners=len(local),**model.fit_record))
            for row in group[group.data_role.eq('training_observation')].itertuples(index=False):
                mu,_=model.predict_temperature([row.x_i],row.partner_key,row.partner_descriptor,row.primary_Tm_K,row.partner_Tm_K,variance=False)
                target_rows.append(dict(system=row.system,source_row=int(row.source_row),x1=row.x1,
                    T_observed_K=row.T_K,T_predicted_K=mu[0],error_K=mu[0]-row.T_K))
        pd.DataFrame(fits).to_csv(case/'fit_summary.csv',index=False)
        pd.DataFrame(target_rows).to_csv(case/'selected_temperature_fit.csv',index=False)
        responses={key:DirectTmResponse(model,names) for key,model in models.items()}
        plots=case/'plots';plots.mkdir(exist_ok=True)
        predictions=[];phase_metrics=[];links=[]
        for system in sorted({s for s,c in ctx['metadata']}):
            print('REPORT DIRECT T',points,mode,system,flush=True)
            meta=ctx['metadata'][(system,0)];p0,p1=props[(system,0)],props[(system,1)]
            stem=slug(system);primary=meta['primary_key'];model=models[primary]
            oldpath=BASELINE/('points_'+str(points))/mode/'plots'/(stem+'_property_uncertainty_phase_curve.csv')
            old=pd.read_csv(oldpath);old.to_csv(plots/(stem+'_activity_phase_curve.csv'),index=False)
            teacher=reference_curve(ctx,system);teacher.to_csv(plots/(stem+'_code11_phase_curve.csv'),index=False)
            x=old.x1.to_numpy()
            mu,sd=model.predict_temperature(x,meta['partner_key'],meta['partner_descriptor'],p0['Tm_K'],p1['Tm_K'])
            response=responses[primary].predict(x,meta['partner_key'],meta['partner_descriptor'],meta['solid_name'],meta['partner_name'])
            applied=bool(np.any(np.abs(response)>1e-12))
            new=pd.DataFrame(dict(x1=x,direct_temperature_K=mu,conditional_GP_SD_K=sd,conditional_GP_variance_K2=sd**2))
            if applied:
                samples=mu[:,None]+response@deltas.T
                low,high=np.quantile(samples,[.025,.975],axis=1)
                variance=(response**2)@(sd_tm**2)
                new['Tm_lower_95_K']=low;new['Tm_upper_95_K']=high
                new['Tm_variance_K2']=variance;new['Tm_SD_K']=np.sqrt(variance)
                new['combined_conditional_variance_K2']=sd**2+variance
                new['fraction_nonpositive_property_draws']=(samples<=0).mean(axis=1)
                np.savez_compressed(plots/(stem+'_Tm_temperature_draws.npz'),x1=x,temperature_K=samples.T)
            else:
                for col in ('Tm_lower_95_K','Tm_upper_95_K','Tm_variance_K2','Tm_SD_K','combined_conditional_variance_K2','fraction_nonpositive_property_draws'):
                    new[col]=np.nan
            for j,name in enumerate(names):
                new[slug(name)+'_dT_dTm']=response[:,j]
            new.to_csv(plots/(stem+'_direct_phase_curve.csv'),index=False)
            raw=ctx['raw'][system]
            observed_mu,observed_sd=model.predict_temperature(raw.x1.to_numpy(),meta['partner_key'],meta['partner_descriptor'],p0['Tm_K'],p1['Tm_K'])
            chosen_rows=set(ctx['chosen'].loc[ctx['chosen'].system.eq(system),'Source Row'].astype(int)) if system!=HOLDOUT else set()
            system_predictions=[]
            for index,(_,row) in enumerate(raw.iterrows()):
                for label,value in [('Code 11',np.interp(row.x1,teacher.x1,teacher.stable_liquidus_K)),
                    ('Activity GP(x,T)',np.interp(row.x1,old.x1,old.central_liquidus_K)),
                    ('Direct temperature GP',np.interp(row.x1,x,mu))]:
                    system_predictions.append(dict(system=system,source_row=int(row['Source Row']),x1=row.x1,T_observed_K=row.T_K,
                        model=label,predicted_liquidus_K=value,error_K=value-row.T_K,
                        direct_at_observed_x_K=observed_mu[index] if label=='Direct temperature GP' else np.nan,
                        direct_conditional_GP_SD_K=observed_sd[index] if label=='Direct temperature GP' else np.nan,
                        heldout_system=system==HOLDOUT,used_for_fitting=int(row['Source Row']) in chosen_rows,
                        code11_optimizer_warning=any(ctx['flags'][(system,c)]['code11_optimizer_warning'] for c in (0,1))))
            predictions.extend(system_predictions)
            phase_metrics.append(dict(system=system,heldout_system=system==HOLDOUT,
                n_finite_central_predictions=int(np.isfinite(mu).sum()),n_nonpositive_central_predictions=int((mu<=0).sum()),
                maximum_fraction_nonpositive_property_draws=float(new.fraction_nonpositive_property_draws.max()) if applied else np.nan,
                pure_Tm_spread_applied=applied,primary_Tm_source_type=p0['Tm_source_type'],partner_Tm_source_type=p1['Tm_source_type'],
                all_endpoint_means_from_literature=p0['Tm_source_type']=='literature' and p1['Tm_source_type']=='literature',
                maximum_conditional_GP_SD_K=float(sd.max()),
                direct_vs_code11_curve_RMSE_K=float(np.sqrt(np.mean((mu-teacher.stable_liquidus_K.to_numpy())**2)))))
            image=stem+'_phase_comparison.png'
            plot_phase(ctx,system,old,new,teacher,pd.DataFrame(system_predictions),plots/image,mode)
            links.append((system+' — phase and residuals','plots/'+image))
            image=stem+'_temperature_gap_contours.png'
            plot_gap_map(ctx,system,teacher,old,new,plots/image,mode)
            links.append((system+' — temperature-gap contours','plots/'+image))
            pd.DataFrame(predictions).to_csv(case/'experimental_liquidus_predictions.csv',index=False)
            pd.DataFrame(phase_metrics).to_csv(case/'phase_metrics.csv',index=False)
        scores=score(pd.DataFrame(predictions));scores.to_csv(case/'liquidus_summary.csv',index=False)
        write_index(case/'index.html',str(points)+' point(s) per original branch: direct SLE temperature, '+mode,
            'Direct GP fits the full liquidus using both branches selected temperatures and one pure-Tm endpoint at each end. No activity coefficients or fusion enthalpies enter this model. Same experiment selections and held-out system. GP and pure-Tm spread are separate; old activity-GP bands include Tm and Hfus. Code 11 used local data in the held-out system. Primary scores use the same 101-point phase grid for all models; exact direct predictions are a separate diagnostic.',
            [('Liquidus scores','liquidus_summary.csv'),('Predictions and split labels','experimental_liquidus_predictions.csv'),
             ('Selected temperature residuals','selected_temperature_fit.csv'),('Phase diagnostics','phase_metrics.csv'),('Fit records','fit_summary.csv')]+links,
            scores.to_html(index=False))
        dump(case/'COMPLETED.json',dict(mixtures=31,phase_comparisons=31,temperature_gap_contours=31))
    return str(out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=args.output or ROOT/'data/output/20261201'/('direct_liquidus_gp_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=args.resume);print('OUTPUT',root,flush=True)
    before=source_hashes()
    comparison=root/'comparison_inputs';comparison.mkdir(exist_ok=True)
    properties=pd.read_csv(BASELINE/'selected_properties_with_pure_property_SD.csv')
    properties[[c for c in properties.columns if c in ['system','component_index','component_name','Tm_K','Tm_std_K','Tm_std_applied','Tm_std_status','Tm_source_type','Tm_SD_source_cell','Tm_SD_source_workbook']]].to_csv(comparison/'pure_Tm_inputs.csv',index=False)
    properties.loc[properties.Tm_source_type.ne('literature'),
        ['system','component_index','component_name','Tm_K','Tm_source_type','Tm_std_applied']].to_csv(root/'inherited_endpoint_sources.csv',index=False)
    draws=pd.read_csv(BASELINE/'shared_property_draws.csv')
    draws[['draw_index']+[c for c in draws if c.endswith('_Tm_K')]].to_csv(comparison/'shared_Tm_draws_K.csv',index=False)
    shutil.copy2(BASELINE/'melting_point_SD_eligibility.csv',comparison/'melting_point_SD_eligibility.csv')
    manifest=dict(date='2026-12-01',activity_comparison=str(BASELINE.relative_to(ROOT)),
        previous_no_T_activity_comparison=str(PREVIOUS.relative_to(ROOT)),source_hashes_before=before,
        target='Full observed liquidus temperature in K; no activity inference or SLE inversion for new model.',
        grouping='One full-curve GP per stored component 1 (six primary groups), partners are stored component 2. x=x1 throughout. Both branch selections enter the same whole-curve task.',
        experiments='Exact existing one/two selected experimental points per solid branch, deduplicated by source row. Held-out system excluded from all fits and tuning.',
        inherited_property_provenance='Selected endpoint means retain source types; one urea + tetramethylammonium bromide endpoint is quadratic SLE extrapolation, with no assigned SD. Comparisons are conditional on these inherited benchmark properties.',
        boundaries='One pure-Tm endpoint per end of each training mixture; old gamma=1 temperature-spanning anchors are excluded, since they are not observed SLE temperatures.',
        mean='Linear pure-Tm endpoint connection; GP learns direct temperature residual divided by fixed 100 K scale. Known pure Tm is endpoint metadata, not a mixture-temperature predictor.',
        covariance='Same composition/partner shared-plus-private RQ family and existing molar-refractivity descriptor. Private direct-temperature fits use training-only penalized MLL; sharing prior and bounds retained.',
        uncertainty='No mixture-temperature uncertainty assigned. Fixed scaled nugget is statistical/numerical regularization, not a claimed experimental SD. Conditional GP latent SD reported separately.',
        pure_properties='Only supported pure-Tm source spreads propagate through endpoint targets and mean function, shared across partners. Same 512 positive draws as retained run. Hfus plays no role in direct regression.',
        response='At frozen kernels, dT(q)/dTm_c = w_c(q) - K(q,X) C^-1 w_c(X_experimental). Endpoint residuals remain zero as endpoint mean/targets move together.',
        evaluation='Same 101-point x grids and interpolation at observed x for primary comparison scores. Exact direct predictions at observation x are also saved. Selected, unselected known-mixture and held-out-system results separate.',
        plots='Phase curves with observation residuals; signed temperature-gap maps display T_axis - predicted_liquidus(x), in K for all models. These are not activity-coefficient contours and display T is not a direct-GP feature.',
        caveat='Full-curve direct regression differs from per-solid activity regression in target, mean and pooling of both branch selections. Comparisons assess these explicit models, not a pure causal effect of the target transform.',
        tests='No test suite added or run; requested scientific model fitting and reporting executed.')
    dump(root/'run_manifest.json',manifest)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(run_points,(root,p)) for p in (1,2)]):
            print('POINT BUDGET COMPLETED',future.result(),flush=True)
    summaries=[];phases=[];warning_scores=[];fit_summary=[]
    for p in (1,2):
        for mode in ('identity','descriptor'):
            case=root/('points_'+str(p))/mode
            s=pd.read_csv(case/'liquidus_summary.csv');s['points_per_branch']=p;s['partner_mode']=mode;summaries.append(s)
            ph=pd.read_csv(case/'phase_metrics.csv');ph['points_per_branch']=p;ph['partner_mode']=mode;phases.append(ph)
            f=pd.read_csv(case/'selected_temperature_fit.csv')
            fit_summary.append(dict(points_per_branch=p,partner_mode=mode,n_selected=len(f),max_abs_exact_temperature_error_K=float(f.error_K.abs().max())))
            all_predictions=pd.read_csv(case/'experimental_liquidus_predictions.csv')
            for warning,g in all_predictions.groupby('code11_optimizer_warning'):
                w=score(g);w['points_per_branch']=p;w['partner_mode']=mode;w['code11_optimizer_warning']=bool(warning);warning_scores.append(w)
    summary=pd.concat(summaries,ignore_index=True);summary.to_csv(root/'liquidus_summary.csv',index=False)
    pd.concat(phases,ignore_index=True).to_csv(root/'phase_metrics.csv',index=False)
    pd.concat(warning_scores,ignore_index=True).to_csv(root/'liquidus_summary_by_code11_warning.csv',index=False)
    pd.DataFrame(fit_summary).to_csv(root/'selected_temperature_fit_summary.csv',index=False)
    summary_plot(summary,root/'liquidus_comparison.png')
    after=source_hashes();dump(root/'source_preservation.json',dict(before=before,after=after,workbooks_unchanged=before==after))
    hashes=[]
    for relative in FILES:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target);hashes.append(dict(file=relative,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    pd.DataFrame(hashes).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    write_index(root/'index.html','Direct SLE-temperature GP versus activity-coefficient models',
        'Direct GP(x,partner) predicts the full liquidus temperature. Same selected experiments, point budgets and held-out system. No gamma or Hfus enters the new fit. Known pure melting points define endpoint constraints and a linear prior mean. Original Code 11 and activity-model outputs remain unchanged. Code 11 is locally trained in the held-out system, not an equivalent held-out competitor.',
        [(str(p)+' point(s), '+m,'points_'+str(p)+'/'+m+'/index.html') for p in (1,2) for m in ('identity','descriptor')]+
        [('Liquidus comparison figure','liquidus_comparison.png'),('All liquidus scores','liquidus_summary.csv'),
         ('Scores by Code 11 warning','liquidus_summary_by_code11_warning.csv'),('Selected direct-temperature fits','selected_temperature_fit_summary.csv'),
         ('Phase diagnostics','phase_metrics.csv'),('Inherited non-literature endpoint sources','inherited_endpoint_sources.csv'),('Retained x,T activity model','../'+BASELINE.name+'/index.html'),
         ('Previous x-only activity model','../'+PREVIOUS.name+'/index.html'),
         ('Assumptions and provenance','run_manifest.json'),('Source preservation','source_preservation.json'),
         ('Method documentation','source_snapshot/models/DIRECT_LIQUIDUS_GP.md')],summary.to_html(index=False))
    dump(root/'COMPLETED.json',dict(cases=4,mixtures_per_case=31,phase_comparisons=124,temperature_gap_contours=124,workbooks_unchanged=before==after))
    print('COMPLETED',root,flush=True)


if __name__=='__main__':
    main()
