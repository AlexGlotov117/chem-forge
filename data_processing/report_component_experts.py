"""Scientific reporting for dense symmetric liquidus experts."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data_processing.run_partner_sharing_study import slug,dump,write_index,reference_curve,HOLDOUT
from data_processing.run_component_expert_study import STAGES,BASELINE,request


def posterior_phase(ctx,collection,system,samples=512):
    x=np.linspace(0,1,101)
    queries=[request(ctx,system,c,v if c==0 else 1-v) for c in (0,1) for v in x]
    mean,covariance,budget=collection.predict(queries,full_cov=True,budget=True)
    values,vectors=np.linalg.eigh((covariance+covariance.T)/2)
    seed=int(hashlib.sha256(system.encode()).hexdigest()[:8],16)^20261201
    normal=np.random.default_rng(seed).standard_normal((len(mean),samples))
    draws=mean[:,None]+(vectors*np.sqrt(np.maximum(values,0.)))@normal
    a,b=mean[:101].copy(),mean[101:].copy()
    draw_a,draw_b=draws[:101].copy(),draws[101:].copy()
    a[0]=np.nan;b[-1]=np.nan;draw_a[0]=np.nan;draw_b[-1]=np.nan
    stable=np.fmax(a,b);stable_draws=np.fmax(draw_a,draw_b)
    low,high=np.quantile(stable_draws,[.025,.975],axis=1)
    table=pd.DataFrame(dict(x1=x,branch_0_K=a,branch_1_K=b,stable_liquidus_K=stable,
        branch_0_SD_K=np.sqrt(np.maximum(0,np.diag(covariance)[:101])),
        branch_1_SD_K=np.sqrt(np.maximum(0,np.diag(covariance)[101:])),
        stable_posterior_mean_K=stable_draws.mean(axis=1),stable_lower_95_K=low,stable_upper_95_K=high,
        branch_cross_covariance_K2=np.diag(covariance[:101,101:]),
        fraction_nonpositive_stable_draws=(stable_draws<=0).mean(axis=1)))
    for c in (0,1):
        for name,variance in budget.items():
            table['precoord_'*hasattr(collection,'base')+'branch_'+str(c)+'_'+name+'_variance_K2']=variance[c*101:(c+1)*101]
    return table,dict(x1=x,branch_0_K=draw_a.T,branch_1_K=draw_b.T,stable_liquidus_K=stable_draws.T),float(values.min())


def reference_notice(ctx,system):
    flags=[ctx['flags'][(system,c)] for c in (0,1)]
    notes=[]
    if system==HOLDOUT:
        notes.append('Held-out system: Code 11 used local selected observations')
    if any(f['code11_optimizer_warning'] for f in flags):
        notes.append('Code 11 optimizer warning')
    if any(f['numerically_fragile_reference'] for f in flags):
        notes.append('Ill-conditioned Code 11 reference')
    return '; '.join(notes)


def draw_phase(ctx,system,table,old,teacher,assigned,raw,path,stage,mode,endpoint_records=None,comparison_label=None):
    fig,(ax,res)=plt.subplots(2,1,figsize=(11,8),layout='constrained',
        gridspec_kw=dict(height_ratios=[3,1.2]),sharex=True)
    ax.plot(teacher.x1,teacher.stable_liquidus_K,c='black',lw=1.7,label='Code 11: 2 points/branch')
    ax.plot(old.x1,old.central_liquidus_K,c='tab:blue',ls='--',lw=1.7,label='Activity GP: 2 points/branch')
    ax.fill_between(table.x1,table.stable_lower_95_K,table.stable_upper_95_K,
        color='tab:purple',alpha=.16,label='Expert latent-function 95% envelope')
    ax.plot(table.x1,table.stable_liquidus_K,c='tab:purple',lw=2.3,label='Dense experts: max of branch means')
    group=assigned[assigned.system.eq(system)]
    for c,color in ((0,'tab:orange'),(1,'tab:green')):
        branch=group[group.component_index.eq(c)]
        lo,hi=(float(branch.x1.min()),float(branch.x1.max())) if len(branch) else (np.nan,np.nan)
        if endpoint_records is not None:
            endpoint=endpoint_records[ctx['metadata'][(system,c)]['primary_key']]
            if endpoint['endpoint_training_eligible'] and system!=HOLDOUT:
                hi=1. if c==0 else hi
                lo=0. if c==1 else lo
        supported=table.x1.between(lo,hi)
        ax.plot(table.x1,np.where(supported,table['branch_'+str(c)+'_K'],np.nan),c=color,lw=2,
            label=ctx['metadata'][(system,c)]['solid_name']+' branch')
        ax.plot(table.x1,np.where(~supported,table['branch_'+str(c)+'_K'],np.nan),c=color,ls=':',lw=1.2)
        ax.scatter(branch.x1,branch.T_K,s=28,marker='^' if c==0 else 'v',
            facecolors='none' if system==HOLDOUT else color,edgecolors=color,zorder=6)
    if endpoint_records is not None:
        seen_labels=set()
        for c in (0,1):
            endpoint=endpoint_records[ctx['metadata'][(system,c)]['primary_key']]
            xend=1. if c==0 else 0.
            eligible=endpoint['endpoint_training_eligible']
            if eligible:
                with_sd=endpoint['endpoint_source_SD_applied']
                label=('Pure-Tm training value' if system!=HOLDOUT else 'Pure-Tm reference; task held out')
                label+=(' (1 source SD)' if with_sd else ' (source SD unassigned)')
                display_label=label if label not in seen_labels else None
                if with_sd:
                    ax.errorbar([xend],[endpoint['Tm_K']],yerr=[endpoint['Tm_std_K']],fmt='D',mfc='white',
                        mec='black',ecolor='black',capsize=4,ms=6,label=display_label,zorder=8,clip_on=False)
                else:
                    ax.scatter([xend],[endpoint['Tm_K']],marker='D',s=45,facecolors='white',edgecolors='black',
                        label=display_label,zorder=8,clip_on=False)
                seen_labels.add(label)
            else:
                label='SLE-derived pure-Tm reference (excluded)'
                ax.scatter([xend],[endpoint['Tm_K']],marker='x',s=40,c='gray',
                    label=label if label not in seen_labels else None,zorder=8,clip_on=False)
                seen_labels.add(label)
    assigned_rows=set(group.source_row.astype(int))
    unknown=raw[~raw['Source Row'].astype(int).isin(assigned_rows)]
    ax.scatter(unknown.x1,unknown.T_K,c='gray',marker='D',s=28,label='Minimum: solid identity unassigned',zorder=6)
    for label,curve,column,color in [('Code 11',teacher,'stable_liquidus_K','black'),
        ('Activity GP',old,'central_liquidus_K','tab:blue'),('Dense experts',table,'stable_liquidus_K','tab:purple')]:
        predicted=np.interp(raw.x1,curve.x1,curve[column])
        res.scatter(raw.x1,predicted-raw.T_K,s=18,c=color,label=label)
    res.axhline(0,c='black',lw=.8);res.set(xlabel='Stored component-1 mole fraction x1',ylabel='Prediction - observed / K',xlim=(0,1))
    res.grid(alpha=.2)
    ax.set(title=system+'\n'+reference_notice(ctx,system)+
        '\n'+(comparison_label or ('Step 1 + pure-Tm training' if endpoint_records is not None else 'Step '+str(stage)))+', '+mode+': dotted branches are outside the fitted-data span',
        ylabel='Temperature / K')
    ax.grid(alpha=.2);ax.legend(fontsize=6.8,loc='best')
    fig.savefig(path,dpi=125);plt.close(fig)


def draw_gap(ctx,system,table,old,teacher,raw,path,stage,mode,comparison_label=None):
    x=table.x1.to_numpy()
    lows=[raw.T_K.min(),table.stable_liquidus_K.min(),old.central_liquidus_K.min(),teacher.stable_liquidus_K.min()]
    highs=[raw.T_K.max(),table.stable_liquidus_K.max(),old.central_liquidus_K.max(),teacher.stable_liquidus_K.max()]
    temp=np.linspace(float(min(lows))-30,float(max(highs))+30,90);xx,tt=np.meshgrid(x,temp)
    curves=[teacher.stable_liquidus_K.to_numpy(),old.central_liquidus_K.to_numpy(),table.stable_liquidus_K.to_numpy()]
    fields=[tt-v[None,:] for v in curves];limit=max(1.,max(float(np.nanmax(np.abs(v))) for v in fields))
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained',sharex=True,sharey=True)
    for ax,title,values in zip(axes,['Code 11: sparse 2-point','Activity GP: sparse 2-point','Symmetric experts: '+(comparison_label or 'dense step '+str(stage))],fields):
        cf=ax.contourf(xx,tt,values,levels=np.linspace(-limit,limit,31),cmap='coolwarm',extend='both')
        ax.contour(xx,tt,values,levels=[0],colors='black',linewidths=2)
        ax.scatter(raw.x1,raw.T_K,c='gray',s=15,edgecolors='white',linewidths=.3)
        ax.set(title=title,xlabel='Component-1 mole fraction x1',ylabel='Display temperature / K')
        fig.colorbar(cf,ax=ax,label='Display T - predicted liquidus / K')
    fig.suptitle(system+'\n'+reference_notice(ctx,system)+'\n'+mode+
        ': black zero lines are phase curves; display T is not an expert input. Reference training budgets differ.',fontsize=10)
    fig.savefig(path,dpi=120);plt.close(fig)


def expert_gallery(directory,ctx,collection,assigned,mode,endpoint_records=None):
    entries=[]
    for primary,frame in assigned[~assigned.heldout_system].groupby('primary_key'):
        fig,(ax,sdax)=plt.subplots(2,1,figsize=(10,7),layout='constrained',sharex=True,
            gridspec_kw=dict(height_ratios=[3,1]))
        for index,(partner,group) in enumerate(frame.groupby('partner_key')):
            x=np.linspace(.005,1,151);meta=group.iloc[0]
            requests=[dict(primary_key=primary,partner_key=partner,partner_descriptor=float(meta.partner_descriptor),x_i=float(v)) for v in x]
            mean,var,_=collection.predict(requests,full_cov=False)
            sd=np.sqrt(np.maximum(0,var));color=plt.get_cmap('tab10')(index%10)
            upper=group.x_i.max()
            if endpoint_records is not None and endpoint_records[primary]['endpoint_training_eligible']:
                upper=1.
            supported=(x>=group.x_i.min())&(x<=upper)
            ax.plot(x,np.where(supported,mean,np.nan),c=color,lw=1.8,label=meta.partner_name)
            ax.plot(x,np.where(~supported,mean,np.nan),c=color,ls=':',lw=1)
            ax.fill_between(x,mean-1.96*sd,mean+1.96*sd,color=color,alpha=.06)
            ax.scatter(group.x_i,group.T_K,c=[color],s=22)
            sdax.plot(x,sd,c=color)
        if endpoint_records is not None:
            endpoint=endpoint_records[primary]
            if endpoint['endpoint_training_eligible']:
                if endpoint['endpoint_source_SD_applied']:
                    ax.errorbar([1.],[endpoint['Tm_K']],yerr=[endpoint['Tm_std_K']],fmt='D',mfc='white',mec='black',
                        ecolor='black',capsize=4,label='Pure-Tm training value +/-1 source SD',zorder=8,clip_on=False)
                else:
                    ax.scatter([1.],[endpoint['Tm_K']],marker='D',s=45,facecolors='white',edgecolors='black',
                        label='Pure-Tm training value; source SD unassigned',zorder=8,clip_on=False)
            else:
                ax.scatter([1.],[endpoint['Tm_K']],marker='x',c='gray',s=40,label='SLE-derived endpoint excluded',zorder=8,clip_on=False)
        ax.set(title=frame.solid_name.iloc[0]+' expert — '+mode+'\nOwn-component fraction, other-component information, own-solid branch temperatures',
            ylabel='Own solid-branch T / K')
        ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2)
        sdax.set(xlabel='Expert-own mole fraction x_i',ylabel='Posterior SD / K',xlim=(0,1));sdax.grid(alpha=.2)
        image='expert_'+slug(frame.solid_name.iloc[0])+'.png';fig.savefig(directory/image,dpi=120);plt.close(fig)
        entries.append((frame.solid_name.iloc[0]+' across partners','plots/'+image))
    return entries


def scores(frame):
    records=[]
    for (model,group),rows in frame.groupby(['model','evaluation_group']):
        error=rows.error_K.to_numpy(float);finite=np.isfinite(error)
        records.append(dict(model=model,evaluation_group=group,n_total=len(error),n_finite=int(finite.sum()),
            RMSE_K=float(np.sqrt(np.mean(error**2))) if finite.all() else np.nan,
            finite_only_RMSE_K=float(np.sqrt(np.mean(error[finite]**2))) if finite.any() else np.nan,
            MAE_K=float(np.mean(np.abs(error))) if finite.all() else np.nan))
    return pd.DataFrame(records)


def report_stage(root,directory,ctx,collection,assignments,assigned,properties,stage,mode,endpoint_records=None,comparison_label=None):
    if (directory/'COMPLETED.json').exists():
        return
    plots=directory/'plots';plots.mkdir(exist_ok=True)
    baseline=BASELINE/'points_2'/mode/'plots'
    links=[];predictions=[];phase_metrics=[];branch_fits=[];boundaries=[]
    for system in sorted({s for s,c in ctx['metadata']}):
        print('REPORT EXPERT',stage,mode,system,flush=True)
        table,draws,min_eigen=posterior_phase(ctx,collection,system)
        stem=slug(system);table.to_csv(plots/(stem+'_phase_curve.csv'),index=False)
        np.savez_compressed(plots/(stem+'_posterior_curve_draws.npz'),**draws)
        old=pd.read_csv(baseline/(stem+'_property_uncertainty_phase_curve.csv'))
        teacher=reference_curve(ctx,system)
        old.to_csv(plots/(stem+'_sparse_activity_reference.csv'),index=False)
        teacher.to_csv(plots/(stem+'_code11_reference.csv'),index=False)
        raw=ctx['raw'][system];system_rows=assigned[assigned.system.eq(system)]
        own_by_source={int(row.source_row):row for row in system_rows.itertuples(index=False)}
        # Exact input-location predictions keep interpolation error distinguishable.
        exact_requests=[request(ctx,system,c,float(x) if c==0 else 1-float(x)) for c in (0,1) for x in raw.x1]
        exact,_,_=collection.predict(exact_requests,full_cov=False)
        exact=exact.reshape(2,len(raw))
        exact[0,raw.x1.to_numpy()==0]=np.nan;exact[1,raw.x1.to_numpy()==1]=np.nan
        exact_stable=np.fmax(exact[0],exact[1])
        for i,(_,row) in enumerate(raw.iterrows()):
            source=int(row['Source Row']);known=own_by_source.get(source)
            group='heldout_system' if system==HOLDOUT else 'training_assigned_branch' if known is not None else 'training_unassigned_minimum'
            own=float(exact[known.component_index,i]) if known is not None else np.nan
            if known is not None:
                branch_fits.append(dict(system=system,source_row=source,component_index=int(known.component_index),
                    solid_name=known.solid_name,partner_name=known.partner_name,x_i=known.x_i,T_observed_K=row.T_K,
                    T_predicted_K=own,error_K=own-row.T_K,heldout_system=system==HOLDOUT,
                    competing_branch_overtop_K=max(0.,float(exact[1-known.component_index,i]-row.T_K))))
            for label,value in [('Code 11 sparse 2-point',np.interp(row.x1,teacher.x1,teacher.stable_liquidus_K)),
                ('Activity GP sparse 2-point',np.interp(row.x1,old.x1,old.central_liquidus_K)),
                ('Dense component experts',np.interp(row.x1,table.x1,table.stable_liquidus_K))]:
                predictions.append(dict(system=system,source_row=source,x1=row.x1,T_observed_K=row.T_K,
                    model=label,evaluation_group=group,predicted_liquidus_K=value,error_K=value-row.T_K,
                    exact_dense_stable_temperature_K=exact_stable[i] if label=='Dense component experts' else np.nan,
                    own_assigned_branch_temperature_K=own if label=='Dense component experts' else np.nan,
                    minimum_point_likelihood_used=(known is None and stage==4 and system!=HOLDOUT),
                    code11_optimizer_warning=any(ctx['flags'][(system,c)]['code11_optimizer_warning'] for c in (0,1)),
                    numerically_fragile_reference=any(ctx['flags'][(system,c)]['numerically_fragile_reference'] for c in (0,1))))
        difference=table.branch_0_K.to_numpy()-table.branch_1_K.to_numpy()
        intersections=int(np.sum(difference[1:-2]*difference[2:-1]<=0))
        phase_metrics.append(dict(system=system,stage=stage,partner_mode=mode,
            heldout_system=system==HOLDOUT,n_finite_stable_predictions=int(table.stable_liquidus_K.notna().sum()),
            n_nonpositive_central_predictions=int(table.stable_liquidus_K.le(0).sum()),
            max_nonpositive_draw_fraction=float(table.fraction_nonpositive_stable_draws.max()),
            minimum_query_covariance_eigenvalue_K2=min_eigen,n_mean_branch_intersections=intersections,
            max_posterior_envelope_width_K=float((table.stable_upper_95_K-table.stable_lower_95_K).max())))
        for c in (0,1):
            q=request(ctx,system,c,1.)
            derivative=dict(q,op=1)
            mu,cov,_=collection.predict([q,derivative],full_cov=True)
            boundaries.append(dict(system=system,component_index=c,compound=ctx['metadata'][(system,c)]['solid_name'],
                predicted_pure_T_K=float(mu[0]),predicted_pure_SD_K=float(np.sqrt(max(0,cov[0,0]))),
                predicted_pure_slope_K=float(mu[1]),predicted_slope_SD_K=float(np.sqrt(max(0,cov[1,1]))),
                Tm_prior_applied=endpoint_records is None and stage>=2 and properties[q['primary_key']]['Tm_prior_eligible'],
                pure_endpoint_training_used=endpoint_records is not None and endpoint_records[q['primary_key']]['endpoint_training_eligible'] and system!=HOLDOUT,
                slope_prior_applied=endpoint_records is None and stage>=3 and properties[q['primary_key']]['slope_prior_eligible']))
        image=stem+'_phase_comparison.png'
        draw_phase(ctx,system,table,old,teacher,assigned,raw,plots/image,stage,mode,endpoint_records,comparison_label)
        links.append((system+' — two branches and phase residuals','plots/'+image))
        image=stem+'_temperature_gap_contours.png'
        draw_gap(ctx,system,table,old,teacher,raw,plots/image,stage,mode,comparison_label)
        links.append((system+' — phase-boundary contours','plots/'+image))
        pd.DataFrame(predictions).to_csv(directory/'liquidus_predictions.csv',index=False)
        pd.DataFrame(phase_metrics).to_csv(directory/'phase_diagnostics.csv',index=False)
        pd.DataFrame(branch_fits).to_csv(directory/'assigned_branch_predictions.csv',index=False)
    pd.DataFrame(boundaries).to_csv(directory/'pure_boundary_posteriors.csv',index=False)
    summary=scores(pd.DataFrame(predictions));summary.to_csv(directory/'liquidus_summary.csv',index=False)
    branch=pd.DataFrame(branch_fits)
    branch_summary=[]
    for heldout,g in branch.groupby('heldout_system'):
        branch_summary.append(dict(heldout_system=bool(heldout),n_points=len(g),
            own_branch_RMSE_K=float(np.sqrt(np.mean(g.error_K**2))),
            max_abs_own_branch_error_K=float(g.error_K.abs().max()),
            n_competing_branch_violations_over_1_K=int(g.competing_branch_overtop_K.gt(1.).sum())))
    pd.DataFrame(branch_summary).to_csv(directory/'branch_fit_summary.csv',index=False)
    if stage==4:
        links += [('Phase factors and latent solid probabilities','phase_factor_diagnostics.csv'),
                  ('Intersection brackets','intersection_brackets.csv'),('Coordination numerics','coordination_numerics.json'),
                  ('Coordination convergence','coordination_iterations.csv'),('Natural site parameters','phase_site_parameters.json'),('Frozen base models','base_model_reference.json')]
    else:
        links += [('Expert optimizer status','fit_summary.csv')]
    links += [('Assigned training observations','assigned_training_observations.csv')]
    links+=expert_gallery(plots,ctx,collection,assigned,mode,endpoint_records)
    warning=[]
    for (warned,fragile),g in pd.DataFrame(predictions).groupby(['code11_optimizer_warning','numerically_fragile_reference']):
        s=scores(g);s['code11_optimizer_warning']=bool(warned);s['numerically_fragile_reference']=bool(fragile);warning.append(s)
    pd.concat(warning,ignore_index=True).to_csv(directory/'liquidus_summary_by_reference_warning.csv',index=False)
    write_index(directory/'index.html','Step '+str(stage)+': '+STAGES[stage-1]+' — '+mode,
        'Symmetric compound experts: own mole fraction, other-compound identity/descriptor, own-solid branch T. All assigned training-branch observations are fitted; held-out-system data are excluded. Minimum solid labels stay unassigned. Code 11 and previous activity models use sparse 2-point training, so these are unequal-data-budget references. Bands are latent-function posterior envelopes, not experimental-temperature uncertainty. In step 4 the Gaussian posterior is a moment approximation.',
        [('Liquidus scores','liquidus_summary.csv'),('Own-branch fits and competing branches','branch_fit_summary.csv'),
         ('All predictions and evaluation groups','liquidus_predictions.csv'),('Phase diagnostics','phase_diagnostics.csv'),
         ('Pure endpoints and slopes','pure_boundary_posteriors.csv'),('Reference warning strata','liquidus_summary_by_reference_warning.csv')]+links,
        summary.to_html(index=False))
    dump(directory/'COMPLETED.json',dict(stage=stage,mode=mode,mixtures=31,branch_experts=19,phase_plots=31,contour_plots=31))


def draw_stage_summary(aggregates,branch,path):
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    titles=['Own-branch training fit','Stable liquidus: all training compositions',
        'Training minima: solid identity unassigned','Held-out chemical system']
    for index,ax in enumerate(axes.flat):
        for mode,color in (('identity','tab:purple'),('descriptor','tab:orange')):
            if index==0:
                g=branch[(branch.partner_mode==mode)&(~branch.heldout_system)].sort_values('stage')
                values=g.own_branch_RMSE_K.to_numpy()
            else:
                g=aggregates[(aggregates.partner_mode==mode)&aggregates.model.eq('Dense component experts')].sort_values('stage')
                values=g[['training_all_RMSE_K','training_minimum_RMSE_K','heldout_RMSE_K'][index-1]].to_numpy()
            ax.plot(np.arange(1,5),values,marker='o',c=color,label=mode)
        if index>0:
            field=['training_all_RMSE_K','training_minimum_RMSE_K','heldout_RMSE_K'][index-1]
            for label,color,style in [('Code 11 sparse 2-point','black',':'),('Activity GP sparse 2-point','tab:blue','--')]:
                value=aggregates[(aggregates.model==label)&aggregates.partner_mode.eq('identity')][field].iloc[0]
                ax.axhline(value,c=color,ls=style,label=label)
        ax.set(title=titles[index],xlabel='Stage',ylabel='RMSE / K',xticks=[1,2,3,4])
        ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Symmetric compound experts: dense branch data, then thermodynamic priors and phase coordination\n'+
        'Training panels are in-sample diagnostics. Sparse references use fewer data; Code 11 used local points in the held-out system.',fontsize=11)
    fig.savefig(path,dpi=135);plt.close(fig)



def finish_study(root,manifest):
    liquidus=[];branches=[];phase=[];warning=[];figrows=[]
    for stage,name in enumerate(STAGES,1):
        links=[]
        for mode in ('identity','descriptor'):
            directory=root/name/mode
            s=pd.read_csv(directory/'liquidus_summary.csv');s['stage']=stage;s['partner_mode']=mode;liquidus.append(s)
            b=pd.read_csv(directory/'branch_fit_summary.csv');b['stage']=stage;b['partner_mode']=mode;branches.append(b)
            ph=pd.read_csv(directory/'phase_diagnostics.csv');phase.append(ph)
            w=pd.read_csv(directory/'liquidus_summary_by_reference_warning.csv');w['stage']=stage;w['partner_mode']=mode;warning.append(w)
            predictions=pd.read_csv(directory/'liquidus_predictions.csv')
            for label,g in predictions.groupby('model'):
                known=g[g.evaluation_group.ne('heldout_system')]
                minimum=g[g.evaluation_group.eq('training_unassigned_minimum')]
                heldout=g[g.evaluation_group.eq('heldout_system')]
                figrows.append(dict(stage=stage,partner_mode=mode,model=label,
                    training_all_RMSE_K=float(np.sqrt(np.mean(known.error_K**2))),
                    training_minimum_RMSE_K=float(np.sqrt(np.mean(minimum.error_K**2))),
                    heldout_RMSE_K=float(np.sqrt(np.mean(heldout.error_K**2)))))
            links.append((mode+' branch/phase/contour results',mode+'/index.html'))
        if stage==4:
            for archive,label in [('initial_single_pass','Initial single-pass approximation'),('ep_before_exact_intersections','Initial EP convergence diagnostics'),('before_fractional_max_site','Before fractional max-site stabilization')]:
                for mode in ('identity','descriptor'):
                    if (root/name/archive/mode/'index.html').exists():
                        links.append((label+' — '+mode,archive+'/'+mode+'/index.html'))
        stage_summary=pd.concat(liquidus,ignore_index=True)
        stage_summary=stage_summary[stage_summary.stage.eq(stage)]
        stage_summary.to_csv(root/name/'liquidus_summary.csv',index=False)
        write_index(root/name/'index.html','Step '+str(stage)+': '+name,
            manifest['stages_description'][stage-1]+'. All training branches use their full assigned data. The held-out chemical system is excluded. Code 11 and the retained activity GP are sparse-data references.',
            links+[('Scores for this stage','liquidus_summary.csv'),('Stage configuration','stage_config.json')],
            stage_summary.to_html(index=False))
    summary=pd.concat(liquidus,ignore_index=True);summary.to_csv(root/'liquidus_summary.csv',index=False)
    branch=pd.concat(branches,ignore_index=True);branch.to_csv(root/'branch_fit_summary.csv',index=False)
    diagnostic=pd.concat(phase,ignore_index=True);diagnostic.to_csv(root/'phase_diagnostics.csv',index=False)
    pd.concat(warning,ignore_index=True).to_csv(root/'liquidus_summary_by_reference_warning.csv',index=False)
    aggregates=pd.DataFrame(figrows);aggregates.to_csv(root/'aggregate_comparison.csv',index=False)
    draw_stage_summary(aggregates,branch,root/'four_stage_comparison.png')
    # Cross-stage phase overlays retain the complete history for each mixture.
    comparisons=root/'all_steps_phase_comparisons';comparisons.mkdir(exist_ok=True);overlay_links=[]
    for mode in ('identity','descriptor'):
        first=root/STAGES[0]/mode/'phase_diagnostics.csv'
        for system in pd.read_csv(first).system:
            stem=slug(system)
            fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
            for stage,name,color in zip(range(1,5),STAGES,['tab:gray','tab:blue','tab:orange','tab:purple']):
                curve=pd.read_csv(root/name/mode/'plots'/(stem+'_phase_curve.csv'))
                ax.plot(curve.x1,curve.stable_liquidus_K,c=color,lw=1.8,label='Step '+str(stage))
            reference=pd.read_csv(root/STAGES[0]/mode/'plots'/(stem+'_code11_reference.csv'))
            ax.plot(reference.x1,reference.stable_liquidus_K,c='black',ls=':',lw=1.6,label='Code 11 sparse 2-point')
            data=pd.read_csv(root/STAGES[0]/mode/'liquidus_predictions.csv')
            data=data[(data.system==system)&data.model.eq('Dense component experts')]
            ax.scatter(data.x1,data.T_observed_K,c='black',s=22,label='Observed SLE',zorder=5)
            ax.set(title=system+' — '+mode+'\n'+('Held-out chemical system; Code 11 locally trained' if system==HOLDOUT else 'Dense training-mixture comparison'),
                xlabel='Stored component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
            ax.grid(alpha=.2);ax.legend(fontsize=8)
            image=stem+'_'+mode+'_all_steps.png';fig.savefig(comparisons/image,dpi=130);plt.close(fig)
            overlay_links.append((system+' — '+mode,image))
    write_index(comparisons/'index.html','All four stages: phase overlays',
        'Each stage is retained. Training mixtures use dense branch observations; the designated held-out mixture is excluded from fitting and all coordination factors.',
        overlay_links)
    eligibility=pd.read_csv(root/'inputs/pure_property_prior_eligibility.csv')
    n_tm=int(eligibility.Tm_prior_eligible.sum());n_slope=int(eligibility.slope_prior_eligible.sum())
    report=dict(stages=4,partner_modes=2,mixtures_per_case=31,compound_experts_per_mode=19,
        training_assigned_observations=253,training_unassigned_minima=30,heldout_observations=11,
        supported_Tm_prior_compounds=n_tm,supported_slope_prior_compounds=n_slope,
        stage_phase_plots=len(list(root.glob('0*/*/plots/*phase_comparison.png'))),
        stage_temperature_gap_maps=len(list(root.glob('0*/*/plots/*temperature_gap_contours.png'))),
        nonpositive_central_phase_nodes=int(diagnostic.n_nonpositive_central_predictions.sum()),
        minimum_reported_query_covariance_eigenvalue_K2=float(diagnostic.minimum_query_covariance_eigenvalue_K2.min()))
    dump(root/'report_summary.json',report)
    write_index(root/'index.html','Four stages of symmetric component-expert SLE prediction',
        'Every compound expert uses its own fraction and the other compound identity/descriptor. Full assigned branch data are fitted. The four folders add supported melting-point priors, weak credible fusion-slope priors, and phase coordination in sequence. Existing raw data, branch labels and sparse benchmarks are preserved. Only the held-out system is an independent system-level evaluation; training diagnostics and unequal sparse-reference budgets are labeled.',
        [(str(i)+' — '+name,name+'/index.html') for i,name in enumerate(STAGES,1)]+[
            ('Four-stage error comparison','four_stage_comparison.png'),('All-step phase overlays','all_steps_phase_comparisons/index.html'),
            ('Liquidus scores','liquidus_summary.csv'),('Own-branch fits','branch_fit_summary.csv'),
            ('Phase and covariance diagnostics','phase_diagnostics.csv'),('Reference-warning strata','liquidus_summary_by_reference_warning.csv'),
            ('Retained sparse activity and Code 11 galleries','../'+BASELINE.name+'/index.html'),
            ('Pure-property prior eligibility','inputs/pure_property_prior_eligibility.csv'),
            ('Unchanged branch assignments','inputs/unchanged_branch_assignments.csv'),('Legacy rows outside the existing benchmark','inputs/unmodeled_legacy_source_rows.csv'),
            ('Assumptions and provenance','run_manifest.json'),('Source preservation','source_preservation.json'),
            ('Study method','source_snapshot/models/COMPONENT_EXPERT_STUDY.md')],
        '<p>Tm priors: '+str(n_tm)+' compounds; weak slope priors: '+str(n_slope)+' compounds.</p>'+aggregates.to_html(index=False))
