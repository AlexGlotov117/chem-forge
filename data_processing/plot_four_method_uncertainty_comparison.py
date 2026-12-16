"""Plots and report for matched fixed/source-uncertain NRTL refits.

This module consumes saved research outputs; it never fits a model or changes inputs.
"""
import argparse, html, json, sys, textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from data_processing.run_partner_sharing_study import slug,write_index
from data_processing.run_mixture_generalization_assessment import md_table

DEFAULT=ROOT/'data/output/20261203/four_method_fixed_vs_source_uncertainty'
CASES={'fixed_inputs':'Fixed inputs','source_uncertainty':'Source-supported input uncertainty'}
METHODS={
    'direct_sle':('Direct SLE','black'),
    'constant_tau':('NRTL: constant tau','#D55E00'),
    'constant_energy':('NRTL: constant interaction energy','#0072B2'),
    'quadratic_energy_7p':('NRTL: quadratic interaction energies (7 parameters)','#8E44AD'),
}
LAWS=[k for k in METHODS if k!='direct_sle']
SHAPES=['o','s','^','v','D','P','X','h','p','<','>','*','d','H','8','+','x','1','2']
THRESHOLD=.9

def method_legend():
    handles=[Line2D([],[],color=color,marker='o',ls='none',ms=6,label=label) for label,color in METHODS.values()]
    handles.append(Line2D([],[],color='gray',marker='D',mfc='white',ls='none',ms=6,label='Pure limit: x=1, gamma=1 (equation)'))
    return handles

def safe_interval(frame,prefix='gamma'):
    center=frame[prefix+'_median'].to_numpy(dtype=float)
    low=frame[prefix+'_lower_95'].to_numpy(dtype=float)
    high=frame[prefix+'_upper_95'].to_numpy(dtype=float)
    valid=np.isfinite(center)&np.isfinite(low)&np.isfinite(high)&(low>0)&(center>0)&(high>=center)&(center>=low)
    valid &= frame.finite_draw_fraction.to_numpy(dtype=float)>=THRESHOLD
    return center,low,high,valid

def gamma_draw(ax,frame,markers,case,logscale=False):
    missing=0
    for (method,partner),g in frame.groupby(['method','partner'],sort=False):
        if method not in METHODS: continue
        _,color=METHODS[method];marker=markers[partner]
        x=g.own_x.to_numpy(dtype=float)
        if case=='fixed_inputs':
            value=g.gamma_central.to_numpy(dtype=float);valid=np.isfinite(value)&(value>0)
            ax.plot(x[valid],value[valid],marker=marker,color=color,ls='none',ms=6,alpha=.8)
            missing += int((~valid).sum())
        else:
            value,low,high,valid=safe_interval(g)
            if valid.any():
                ax.errorbar(x[valid],value[valid],yerr=np.stack([value[valid]-low[valid],high[valid]-value[valid]]),
                    fmt=marker,ls='none',color=color,ecolor=color,ms=5,capsize=2,elinewidth=.8,alpha=.7)
            fallback=~valid;central=g.gamma_central.to_numpy(dtype=float);good=fallback&np.isfinite(central)&(central>0)
            if good.any():
                ax.plot(x[good],central[good],ls='none',marker=marker,ms=7,mec=color,mfc='none',mew=1.1,alpha=.8)
            missing += int(fallback.sum())
    ax.scatter([1.],[1.],marker='D',facecolors='white',edgecolors='gray',s=38,zorder=10)
    ax.axhline(1,color='gray',ls=':',lw=.8)
    ax.set(xlabel='Own-component mole fraction',ylabel='Activity coefficient gamma',xlim=(0,1))
    if logscale: ax.set_yscale('log')
    else: ax.set_ylim(bottom=0)
    ax.grid(alpha=.2)
    if missing:
        ax.text(.02,.98,f'{missing} intervals unavailable; hollow symbols show finite central fits',
            transform=ax.transAxes,va='top',fontsize=7,bbox=dict(fc='white',alpha=.8,ec='none'))
    return missing

def marker_mapping(data,out):
    counts=data[['compound','partner']].drop_duplicates().groupby('partner').size()
    order=sorted(counts.index,key=lambda p:(-counts[p],p))
    prior=ROOT/'data/output/20261202/activity_coefficients_across_partners/partner_marker_key.csv'
    markers={}
    if prior.exists():
        key=pd.read_csv(prior)
        markers={str(r.partner):str(r.marker) for r in key.itertuples() if r.partner in order}
    available=[s for s in SHAPES if s not in markers.values()]
    for partner in order:
        if partner not in markers:
            if not available: raise ValueError('Insufficient partner markers')
            markers[partner]=available.pop(0)
    pd.DataFrame([dict(partner=p,marker=markers[p],primary_compounds=int(counts[p])) for p in order]).to_csv(out/'partner_marker_key.csv',index=False)
    pd.DataFrame([dict(method=k,label=v[0],color=v[1]) for k,v in METHODS.items()]).to_csv(out/'method_color_key.csv',index=False)
    return markers,order

def gamma_by_mixture(out,gamma,markers):
    folder=out/'gamma_by_mixture';folder.mkdir(exist_ok=True);links=[];diagnostics=[]
    for system,g in gamma.groupby('system',sort=True):
        for logscale in [False,True]:
            fig,axes=plt.subplots(2,2,figsize=(16,10),layout='constrained')
            for col,(case,title) in enumerate(CASES.items()):
                for component in [0,1]:
                    ax=axes[component,col];part=g[g.case.eq(case)&g.component_index.eq(component)]
                    n=gamma_draw(ax,part,markers,case,logscale)
                    compound=part.compound.iloc[0] if len(part) else f'Component {component+1}'
                    ax.set_title(title+'\n'+compound+'-solid observations',fontsize=10)
                    ax.legend(handles=method_legend(),fontsize=7,loc='best')
                    diagnostics.append(dict(plot='gamma_by_mixture',system=system,case=case,component_index=component,
                        scale='log' if logscale else 'linear',unavailable_intervals=n))
            fig.suptitle(system+'\nDiscrete activities at observation compositions; no fitted gamma trendlines',fontsize=12)
            fig.supxlabel('Left: fixed-input central fits. Right: refit medians and central 95% propagated sensitivity intervals.\nThe same sampled mixture temperature is used to fit and evaluate a given draw. No posterior inference.',fontsize=9)
            name=slug(system)+'_gamma_'+('log' if logscale else 'linear')+'.png'
            fig.savefig(folder/name,dpi=135);plt.close(fig);links.append((system+' — '+('log gamma' if logscale else 'linear gamma'),name))
        print('GAMMA MIXTURE',system,flush=True)
    write_index(folder/'index.html','Four methods: discrete activity coefficients','Fixed and source-uncertain inputs side by side; one row per solid component. Method colors and partner markers match the cross-partner views. Hollow symbols are central fits with unavailable intervals.',links)
    return diagnostics

def partner_legend(ax,partners,markers,counts):
    ax.axis('off');first=ax.legend(handles=method_legend(),title='Method — color',loc='upper left',frameon=False,fontsize=8,title_fontsize=10)
    ax.add_artist(first)
    handles=[Line2D([],[],color='black',marker=markers[p],ls='none',ms=7,
        label=textwrap.fill(p+f' (n={counts[p]})',36)) for p in partners]
    ax.legend(handles=handles,title='Partner — marker',loc='upper left',bbox_to_anchor=(0,.73),frameon=False,fontsize=8,labelspacing=.8)

def gamma_across_partners(out,gamma,markers,order):
    folder=out/'gamma_across_partners';folder.mkdir(exist_ok=True);links=[];inventory=[];coverage=[]
    for compound,g in gamma.groupby('compound',sort=True):
        partners=sorted(g.partner.unique(),key=order.index)
        unique=g[['system','source_row','partner','own_x','observed_T_K']].drop_duplicates()
        counts=unique.groupby('partner').size().to_dict()
        for partner,part in unique.groupby('partner'):
            coverage.append(dict(compound=compound,partner=partner,marker=markers[partner],n_points=len(part),
                minimum_own_x=part.own_x.min(),maximum_own_x=part.own_x.max(),minimum_observed_T_K=part.observed_T_K.min(),maximum_observed_T_K=part.observed_T_K.max()))
        for logscale in [False,True]:
            fig=plt.figure(figsize=(20,8.5),layout='constrained');grid=fig.add_gridspec(1,3,width_ratios=[1,1,.85]);axes=[]
            for col,(case,title) in enumerate(CASES.items()):
                ax=fig.add_subplot(grid[0,col]);axes.append(ax)
                gamma_draw(ax,g[g.case.eq(case)],markers,case,logscale);ax.set_title(title)
            # Same gamma limits support visual comparison of fixed and uncertain inputs.
            lower=min(ax.get_ylim()[0] for ax in axes);upper=max(ax.get_ylim()[1] for ax in axes)
            for ax in axes:ax.set_ylim(lower,upper)
            partner_legend(fig.add_subplot(grid[0,2]),partners,markers,counts)
            fig.suptitle(compound+f' across {len(partners)} partner'+('s' if len(partners)>1 else '')+'\nMethod = color; partner = marker shape',fontsize=13)
            fig.supxlabel('Discrete values only. Source-uncertainty bars: central 95% perturb-and-refit sensitivity intervals.\nDifferent partners can have different temperature/composition coverage; these are not isothermal comparisons.',fontsize=9)
            name=slug(compound)+'_gamma_'+('log' if logscale else 'linear')+'.png'
            fig.savefig(folder/name,dpi=135);plt.close(fig);links.append((compound+f' ({len(partners)} partners) — '+('log gamma' if logscale else 'linear gamma'),name))
        inventory.append(dict(compound=compound,n_partners=len(partners),n_observations=len(unique),linear='gamma_across_partners/'+slug(compound)+'_gamma_linear.png',log='gamma_across_partners/'+slug(compound)+'_gamma_log.png'))
        print('GAMMA PARTNERS',compound,flush=True)
    pd.DataFrame(inventory).to_csv(out/'compound_plot_inventory.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'partner_composition_temperature_coverage.csv',index=False)
    write_index(folder/'index.html','Activity coefficients across partners','Partner shapes preserve the earlier plotting scheme. Four method colors, fixed versus uncertain inputs, and common gamma ranges within each comparison. Multi-partner compounds are identified by the partner count.',links)
    return pd.DataFrame(inventory)

def phase_parameter_text(parameters,diagnostics,system,case):
    if parameters is None:return 'Full fitted parameter values: parameters.csv'
    lines=['Central fitted parameters' if case=='fixed_inputs' else 'Refit parameter medians (not parameters of the pointwise median curve)']
    labels={'constant_tau':'Constant tau','constant_energy':'Constant energy (c = tau at 400 K)','quadratic_energy_7p':'Quadratic interaction energies (7 parameters)'}
    for method in LAWS:
        rows=parameters[parameters.system.eq(system)&parameters.case.eq(case)&parameters.method.eq(method)]
        if case=='fixed_inputs':rows=rows[rows.draw_id.eq(-1)]
        else:
            rows=rows[rows.draw_id.ge(0)]
            if diagnostics is not None:
                d=diagnostics[diagnostics.system.eq(system)&diagnostics.case.eq(case)&diagnostics.method.eq(method)&diagnostics.draw_id.ge(0)]
                good=set(d.loc[bool_column(d,'success'),'draw_id'])
                if not len(d) or len(good)/len(d)<THRESHOLD:
                    lines.append(labels[method]+': medians unavailable (<90% converged refits)');continue
                rows=rows[rows.draw_id.isin(good)]
        if not len(rows):lines.append(labels[method]+': unavailable');continue
        def value(field):
            result=rows[field].median() if field in rows else np.nan
            return f'{result:.5g}' if np.isfinite(result) else 'unavailable'
        lines.append(labels[method]+':')
        if method=='quadratic_energy_7p':
            lines.append('  '+', '.join(field+'='+value(field) for field in ['a12','b12','c12_poly']))
            lines.append('  '+', '.join(field+'='+value(field) for field in ['a21','b21','c21_poly','alpha']))
        else:lines.append('  '+', '.join(field+'='+value(field) for field in ['c12','c21','alpha']))
    return '\n'.join(lines)

def phase_plots(out,phase,observations,omitted,noise,pure,parameters=None,diagnostics=None):
    folder=out/'phase_diagrams';folder.mkdir(exist_ok=True);links=[]
    noise=noise.drop_duplicates(['system','source_row']).set_index(['system','source_row'])
    benchmark_root=ROOT/'data/output/20261125/sle_gp_stages_073903_404443/code11_vs_gpytorch'
    for system,g in phase.groupby('system',sort=True):
        raw=observations[observations.system.eq(system)];excluded=omitted[omitted.system.eq(system)]
        fig=plt.figure(figsize=(16,9.5),layout='constrained');grid=fig.add_gridspec(2,2,height_ratios=[3,1.3])
        left=fig.add_subplot(grid[0,0]);right=fig.add_subplot(grid[0,1],sharey=left);axes=[left,right]
        for col,(case,title) in enumerate(CASES.items()):
            ax=axes[col];part=g[g.case.eq(case)];suppressed=0
            for method in LAWS:
                a=part[part.method.eq(method)].sort_values('x1');label,color=METHODS[method]
                ax.plot(a.x1,a.central_K,color=color,lw=1.2,ls='--' if case=='source_uncertainty' else '-',alpha=.8,
                    label=label+(' — central' if case=='source_uncertainty' else ''))
                if case=='source_uncertainty':
                    med=a.median_K.to_numpy(dtype=float);low=a.lower_95_K.to_numpy(dtype=float);high=a.upper_95_K.to_numpy(dtype=float)
                    valid=np.isfinite(med)&np.isfinite(low)&np.isfinite(high)&(a.finite_draw_fraction.to_numpy()>=THRESHOLD)
                    suppressed+=int((~valid).sum())
                    ax.plot(a.x1,np.where(valid,med,np.nan),c=color,lw=1.8,label='Refit median: '+label)
                    ax.fill_between(a.x1,low,high,where=valid,color=color,alpha=.12,interpolate=False)
            if case=='source_uncertainty':
                sd=np.array([noise.loc[(system,int(row.source_row)),'physical_sd_K'] if (system,int(row.source_row)) in noise.index else 0. for row in raw.itertuples()],dtype=float)
                sd=np.nan_to_num(sd,nan=0.)
                ax.errorbar(raw.x1,raw.T_K,yerr=sd,fmt='o',color='black',ms=4,capsize=2,ls='none',zorder=8,label='Retained SLE observations (source SD)')
            else: ax.scatter(raw.x1,raw.T_K,c='black',s=23,zorder=8,label='Retained SLE observations')
            ax.scatter(excluded.x1,excluded.T_K,c='red',marker='X',s=65,zorder=9,label='Excluded observed minimum')
            # Existing sparse Code 11 GP is contextual and is never refitted.
            reference=benchmark_root/(slug(system)+'_code11_phase_curve.csv')
            if reference.exists():
                b=pd.read_csv(reference);field='smiles_GP_stable_liquidus_K'
                if field in b:ax.plot(b.x1,b[field].where(b[field]>0),color='gray',ls=':',lw=.9,label='Preserved sparse Code 11 GP (context)')
            endpoint=[]
            for c in [0,1]:
                own=raw[raw.component_index.eq(c)]
                if len(own):
                    key=own.primary_key.iloc[0];q=pure[pure.primary_key.eq(key)]
                    if len(q):endpoint.append((1-c,float(q.Tm_K.iloc[0])))
            if endpoint:ax.scatter([x for x,t in endpoint],[t for x,t in endpoint],marker='D',facecolors='white',edgecolors='black',s=30,zorder=8,label='Supplied central pure Tm')
            ax.set(title=title,xlabel='Stored component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=6.5)
            if suppressed:ax.text(.02,.02,f'{suppressed} method/grid intervals unavailable (<90% valid refits or nonfinite)',transform=ax.transAxes,fontsize=7,bbox=dict(fc='white',ec='none',alpha=.85))
        for col,case in enumerate(CASES):
            text_ax=fig.add_subplot(grid[1,col]);text_ax.axis('off')
            text_ax.text(.01,.98,phase_parameter_text(parameters,diagnostics,system,case),va='top',fontsize=8,family='monospace')
        fig.suptitle(system+'\nThree NRTL liquidus fits; source-refit full branches saved in arrays, central CSVs retain displayed branches',fontsize=11)
        fig.supxlabel('Right: dashed = central fit, solid = perturb-and-refit median, shading = central 95% propagated sensitivity interval.\nObservation error bars show one source SD (or the retained SD proxy), not the same interval as the model shading.',fontsize=9)
        name=slug(system)+'.png';fig.savefig(folder/name,dpi=135);plt.close(fig);links.append((system,name))
        print('PHASE',system,flush=True)
    write_index(folder/'index.html','NRTL liquidus fits: fixed versus source-uncertain inputs','Same retained observations, fixed-input central fit and uncertainty propagated by repeated optimized refits. Source uncertainty is not a fitted posterior. Curves with unresolved roots remain gaps.',links,
        extra='<p><a href="../parameter_functions/index.html">Parameters and their temperature functions</a> | <a href="../gamma_by_mixture/index.html">Discrete activities</a></p>')

def parameter_plots(out,functions,parameters):
    folder=out/'parameter_functions';folder.mkdir(exist_ok=True);links=[]
    for system,g in functions.groupby('system',sort=True):
        for stem,fields,ylabel in [('tau',['tau12','tau21'],'Dimensionless tau'),('interaction_energy',['delta_g12_J_mol','delta_g21_J_mol'],'Interaction energy difference / (J/mol)')]:
            fig,axes=plt.subplots(3,2,figsize=(15,12),layout='constrained')
            for row,method in enumerate(LAWS):
                for col,(case,title) in enumerate(CASES.items()):
                    ax=axes[row,col];a=g[g.method.eq(method)&g.case.eq(case)].sort_values('T_K')
                    for field,color in zip(fields,['tab:blue','tab:orange']):
                        ax.plot(a.T_K,a[field+'_central'],c=color,ls='--' if case=='source_uncertainty' else '-',lw=1,label=field+' central')
                        if case=='source_uncertainty':
                            ax.plot(a.T_K,a[field+'_median'],c=color,lw=1.5,label=field+' refit median')
                            low=a[field+'_lower_95'].to_numpy();high=a[field+'_upper_95'].to_numpy()
                            ax.fill_between(a.T_K,low,high,where=np.isfinite(low)&np.isfinite(high),color=color,alpha=.15)
                    ax.set(title=METHODS[method][0]+'\n'+title,xlabel='Temperature / K',ylabel=ylabel);ax.grid(alpha=.2);ax.legend(fontsize=7)
            fig.suptitle(system+'\nTemperature dependence of fitted NRTL parameters; energy differences are distinct from fusion enthalpies',fontsize=11)
            name=slug(system)+'_'+stem+'.png';fig.savefig(folder/name,dpi=125);plt.close(fig);links.append((system+' — '+stem.replace('_',' '),name))
        central=parameters[parameters.system.eq(system)&parameters.draw_id.eq(-1)]
        central.to_csv(folder/(slug(system)+'_central_parameters.csv'),index=False)
        links.append((system+' — fitted central parameters (CSV)',slug(system)+'_central_parameters.csv'))
    write_index(folder/'index.html','NRTL parameters and temperature functions','Constant tau, constant interaction energy, and quadratic interaction energy NRTL. Both ordered directions are retained. All refitted parameter vectors are in the root parameters.csv file.',links)

def bool_column(frame,name):
    if name not in frame:return pd.Series(False,index=frame.index)
    s=frame[name]
    if s.dtype==bool:return s
    return s.astype(str).str.lower().isin(['true','1','1.0'])

def report(out,gamma,phase,scores,diagnostics,parameters,inventory,observations,omitted,protocol):
    summaries=[]
    for (case,method),g in scores.groupby(['case','method']):
        complete=g.n_finite.eq(g.n_points)&g.central_RMSE_K.notna()
        summaries.append(dict(case=case,method=method,total_mixtures=len(g),complete_central_mixtures=int(complete.sum()),
            mean_central_RMSE_K=g.loc[complete,'central_RMSE_K'].mean(),median_central_RMSE_K=g.loc[complete,'central_RMSE_K'].median(),
            complete_median_curve_mixtures=int(g.median_curve_RMSE_K.notna().sum()),
            mean_median_curve_RMSE_K=g.median_curve_RMSE_K.mean(),median_median_curve_RMSE_K=g.median_curve_RMSE_K.median(),
            mixtures_central_RMSE_at_most_3K=int((g.loc[complete,'central_RMSE_K']<=3).sum()),
            median_complete_draw_fraction=g.complete_draw_fraction.median(),median_draw_RMSE_K=g.draw_RMSE_median_K.median()))
    summary=pd.DataFrame(summaries);summary.to_csv(out/'comparison_summary.csv',index=False)
    opt=[]
    for (case,method),g in diagnostics.groupby(['case','method']):
        use=g[g.draw_id.ge(0)] if case=='source_uncertainty' else g[g.draw_id.eq(-1)]
        opt.append(dict(case=case,method=method,records=len(use),optimizer_success_fraction=bool_column(use,'success').mean(),
            bound_hit_fraction=bool_column(use,'bound_hit').mean(),mean_root_failure_fraction=use.root_failure_fraction.mean(),
            mean_multi_root_fraction=use.multi_root_fraction.mean()))
    optimizer=pd.DataFrame(opt);optimizer.to_csv(out/'optimizer_summary.csv',index=False)
    complete=scores[scores.n_finite.eq(scores.n_points)&scores.central_RMSE_K.notna()]
    systems=set(scores.system)
    for case in CASES:
        for method in LAWS:systems &= set(complete[complete.case.eq(case)&complete.method.eq(method)].system)
    matched=complete[complete.system.isin(systems)].groupby(['case','method']).agg(n_mixtures=('system','size'),mean_central_RMSE_K=('central_RMSE_K','mean'),median_central_RMSE_K=('central_RMSE_K','median')).reset_index()
    matched.to_csv(out/'matched_complete_mixture_summary.csv',index=False)
    direct=gamma[gamma.method.eq('direct_sle')][['system','source_row','component_index','case','gamma_central','gamma_median']].rename(columns={'gamma_central':'direct_gamma_central','gamma_median':'direct_gamma_median'})
    comparisons=gamma[gamma.method.ne('direct_sle')].merge(direct,on=['system','source_row','component_index','case'],how='left',validate='many_to_one')
    with np.errstate(divide='ignore',invalid='ignore'):
        comparisons['abs_log_ratio_central']=np.abs(np.log(comparisons.gamma_central/comparisons.direct_gamma_central))
        comparisons['abs_log_ratio_medians']=np.abs(np.log(comparisons.gamma_median/comparisons.direct_gamma_median))
    comparisons.to_csv(out/'gamma_agreement_with_direct_SLE.csv',index=False)
    agreement=comparisons.groupby(['case','method']).agg(n_points=('system','size'),median_abs_log_ratio_central=('abs_log_ratio_central','median'),median_abs_log_ratio_medians=('abs_log_ratio_medians','median')).reset_index()
    agreement.to_csv(out/'gamma_agreement_summary.csv',index=False)
    nsystems=observations.system.nunique();n=len(observations);ndraws=int(diagnostics.draw_id.max()+1) if len(diagnostics) else 0
    text='# Four activity-coefficient methods: fixed and source-uncertain inputs\n\n'
    text+=f'This matched local-fit comparison contains {nsystems} mixtures and {n} retained branch-assigned SLE observations. The same {len(omitted)} minimum-temperature observations remain excluded. Every mixture-specific method sees the same retained points. The designated legacy held-out mixture stays unfitted. This is a descriptive in-sample comparison, not a cross-mixture prediction experiment or blind holdout validation. Historical branch assignments and some pure estimates use the full literature dataset.\n\n'
    text+='## Methods and fixed-input fitting\n\nDirect SLE inversion uses ln(gamma_i)=-ln(x_i)-Hfus_i/R*(1/Tobs-1/Tm_i), under equilibrium with the assigned pure crystalline solid, a single liquid, immiscible pure solids and neglected heat-capacity correction. It has no fitted curve. Inferred activity coefficients are model-derived quantities, not direct activity measurements. The unknown-solid minimum is omitted from all direct-gamma comparisons.\n\n'
    text+='All three NRTL laws are fitted to those inferred gamma labels by bounded iterative nonlinear least squares, minimizing the same unweighted sum of raw-gamma squared errors. This matches the Code 11 fitting space/objective, so it weights large gamma residuals more strongly than a log-gamma or temperature loss. It does not use uncertainty-based point weights. All mixture-specific parameter estimates are deterministic optimized fits using scipy.optimize.least_squares, bounded trust-region-reflective optimization with x_scale=jac. The seven-parameter law uses the preserved original Code 11 optimum and embeddings of the best two-parameter fits as central starts; two-parameter central fits use five starts. This retains the Code 11 model and raw-gamma objective but changes its original Nelder-Mead optimization strategy, so the new result is not claimed to be a bitwise reproduction. See protocol.json for authoritative exact starts, numerical bounds and stopping tolerances.\n\n'
    text+='Constant-tau NRTL has tau12=c12 and tau21=c21; delta_gij(T)=R*T*cij. Constant-interaction-energy NRTL has tauij(T)=400*cij/T and delta_gij=R*400*cij. Both fix alpha=0.3 and have two fitted interaction parameters. Temperature-dependent NRTL with quadratic interaction energies has delta_g12(T)=a12+1e-3*b12*T+1e-5*c12_poly*T^2 and the analogous 21 equation, tauij=delta_gij/(R*T), and fitted alpha: seven fitted parameters in total. This is the Code 11 seven-parameter form; "NRTL-7" is only an informal abbreviation. Energies are in J/mol and temperatures in K. All component orderings and parameter values are retained in parameters.csv.\n\n'
    text+='The numerical optimization configuration is practical_v2: bounded TRF with the same raw-gamma objective and bounds, max_nfev=1000, ftol=1e-6, xtol=1e-7 and gtol=1e-6. Initial stricter stopping tolerances (ftol=xtol=1e-9, gtol=1e-8) produced iteration caps despite objective plateaus; three representative refinements converged in 10--12 evaluations with cost changes below 2e-9. Strict-run source, protocol and cached results remain in initial_strict_optimizer subfolders. Perturbation refits are warm-started from the central fit; previously capped strict runs were refined from their saved same-mode solutions. This changes numerical stopping criteria, not the data, model, objective or source-uncertainty assumptions. The current protocol records the authoritative settings and numerical history.\n\n'
    text+='Fixed-input fits use supplied central pure Tm, fusion enthalpy and mixture temperatures; every input is conditional, with no propagated physical variance. A fixed value is not claimed to be known exactly in nature. The hollow diamond at own x=1, gamma=1 marks the mathematical pure-component limit, not an experimental point or an extra fitting observation. Automatic pure gamma=1 comes from the NRTL equations; no artificial pure-gamma observation is added to the nonlinear objective.\n\n'
    text+='## Source uncertainty: repeated deterministic refits\n\n'
    text+=f'The source-uncertainty case uses {ndraws} perturbation datasets, constructed as {ndraws//2} antithetic pairs rather than {ndraws} independent datasets. Supported positive pure-property spreads are sampled with mean-preserving lognormal distributions; properties without supplied spread remain fixed. Each compound property draw is shared across all its mixtures and methods. Tm and fusion enthalpy are independent where their covariance is unavailable. Each retained mixture temperature is perturbed only using its source-supported physical SD or the preserved proxy: reported u(T)<1 K is represented by Gaussian SD=1 K, which is a modeling proxy rather than a reported standard deviation. The old arbitrary 2 K variance is absent. A missing source SD has zero physical perturbation; the historical 0.1 K numerical tolerance is not sampled or reinterpreted as physical uncertainty.\n\n'
    text+='Each perturbed dataset is refitted using the same raw-gamma objective and law as its fixed-input counterpart. The same sampled observation T is used for direct-gamma inversion, NRTL fitting and NRTL discrete evaluation within a draw. Pure properties enter predicted phase curves through the same draw. Therefore the uncertainty effects are coupled rather than added again as independent error bars. Mixture draws are independent across observations in the absence of supplied covariance; source-level systematic calibration correlations are not estimated.\n\n'
    text+='Refits start from the central optimized solution. Central liquidus roots are continued from the pure endpoints; uncertain-draw roots are selected nearest the central branch path. The ensemble is therefore conditional both on the optimization mode and root path being followed and may miss other parameter minima or root branches. Bands and vertical bars are central 95% propagated input/refit sensitivity intervals, not Bayesian posterior credible intervals, calibrated experimental confidence intervals, or a Gaussian approximation to a parameter posterior. Variable inputs, uncertainty-based weighting and posterior inference are separate choices: this run varies the inputs and refits, retains an unweighted objective, and does not infer a posterior distribution. This is source-uncertainty propagation through optimized models. Neither MCMC nor variational inference is used, and no GP is refitted. Intervals require at least 90% finite, converged draws; failed draws remain recorded and do not receive zero error or zero temperature. Missing intervals use hollow central symbols in gamma plots and explicit gaps/notes in phase plots.\n\n'
    text+='## Liquidus comparison\n\nCentral RMSE is calculated on retained observations. The central curve is the shared fixed-input baseline in both cases, so its identical RMSE entries do not measure an uncertainty effect. Source perturbations can shift the plotted pointwise median curve; complete_median_curve_mixtures and mean/median_median_curve_RMSE_K summarize that curve against the original observations. Parameter values below the source phase panels are componentwise refit medians, which need not parameterize the pointwise median curve. The mean/median central RMSE summaries below include only mixtures with complete finite central predictions; completeness is shown explicitly. Draw RMSE is evaluated against the corresponding perturbed retained temperatures; central and median-curve RMSE are evaluated against the original observed temperatures. Draw RMSE summaries and complete-draw fractions describe propagated sensitivity of this local fit, not out-of-sample accuracy. Direct SLE is an inversion of the observed temperatures and is not given an artificial phase-fit RMSE of zero.\n\n'+md_table(summary)+'\n\n'
    text+='The next table uses the same subset of mixtures with complete central predictions for every NRTL law and both cases, to avoid comparing different surviving subsets.\n\n'+md_table(matched)+'\n\n'
    text+='## Fit stability and mathematical roots\n\n'+md_table(optimizer)+'\n\n'
    text+='Successful optimizer termination does not establish unique parameters or a valid phase diagram. Seven parameters can be weakly identified from a small number of points whose x and T vary together along two branches. Parameter-bound hits, optimizer failures, unresolved roots and mode changes must be read alongside gamma agreement and liquidus residuals. Multiple mathematical temperature roots are searched over 1--5000 K; some are far outside measured temperatures, so a broad-domain root flag is not automatically an observed-domain failure. Lower branch continuations are omitted from the displayed liquidus, while unresolved stable predictions remain gaps. Source-refit full branches remain in saved arrays; central phase CSV columns retain the displayed branches rather than every full central continuation. Raw root diagnostics remain in the saved fit outputs.\n\n'
    text+='## Discrete gamma agreement\n\nAll four methods are evaluated at the same own-component mole fractions and associated observation temperatures. The source-uncertainty panels show paired-input propagation, including supported mixture-temperature uncertainty in direct SLE. This is a deliberate broader uncertainty budget than the earlier direct-SLE plots that held mixture T fixed. Different widths across methods can reflect nonlinear propagation and pooling through an NRTL law; a narrower interval alone does not establish a better thermodynamic model. Agreement with direct SLE is descriptive because direct inversion depends on uncertain pure inputs and can share SLE-derived property provenance.\n\n'+md_table(agreement)+'\n\n'
    text+='Compounds are grouped across partners using method color and partner shape, preserving earlier marker assignments where available. No gamma trendline, GP, interpolation or extrapolated activity points are introduced. Different partners have different temperature/composition coverage; apparent partner separation is not automatically an isothermal chemical effect. Linear and log companion views retain the full finite ranges.\n\n'
    text+='## Interpretation and next comparison\n\nThe fixed/source comparison holds the NRTL law and fitting objective constant; it shows how the supplied input spreads propagate through deterministic fitting. It does not establish how a fully uncertainty-weighted likelihood or fitted parameter distribution would behave. Comparing these results to the earlier temperature-space MAP NRTL fits also changes fitting space and priors, so any difference cannot be attributed solely to source variance. The preserved sparse Code 11 GP curve is contextual because it was trained on fewer points. A scientifically usable model must reproduce the liquidus and remain numerically/physically interpretable, as well as matching inferred gamma points.\n\n'
    text+='[NRTL phase diagrams](phase_diagrams/index.html) | [Gamma by mixture](gamma_by_mixture/index.html) | [Gamma across partners](gamma_across_partners/index.html) | [Parameters and functions](parameter_functions/index.html)\n\n'
    text+='[All scores](scores.csv) | [All gamma values](gamma_points.csv) | [All parameter draws](parameters.csv) | [Fit diagnostics](fit_diagnostics.csv) | [Protocol](protocol.json)\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    write_index(out/'index.html','Four methods: fixed inputs versus source uncertainty',f'{nsystems} mixtures; {n} retained SLE points. Direct SLE and three NRTL laws, matched fitting objective, and propagated source-input sensitivity. No MCMC, variational inference, or new GP fits.',[
        ('NRTL liquidus phase diagrams','phase_diagrams/index.html'),('Discrete gamma by mixture, linear and log','gamma_by_mixture/index.html'),
        ('Discrete gamma across partners, linear and log','gamma_across_partners/index.html'),('Fitted parameters and temperature functions','parameter_functions/index.html'),
        ('Methods, tables and discussion','REPORT.md'),('Comparison summary','comparison_summary.csv'),('Scores for every mixture and case','scores.csv'),
        ('Activity coefficients and intervals','gamma_points.csv'),('Parameter vectors for all refits','parameters.csv'),('Fit diagnostics','fit_diagnostics.csv'),('Protocol and assumptions','protocol.json')],
        extra='<h2>Compound coverage</h2>'+inventory[['compound','n_partners','n_observations']].to_html(index=False,escape=True))
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT);args=parser.parse_args();out=args.output.resolve()
    if ROOT not in out.parents:raise ValueError('Outputs must stay inside Eutectics')
    gamma=pd.read_csv(out/'gamma_points.csv');phase=pd.read_csv(out/'phase_curves.csv');scores=pd.read_csv(out/'scores.csv')
    diagnostics=pd.read_csv(out/'fit_diagnostics.csv');parameters=pd.read_csv(out/'parameters.csv');functions=pd.read_csv(out/'parameter_functions.csv')
    observations=pd.read_csv(out/'inputs/retained_observations.csv');omitted=pd.read_csv(out/'inputs/excluded_minima.csv')
    noise=pd.read_csv(out/'inputs/mixture_uncertainty.csv');pure=pd.read_csv(out/'inputs/pure_properties.csv');protocol=json.loads((out/'protocol.json').read_text())
    if not set(gamma.method).issubset(METHODS):raise ValueError('Unknown activity-coefficient method')
    markers,order=marker_mapping(gamma,out)
    phase_plots(out,phase,observations,omitted,noise,pure,parameters,diagnostics)
    view=gamma_by_mixture(out,gamma,markers);pd.DataFrame(view).to_csv(out/'plot_interval_diagnostics.csv',index=False)
    inventory=gamma_across_partners(out,gamma,markers,order)
    parameter_plots(out,functions,parameters)
    summary=report(out,gamma,phase,scores,diagnostics,parameters,inventory,observations,omitted,protocol)
    (out/'PLOTS_COMPLETED.json').write_text(json.dumps(dict(phase_diagrams=phase.system.nunique(),gamma_mixture_figures=2*gamma.system.nunique(),
        gamma_partner_figures=2*gamma.compound.nunique(),parameter_function_figures=2*functions.system.nunique()),indent=2))
    print(summary.to_string(index=False),flush=True);print('PLOTS COMPLETE',out,flush=True)
if __name__=='__main__':main()
