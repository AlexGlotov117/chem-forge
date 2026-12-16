"""Strict x,T reproduction plots: Code 11, parameter parity, independent GPyTorch fitting."""
import argparse,json,sys,html,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,torch
from models.code11_branch_gp import Code11BranchGP
from data_processing.run_expanded_shared_identity_sle import _slug,_plot_phase_diagram,HOLDOUT


def run(stage,output):
    torch.set_num_threads(1)
    reference=stage/'code11_vs_gpytorch'
    reference_records=json.loads((reference/'code11_parameters.json').read_text())
    training=pd.read_csv(reference/'code11_training_data.csv',float_precision='round_trip')
    stage_manifest=json.loads((stage/'run_manifest.json').read_text())
    source=Path(stage_manifest['source_run'])
    observed=pd.read_csv(source/'inferred_activity_coefficients.csv')
    chosen=pd.read_csv(stage/'training_data.csv')
    chosen=chosen[chosen.component_index.isin((0,1))]
    props=pd.read_csv(source/'selected_pure_properties.csv')
    properties={s:{int(r.component_index):r._asdict() for r in g.itertuples(index=False)} for s,g in props.groupby('system')}
    assignments=pd.read_csv(source/'liquidus_branch_assignments.csv')
    points={s:g[['x1','T_K','Source Row']].to_dict('records') for s,g in assignments.groupby('mixture')}
    fit_metrics=pd.read_csv(output/'independent_fits/fit_metrics.csv')
    destination=output/'plots'
    destination.mkdir()
    contour_metrics,phase_metrics,records,links=[],[],{},[]
    # Mixtures with both Code 11 branches converged are handled first.
    systems=sorted(reference_records,key=lambda s:(sum(bool(reference_records[s][str(c)]['optimizer_warnings']) for c in (0,1)),s))
    for system in systems:
        print('Plotting strict x,T:',system,flush=True)
        slug=_slug(system)
        frames={c:training[training.system.eq(system)&training.component_index.eq(c)] for c in (0,1)}
        models={'parameter_transfer':{},'independent':{}}
        branch_flags=[]
        files=[]
        for c in (0,1):
            reference_record=reference_records[system][str(c)]
            model=Code11BranchGP.from_reference(frames[c],reference_record)
            models['parameter_transfer'][c]=model
            with torch.no_grad():
                x=model.model.train_inputs[0]
                covariance=model.model.rq(x).to_dense()+(model.model.white.variance+model.model.likelihood.noise)*torch.eye(len(x),dtype=torch.float64)
                condition=float(torch.linalg.cond(covariance))
            fragile=condition>1e14
            ref_warning=bool(reference_record['optimizer_warnings'])
            branch_flags.append({'component_index':c,'code11_optimizer_warning':ref_warning,'condition_number':condition,'numerically_fragile':fragile})
            fit_row=fit_metrics[fit_metrics.system.eq(system)&fit_metrics.component_index.eq(c)].iloc[0]
            if fit_row.status=='completed':
                fitted=json.loads((output/'independent_fits'/f'{slug}_component{c}_parameters.json').read_text())
                models['independent'][c]=Code11BranchGP.from_fitted_record(frames[c],fitted)
            grid=pd.read_csv(reference/f'{slug}_component{c}_contours.csv',float_precision='round_trip')
            query=np.column_stack((grid.x_i if c==0 else 1-grid.x_i,grid.T_K))
            surfaces=[(grid.code11_ln_gamma_mean.to_numpy(),grid.code11_ln_gamma_sd.to_numpy())]
            labels=['Code 11 reference']
            saved=grid[['x_i','T_K','code11_ln_gamma_mean','code11_ln_gamma_sd']].copy()
            for mode in ('parameter_transfer','independent'):
                if c not in models[mode]:
                    surfaces.append(None)
                    labels.append('Independent fit omitted: designated holdout' if system==HOLDOUT else 'Independent fit unavailable')
                    continue
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    mean,sd=models[mode][c].predict_ln(query)
                surfaces.append((mean,sd))
                residual=mean-grid.code11_ln_gamma_mean.to_numpy()
                rmse=float(np.sqrt(np.mean(residual**2)))
                labels.append(('GPyTorch: same parameters' if mode=='parameter_transfer' else 'GPyTorch: independent MLL fit')+f'\nln(gamma) RMSE = {rmse:.3g}')
                saved[f'{mode}_ln_gamma_mean']=mean
                saved[f'{mode}_ln_gamma_sd']=sd
                optimizer=models[mode][c].parameter_record()['optimization']
                contour_metrics.append({'system':system,'component_index':c,'mode':mode,'code11_optimizer_warning':ref_warning,
                    'condition_number':condition,'numerically_fragile_reference':fragile,'n_total':len(mean),
                    'n_finite':int(np.isfinite(mean).sum()),'ln_gamma_RMSE':rmse,
                    'max_abs_ln_gamma_error':float(np.max(np.abs(residual))),
                    'sd_RMSE':float(np.sqrt(np.mean((sd-grid.code11_ln_gamma_sd.to_numpy())**2))),
                    'contour_pass_1e_3':rmse<=1e-3,'optimizer_success':optimizer.get('optimizer_success'),
                    'warnings':' | '.join(str(w.message) for w in caught)})
            saved.to_csv(destination/f'{slug}_component{c}_comparison.csv',index=False)
            nx,nt=grid.x_i.nunique(),grid.T_K.nunique()
            xx=grid.x_i.to_numpy().reshape(nt,nx);tt=grid.T_K.to_numpy().reshape(nt,nx)
            mean_limit=max(.1,float(np.max(np.abs(grid.code11_ln_gamma_mean))))
            sd_limit=max(.01,float(np.max(grid.code11_ln_gamma_sd)))
            fig,axes=plt.subplots(2,3,figsize=(16,8),sharex=True,sharey=True,constrained_layout=True)
            branch=observed[observed.system.eq(system)&observed.component_index.eq(c)]
            stars=chosen[chosen.system.eq(system)&chosen.component_index.eq(c)]
            for col,surface in enumerate(surfaces):
                axes[0,col].set_title(labels[col],fontsize=10)
                if surface is None:
                    for ax in axes[:,col]:
                        ax.text(.5,.5,labels[col],ha='center',va='center',wrap=True,transform=ax.transAxes)
                    continue
                for row,(values,levels,cmap) in enumerate(((surface[0],np.linspace(-mean_limit,mean_limit,31),'coolwarm'),(surface[1],np.linspace(0,sd_limit,31),'viridis'))):
                    ax=axes[row,col]
                    contour=ax.contourf(xx,tt,values.reshape(nt,nx),levels=levels,cmap=cmap,extend='both' if row==0 else 'max')
                    fig.colorbar(contour,ax=ax,label='Mean ln(gamma)' if row==0 else 'Latent SD ln(gamma)')
                    if row==0:
                        ax.scatter(branch.x_i,branch.T_K,c=branch.ln_gamma,cmap=cmap,norm=contour.norm,s=22,edgecolors='black')
                    ax.scatter(stars.x_i,stars.T_K,marker='*',s=100,facecolors='none',edgecolors='lime',linewidths=1.5)
                    ax.set(xlim=(.01,1),ylim=(tt.min(),tt.max()))
                    if row==1:ax.set_xlabel('Solid component mole fraction x_i (display only)')
                    if col==0:ax.set_ylabel('Temperature / K')
            notice=('Code 11 optimizer warning; ' if ref_warning else '')+('ill-conditioned reference covariance; ' if fragile else '')
            fig.suptitle(f'{system}: {properties[system][c]["component_name"]}\nIndependent per-mixture/component GPs; INPUTS = overall x1,T only\n{notice}Common color scales use Code 11 range; saturated values are retained in CSVs.')
            filename=f'{slug}_component{c}_strict_xt.png';fig.savefig(destination/filename,dpi=170);plt.close(fig);files.append(filename)
        curves={}
        system_obs=observed[observed.system.eq(system)]
        selected=chosen[chosen.system.eq(system)]
        for mode,adapters in models.items():
            if len(adapters)!=2:continue
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                _plot_phase_diagram(system,mode,system_obs,points,properties,adapters,{},selected,
                                    destination,destination,model_label=f'GPyTorch {mode}')
            curve=pd.read_csv(destination/f'{slug}_{mode}_phase_curve.csv')
            curves[mode]=curve
            teacher=pd.read_csv(reference/f'{slug}_code11_phase_curve.csv')
            error=curve.smiles_GP_stable_liquidus_K.to_numpy()-teacher.smiles_GP_stable_liquidus_K.to_numpy()
            phase_metrics.append({'system':system,'mode':mode,'n_total':len(error),'n_finite':int(np.isfinite(error).sum()),
                'liquidus_vs_code11_RMSE_K':float(np.sqrt(np.mean(error**2))),
                'max_abs_liquidus_difference_K':float(np.max(np.abs(error))),
                'phase_pass_0_05K':bool(np.isfinite(error).all() and np.max(np.abs(error))<=.05),
                'code11_optimizer_warning':any(r['code11_optimizer_warning'] for r in branch_flags),
                'numerically_fragile_reference':any(r['numerically_fragile'] for r in branch_flags),
                'warnings':' | '.join(str(w.message) for w in caught)})
        teacher=pd.read_csv(reference/f'{slug}_code11_phase_curve.csv')
        fig,axes=plt.subplots(1,2,figsize=(13,5.5),sharex=True,sharey=True,constrained_layout=True)
        for ax,mode in zip(axes,('parameter_transfer','independent')):
            ax.plot(teacher.x1,teacher.smiles_GP_stable_liquidus_K,color='tab:green',linewidth=3,label='Code 11 stable liquidus')
            if mode in curves:
                frame=curves[mode]
                for c,column in enumerate(k for k in frame if k.endswith('_solid_branch_SLE_K')):
                    ax.plot(frame.x1,frame[column],color=('tab:blue','tab:orange')[c],linestyle='--',linewidth=1,label=f'GPyTorch solid branch {c+1}')
                ax.plot(frame.x1,frame.smiles_GP_stable_liquidus_K,color='tab:purple',linestyle=':',linewidth=2,label=f'GPyTorch {mode}')
            else:
                ax.text(.5,.5,'Independent fit omitted for designated holdout',transform=ax.transAxes,ha='center',wrap=True)
            raw=pd.DataFrame(points[system]);ax.scatter(raw.x1,raw.T_K,c='gray',s=22,label='Experimental SLE',zorder=4)
            ax.scatter(selected.x1,selected.T_K,marker='*',s=100,facecolors='none',edgecolors='black',label='Code 11 selected points',zorder=5)
            ax.set(title='Same-parameter numerical check' if mode=='parameter_transfer' else 'Independently trained GPyTorch',xlabel='Overall component 1 mole fraction x1',xlim=(0,1));ax.grid(alpha=.2)
        axes[0].set_ylabel('SLE temperature / K');axes[1].legend(fontsize=7)
        notices=[]
        if any(r['code11_optimizer_warning'] for r in branch_flags):notices.append('Code 11 optimizer warning')
        if any(r['numerically_fragile'] for r in branch_flags):notices.append('Numerically ill-conditioned Code 11 reference')
        if system==HOLDOUT:notices.append('Designated holdout: reference reproduction only, no independent fit')
        fig.suptitle(f'{system}\nStrict x,T-only comparison; '+('; '.join(notices) if notices else 'Code 11 reference optimizers converged'))
        filename=f'{slug}_strict_xt_sle.png';fig.savefig(destination/filename,dpi=180);plt.close(fig);files.append(filename)
        records[system]=branch_flags
        links.append((system,files,notices))
        pd.DataFrame(contour_metrics).to_csv(output/'strict_contour_metrics.csv',index=False)
        pd.DataFrame(phase_metrics).to_csv(output/'strict_phase_metrics.csv',index=False)
        (output/'conditioning.json').write_text(json.dumps(records,indent=2))
    rows=''.join('<tr><td>'+html.escape(s)+('<br><strong>'+html.escape('; '.join(notices))+'</strong>' if notices else '')+'</td>'+''.join('<td><a href="plots/'+html.escape(f,quote=True)+'">'+label+'</a></td>' for f,label in zip(files,('Component 1 contours','Component 2 contours','SLE comparison')))+'</tr>' for s,files,notices in links)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Strict Code 11 x,T reproduction</title><style>body{font:16px system-ui;margin:32px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse}</style><h1>Code 11 versus independent x,T-only GPyTorch GPs</h1><p>One GP per mixture and solid-component branch. No pooling across partners, no descriptors, no rotation or surface-loss calibration. Original selected experimental points, 100 anchors per component, ideal-range scaling and RQ+White kernel are matched.</p><p>Each contour shows Code 11, GPyTorch with transferred Code 11 parameters (numerical check), and independently optimized GPyTorch from all-one kernel initialization. Those modes are not interchangeable. Reference optimizers without warnings are listed first. Covariance condition numbers above 1e14 are separately flagged, even if Code 11 reported convergence.</p><p>Descriptive checks: contour RMSE ≤ 1e-3 in ln(gamma), maximum phase difference ≤ 0.05 K. Failed gates remain in the metrics; no field copying or extra gamma targets. The designated holdout is omitted from independent fitting; its transferred-reference check is not a transfer-prediction evaluation.</p><p><a href="strict_contour_metrics.csv">Contour metrics and gates</a> | <a href="strict_phase_metrics.csv">Phase metrics and gates</a> | <a href="independent_fits/fit_metrics.csv">Independent optimizer status</a> | <a href="conditioning.json">Reference conditioning</a></p><table><tr><th>Mixture and flags</th><th colspan="2">Contours</th><th>SLE</th></tr>'+rows+'</table>')
    (output/'plot_manifest.json').write_text(json.dumps({'source_stage_run':str(stage),'source_code11_run':str(reference),
        'model_scope':'Independent (mixture, component) GPs; not one compound GP pooled over partners',
        'inputs':['overall_x1','T_K'],'descriptors':False,'n_anchors_per_component':100,
        'parameter_transfer':'Saved Code 11 scalar hyperparameters installed as float64 tensors in GPyTorch; no optimization',
        'independent_fit':'Same sparse targets, scaling, all-one RQ+White initialization, learned likelihood starting at 1e-5 with 1e-6 floor; SciPy L-BFGS-B negative log marginal likelihood. No contour-matching optimization.',
        'reference_conditioning_flag':1e14,'contour_RMSE_gate':1e-3,'max_phase_difference_gate_K':.05,
        'holdout':'No new independent fit on designated holdout; reference-parameter reproduction only. Existing study evaluation unchanged.',
        'thermodynamics':'Same source Tm/Hfus and implicit solver: pure solid equilibrium, constant Hfus, no Cp correction, exp(mean log gamma). Pure endpoints use source Tm.',
        'uncertainty':'Conditional latent SD including White and excluding likelihood; no measurement/property propagation.',
        'prioritization':'Mixtures without Code 11 optimizer warnings first; all cases retained, including fragile references and failed independent optimizer statuses.'},indent=2))
    print('COMPLETED PLOTS',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();run(args.stage,args.output)
