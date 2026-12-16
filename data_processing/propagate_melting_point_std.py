"""Propagate recorded multi-source Tm SDs around the retained frozen GP fits."""
import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import gpytorch
from models.partner_sharing_gp import PartnerSharingGP
from models.melting_point_uncertainty import MeltingPointResponse, inverse_temperature_moments, solve_sampled_branch
from data_processing.melting_point_std_inputs import catalog, attach, draws, source_hashes, annotate_inferred_targets
from data_processing.run_partner_sharing_study import context, slug, write_index, dump, reference_curve, HOLDOUT

SOURCE = ROOT/'data/output/20261125/partner_sharing_study_154436_600377'


def load_models(source, frame):
    result = {}
    for primary, group in frame.groupby('primary_key'):
        name = group.solid_name.iloc[0]
        record = json.loads((source/'models'/(slug(name)+'.json')).read_text())
        with gpytorch.settings.min_fixed_noise(double_value=0.):
            model = PartnerSharingGP(group, record['training_records'], 'descriptor' in str(source.parent))
        saved = torch.load(source/'models'/(slug(name)+'.pt'),map_location='cpu',weights_only=True)
        if not torch.equal(model.x,saved['train_x']) or not torch.equal(model.y,saved['train_y']):
            raise ValueError('Training checkpoint mismatch: '+name)
        model.model.load_state_dict(saved['state_dict'])
        for parameter in model.kernel.parameters():
            parameter.requires_grad_(False)
        model.fit_record = record['fit']
        result[primary] = model
    return result


def plot_contour(ctx,key,frame,path):
    system,component = key
    nx,nt=frame.x_i.nunique(),frame.T_K.nunique()
    xx=frame.x_i.to_numpy().reshape(nt,nx);tt=frame.T_K.to_numpy().reshape(nt,nx)
    limit=max(.1,float(frame.code11_ln_gamma_mean.abs().max()))
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained',sharex=True,sharey=True)
    fields=[('Code 11 central mean','code11_ln_gamma_mean','coolwarm',True),
            ('Retained GP central mean','full_ln_gamma_mean','coolwarm',True),
            ('Conditional GP latent SD','full_ln_gamma_sd','viridis',False),
            ('Tm-induced SD at fixed kernels','Tm_induced_ln_gamma_SD','magma',False)]
    chosen=ctx['chosen'][ctx['chosen'].system.eq(system)&ctx['chosen'].component_index.eq(component)]
    for ax,(title,column,cmap,signed) in zip(axes.flat,fields):
        values=frame[column].to_numpy()
        levels=np.linspace(-limit,limit,27) if signed else np.linspace(0,max(.001,float(np.nanmax(values))),27)
        contour=ax.contourf(xx,tt,values.reshape(nt,nx),levels=levels,cmap=cmap,extend='both' if signed else 'max')
        fig.colorbar(contour,ax=ax,label='ln(gamma), dimensionless' if signed else 'SD ln(gamma), dimensionless')
        ax.set(title=title,xlabel='Primary mole fraction x_i',ylabel='Temperature / K')
        if system!=HOLDOUT:
            ax.scatter(chosen.x_i,chosen.T_K,marker='*',s=80,facecolors='none',edgecolors='lime')
    flags=ctx['flags'][key]
    notice=('Code 11 optimizer warning. ' if flags['code11_optimizer_warning'] else '')+('Ill-conditioned Code 11 covariance. ' if flags['numerically_fragile_reference'] else '')
    fig.suptitle(system+' — '+ctx['metadata'][key]['solid_name']+'\n'+notice+
        '\nLiterature Tm spread only; GP SD and property-induced SD remain separate.',fontsize=11)
    fig.savefig(path,dpi=135);plt.close(fig)


def plot_phase(ctx,system,central,table,property_rows,path):
    teacher=reference_curve(ctx,system)
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    ax.plot(teacher.x1,teacher.stable_liquidus_K,c='black',lw=2,label='Code 11 central reference')
    ax.plot(central.x1,central.stable_liquidus_K,c='tab:blue',ls='--',lw=2,label='Retained GP, central Tm')
    if table.Tm_only_lower_95_K.notna().any():
        ax.fill_between(table.x1,table.Tm_only_lower_95_K,table.Tm_only_upper_95_K,color='tab:blue',alpha=.22,
                        label='95% Tm-spread envelope (resolved draws)')
        unresolved=table.root_coverage_fraction.lt(.95)
        if unresolved.any():
            ax.scatter(table.loc[unresolved,'x1'],table.loc[unresolved,'central_liquidus_K'],
                       marker='x',c='red',s=25,label='Below 95% root coverage')
    else:
        ax.text(.02,.03,'No eligible Tm SD: property uncertainty was not assigned.',transform=ax.transAxes,fontsize=9)
    raw=ctx['raw'][system]
    ax.scatter(raw.x1,raw.T_K,c='gray',s=22,label='Observed SLE',zorder=5)
    if system!=HOLDOUT:
        selected=ctx['chosen'][ctx['chosen'].system.eq(system)]
        ax.scatter(selected.x1,selected.T_K,marker='*',s=105,facecolors='none',edgecolors='black',
                   label='Original selected observations',zorder=6)
    for component in (0,1):
        prop=property_rows[(system,component)]
        if prop['Tm_std_applied']:
            ax.errorbar([1 if component==0 else 0],[prop['Tm_K']],yerr=[prop['Tm_std_K']],
                        fmt='o',capsize=5,c='tab:orange',zorder=7,
                        label='Recorded literature Tm SD' if component==0 or not property_rows[(system,0)]['Tm_std_applied'] else None)
    notice=('Code 11 optimizer warning. ' if any(ctx['flags'][(system,c)]['code11_optimizer_warning'] for c in (0,1)) else '')+('Ill-conditioned Code 11 reference. ' if any(ctx['flags'][(system,c)]['numerically_fragile_reference'] for c in (0,1)) else '')
    ax.set(title=system+'\n'+notice+'\nFixed kernels; Tm changes both inferred targets and the SLE equation',
           xlabel='Original component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
    ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(path,dpi=145);plt.close(fig)


def run_case(payload):
    root,points,mode,property_table,sampled = payload
    torch.set_num_threads(1)
    source=SOURCE/('02_partner_identity_sharing' if mode=='identity' else '03_descriptor_sharing')/('points_'+str(points))
    destination=root/('points_'+str(points))/mode
    if (destination/'COMPLETED.json').exists():
        return str(destination)
    destination.mkdir(parents=True,exist_ok=True)
    plots=destination/'plots';plots.mkdir(exist_ok=True)
    ctx=context(points)
    training=pd.read_csv(source/'training_data.csv',float_precision='round_trip')
    models=load_models(source,training)
    responses={key:MeltingPointResponse(model,ctx['properties']) for key,model in models.items()}
    props={(row.system,int(row.component_index)):row._asdict() for row in property_table.itertuples(index=False)}
    sample_count=len(next(iter(sampled.values())))
    metrics,contour_metrics,links=[],[],[]
    for system in sorted({key[0] for key in ctx['metadata']}):
        print('TM UNCERTAINTY',points,mode,system,flush=True)
        stem=slug(system)
        central=pd.read_csv(source/'plots'/(stem+'_phase_curve.csv'))
        eligible=any(props[(system,c)]['Tm_std_applied'] for c in (0,1))
        table=pd.DataFrame({'x1':central.x1,'central_liquidus_K':central.stable_liquidus_K})
        if not eligible:
            for name in ['Tm_only_lower_95_K','Tm_only_upper_95_K','Tm_only_mean_K','Tm_only_SD_K','root_coverage_fraction']:
                table[name]=np.nan
            minimum_coverage=np.nan
            reconstruction_error=0.
            multiroot=0
        else:
            maximum=max(600.,max(props[(system,c)]['Tm_K'] for c in (0,1))+100.,ctx['raw'][system].T_K.max()+50.)
            temperatures=np.linspace(100.,maximum,501)
            largest_draw=max(float(sampled[props[(system,c)]['component_name']].max())
                for c in (0,1) if props[(system,c)]['Tm_std_applied'])
            if largest_draw+100>maximum:
                step=temperatures[1]-temperatures[0]
                temperatures=np.r_[temperatures,np.arange(maximum+step,largest_draw+100+step,step)]
            branch_samples=[];multiroot=0;reconstruction_errors=[]
            for component in (0,1):
                prop=props[(system,component)]
                if not prop['Tm_std_applied']:
                    branch_samples.append(np.tile(central['branch_'+str(component)+'_K'].to_numpy(),(sample_count+1,1)))
                    continue
                meta=ctx['metadata'][(system,component)]
                response=responses[meta['primary_key']]
                xi=central.x1.to_numpy()[1:-1] if component==0 else 1-central.x1.to_numpy()[1:-1]
                query=np.column_stack((np.repeat(xi,len(temperatures)),np.tile(temperatures,len(xi))))
                mean,sensitivity=response.predict(query,meta['partner_key'],meta['partner_descriptor'])
                mean=mean.reshape(len(xi),len(temperatures));sensitivity=sensitivity.reshape(mean.shape)
                tm_draws=np.r_[prop['Tm_K'],sampled[prop['component_name']]]
                curves,root_counts=solve_sampled_branch(central.x1.to_numpy(),component,temperatures,
                    mean,sensitivity,float(prop['Tm_K']),float(prop['Hfus_J_per_mol']),tm_draws)
                branch_samples.append(curves)
                multiroot+=int((root_counts[1:]>1).sum())
                errors=curves[0]-central['branch_'+str(component)+'_K'].to_numpy()
                reconstruction_errors.extend(np.abs(errors[np.isfinite(errors)]))
                grid=pd.read_csv(source/'plots'/(stem+'_component'+str(component)+'_contours.csv'),float_precision='round_trip')
                _,coefficient=response.predict(grid[['x_i','T_K']].to_numpy(),meta['partner_key'],meta['partner_descriptor'])
                inverse_mean,inverse_sd=inverse_temperature_moments(prop['Tm_K'],prop['Tm_std_K'])
                grid['Tm_response_d_ln_gamma_d_inverse_Tm_K']=coefficient
                grid['Tm_induced_ln_gamma_SD']=np.abs(coefficient)*inverse_sd
                grid['property_marginal_ln_gamma_mean']=grid.full_ln_gamma_mean+coefficient*inverse_mean
                grid['conditional_GP_ln_gamma_SD']=grid.full_ln_gamma_sd
                grid['combined_conditional_ln_gamma_SD']=np.sqrt(grid.full_ln_gamma_sd**2+grid.Tm_induced_ln_gamma_SD**2)
                grid['Tm_std_K']=prop['Tm_std_K']
                grid.to_csv(plots/(stem+'_component'+str(component)+'_uncertainty_contours.csv'),index=False)
                image=stem+'_component'+str(component)+'_uncertainty_contours.png'
                plot_contour(ctx,(system,component),grid,plots/image)
                links.append((system+' — '+meta['solid_name']+' uncertainty contours','plots/'+image))
                contour_metrics.append({'system':system,'component_index':component,'Tm_std_K':prop['Tm_std_K'],
                    'max_Tm_induced_ln_gamma_SD':float(grid.Tm_induced_ln_gamma_SD.max()),
                    'interpretation':'Same Tm shifts all labels of a primary; no independent observation-noise assignment'})
            stable=np.fmax(branch_samples[0],branch_samples[1])
            samples=stable[1:]
            coverage=np.isfinite(samples).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                low,high=np.nanquantile(samples,[.025,.975],axis=0)
                mean=np.nanmean(samples,axis=0)
                sd=np.nanstd(samples,axis=0,ddof=1)
            table['Tm_only_lower_95_K']=low;table['Tm_only_upper_95_K']=high
            table['Tm_only_mean_K']=mean;table['Tm_only_SD_K']=sd
            table['n_resolved_draws']=coverage;table['root_coverage_fraction']=coverage/sample_count
            table['branch_0_n_resolved_draws']=np.isfinite(branch_samples[0][1:]).sum(axis=0)
            table['branch_1_n_resolved_draws']=np.isfinite(branch_samples[1][1:]).sum(axis=0)
            table['central_reconstructed_extended_grid_K']=stable[0]
            minimum_coverage=float((coverage/sample_count).min())
            reconstruction_error=max(reconstruction_errors,default=np.nan)
            np.savez_compressed(plots/(stem+'_Tm_only_curve_draws.npz'),x1=central.x1.to_numpy(),
                                stable_liquidus_K=samples,branch_0_K=branch_samples[0][1:],branch_1_K=branch_samples[1][1:])
        table.to_csv(plots/(stem+'_Tm_uncertainty_phase_curve.csv'),index=False)
        image=stem+'_Tm_uncertainty_sle.png'
        plot_phase(ctx,system,central,table,props,plots/image)
        links.append((system+' — phase uncertainty','plots/'+image))
        metrics.append({'system':system,'points_per_branch':points,'mode':mode,'Tm_uncertainty_applied':eligible,
            'component_0_Tm_std_K':props[(system,0)]['Tm_std_K'],'component_1_Tm_std_K':props[(system,1)]['Tm_std_K'],
            'n_property_draws':sample_count if eligible else 0,'minimum_root_coverage_fraction':minimum_coverage,
            'maximum_95_percent_envelope_width_K':float((table.Tm_only_upper_95_K-table.Tm_only_lower_95_K).max()) if eligible else np.nan,
            'central_branch_reconstruction_max_abs_difference_K':reconstruction_error,
            'branch_draw_grid_points_with_multiple_roots':multiroot,
            'interpretation':'Property-spread sensitivity; not a calibrated total predictive interval'})
        pd.DataFrame(metrics).to_csv(destination/'phase_uncertainty_summary.csv',index=False)
        pd.DataFrame(contour_metrics).to_csv(destination/'contour_uncertainty_summary.csv',index=False)
    write_index(destination/'index.html','Recorded Tm SD propagation: '+str(points)+' point(s), '+mode,
        'Only supported multi-record melting-point SDs are propagated. Missing and single-record SDs are unassigned. Kernels, anchors, Hfus and binary temperatures remain fixed. Bands represent literature-property spread, separate from GP predictive SD.',
        [('Phase uncertainty summary','phase_uncertainty_summary.csv'),('Contour uncertainty summary','contour_uncertainty_summary.csv')]+links)
    dump(destination/'COMPLETED.json',{'points_per_branch':points,'mode':mode,'mixtures':len(metrics)})
    return str(destination)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--samples',type=int,default=512)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=args.output or ROOT/'data/output/20261130'/('recorded_Tm_std_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=args.resume)
    print('OUTPUT',root,flush=True)
    before=source_hashes()
    if args.resume and (root/'run_manifest.json').exists():
        previous=json.loads((root/'run_manifest.json').read_text())
        if previous['samples']!=args.samples or previous['source_hashes_before']!=before:
            raise ValueError('Resume inputs differ: use a new output folder for changed SD sources or sample counts.')
    source_catalog=catalog()
    benchmark_context=context(2)
    modeled_systems={system for system,component in benchmark_context['metadata']}
    properties=pd.read_csv(SOURCE/'03_descriptor_sharing/points_2/selected_pure_properties.csv',float_precision='round_trip')
    properties=properties[properties.system.isin(modeled_systems)].copy()
    attached=attach(properties,source_catalog)
    source_catalog['used_by_current_SLE']=source_catalog.component_name.isin(properties.component_name)
    source_catalog.to_csv(root/'melting_point_SD_eligibility.csv',index=False)
    attached.to_csv(root/'selected_properties_with_Tm_SD.csv',index=False)
    annotate_inferred_targets(benchmark_context['observed'],attached).to_csv(root/'inferred_activity_coefficients_with_Tm_uncertainty.csv',index=False)
    sampled,draw_metadata=draws(attached,count=args.samples)
    draw_metadata.to_csv(root/'Tm_input_distributions.csv',index=False)
    pd.DataFrame({'draw_index':np.arange(args.samples),**{slug(name)+'_Tm_K':value for name,value in sampled.items()}}).to_csv(root/'shared_Tm_draws_K.csv',index=False)
    manifest={
        'date':'2026-11-30','source_models':str(SOURCE.relative_to(ROOT)),'samples':args.samples,
        'eligible_catalog_compounds':int(source_catalog.eligible.sum()),
        'eligible_current_compounds':int(attached.loc[attached.Tm_std_applied,'component_name'].nunique()),
        'mixtures_with_eligible_SD':int(attached.loc[attached.Tm_std_applied,'system'].nunique()),
        'eligibility':'Recorded Between-Source Sample SD only; at least 2 distinct numeric literature records and 2 distinct source strings. Generic Value Uncertainty is not reclassified as SD. Selected mean must match the catalog mean.',
        'missing':'Unassigned SD stays blank. Unsupported and single-record components are held fixed only for this propagation, not asserted physically exact.',
        'interpretation':'Between-source literature spread is propagated as input-property uncertainty; not measurement noise, not standard error of the mean, not SD/sqrt(n).',
        'distribution':'Positive lognormal matched to recorded arithmetic mean and SD. Distributional assumption, not a source-reported probability law. Independent across different pure compounds.',
        'correlation':'One Tm draw per primary compound shared across all its mixtures and GP labels; same draw used in the SLE equation. No independent per-point Tm errors.',
        'conditioning':'Fixed GP hyperparameters/scalers/anchor locations. Exact conditional-mean target response to 1/Tm; no kernel refits, new point selection or hyperparameter tuning.',
        'uncertainty_components':'Conditional GP latent SD and Tm-induced SD reported separately; combined ln-gamma SD is conditional-GP variance plus property variance at fixed kernels. SLE envelopes propagate Tm only, not GP function samples.',
        'frozen_inputs':'Fusion enthalpies and binary SLE temperatures remain at source central values. Virtual gamma=1 labels remain exact zeros.',
        'phase_solver':'Same nearest-root continuation and base temperature nodes as the benchmark. Append temperature nodes to cover broad Tm draws; retain original central curve and report extended-domain reconstruction differences.',
        'coverage':'95% envelopes use resolved draws only, with root coverage and root multiplicity exposed. These are sensitivity envelopes, not calibrated total predictive or measurement confidence intervals.',
        'benchmarks':'Original Code 11 and retained frozen GP central fields/curves are preserved. Failed newer adaptive models are not refitted or substituted.',
        'source_hashes_before':before,
        'no_tests':'Requested uncertainty propagation and scientific reporting; no test suite added or run.',
    }
    dump(root/'run_manifest.json',manifest)
    payloads=[(root,points,mode,attached,sampled) for points in (1,2) for mode in ('identity','descriptor')]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(run_case,payload) for payload in payloads]):
            print('CASE COMPLETED',future.result(),flush=True)
    summaries=pd.concat([pd.read_csv(root/('points_'+str(points))/mode/'phase_uncertainty_summary.csv')
        for points in (1,2) for mode in ('identity','descriptor')],ignore_index=True)
    summaries.to_csv(root/'phase_uncertainty_summary.csv',index=False)
    after=source_hashes()
    dump(root/'source_preservation.json',{'before':before,'after':after,'workbooks_unchanged':before==after})
    paths=['data_processing/melting_point_std_inputs.py','models/melting_point_uncertainty.py',
           'data_processing/propagate_melting_point_std.py','models/MELTING_POINT_STD.md']
    hashes=[]
    for relative in paths:
        target=root/'source_snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target)
        hashes.append({'file':relative,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
    pd.DataFrame(hashes).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    eligible=source_catalog[source_catalog.eligible&source_catalog.used_by_current_SLE][
        ['component_name','literature_mean_Tm_K','Tm_std_K','n_distinct_literature_records']]
    write_index(root/'index.html','Recorded melting-point SD propagation',
        'Only supported multi-record melting-point SDs are assigned. Single-record and missing-SD components remain unassigned. This adds correlated property-spread propagation around the retained frozen GPs; central fits and source workbooks are unchanged.',
        [(str(points)+' point(s), '+mode,'points_'+str(points)+'/'+mode+'/index.html')
            for points in (1,2) for mode in ('identity','descriptor')]+[
            ('Eligibility and exclusions','melting_point_SD_eligibility.csv'),
            ('Selected pure properties with SD metadata','selected_properties_with_Tm_SD.csv'),
            ('Phase coverage and envelope summary','phase_uncertainty_summary.csv'),
            ('Inferred activity targets with Tm uncertainty','inferred_activity_coefficients_with_Tm_uncertainty.csv'), ('Input distributions','Tm_input_distributions.csv'),('Shared property draws','shared_Tm_draws_K.csv'),
            ('Assumptions and provenance','run_manifest.json'),('Source preservation','source_preservation.json'),
            ('Method documentation','source_snapshot/models/MELTING_POINT_STD.md')],
        eligible.to_html(index=False,float_format=lambda value:format(value,'.6g')))
    dump(root/'COMPLETED.json',{'cases':4,'mixtures_per_case':31,
        'eligible_current_compounds':manifest['eligible_current_compounds'],'source_workbooks_unchanged':before==after})
    print(eligible.to_string(index=False),flush=True)
    print('COMPLETED',root,flush=True)


if __name__=='__main__':
    main()
