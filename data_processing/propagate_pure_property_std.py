"""Propagate supported Tm and fusion-enthalpy source spreads; no SLE-T noise."""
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
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from data_processing import melting_point_std_inputs as tm
from data_processing import pure_property_std_inputs as inputs
from data_processing.propagate_melting_point_std import SOURCE, load_models
from data_processing.run_partner_sharing_study import context, slug, write_index, dump, reference_curve, HOLDOUT
from models.pure_property_uncertainty import PurePropertyResponse, response_moments, solve_sampled_branch

SNAPSHOT = ['data_processing/pure_property_std_inputs.py', 'models/pure_property_uncertainty.py',
    'data_processing/propagate_pure_property_std.py', 'models/PURE_PROPERTY_STD.md',
    'data_processing/melting_point_std_inputs.py', 'models/melting_point_uncertainty.py',
    'data_processing/propagate_melting_point_std.py', 'data_processing/run_partner_sharing_study.py',
    'models/partner_sharing_gp.py', 'data_processing/calculate_activity_coefficients.py']


def uncertainty_contour(ctx, key, grid, path):
    nt, nx = grid.T_K.nunique(), grid.x_i.nunique()
    xx = grid.x_i.to_numpy().reshape(nt,nx); tt = grid.T_K.to_numpy().reshape(nt,nx)
    limit = max(.1, float(grid.code11_ln_gamma_mean.abs().max()))
    fig, axes = plt.subplots(2,3,figsize=(16,8),layout='constrained',sharex=True,sharey=True)
    fields = [('Code 11 central mean','code11_ln_gamma_mean',True),
        ('Retained GP central mean','full_ln_gamma_mean',True),
        ('Conditional GP latent SD','full_ln_gamma_sd',False),
        ('Tm contribution SD','Tm_induced_ln_gamma_SD',False),
        ('Hfus contribution SD','Hfus_induced_ln_gamma_SD',False),
        ('Combined pure-property SD (includes interaction)','property_induced_ln_gamma_SD',False)]
    property_max = max(.001, float(grid.property_induced_ln_gamma_SD.max()))
    chosen = ctx['chosen'][ctx['chosen'].system.eq(key[0])&ctx['chosen'].component_index.eq(key[1])]
    for ax,(title,column,signed) in zip(axes.flat,fields):
        values = grid[column].to_numpy().reshape(nt,nx)
        maximum = float(np.nanmax(values))
        upper = property_max if column.endswith('induced_ln_gamma_SD') else max(.001,maximum)
        levels = np.linspace(-limit,limit,27) if signed else np.linspace(0,upper,27)
        cf = ax.contourf(xx,tt,values,levels=levels,cmap='coolwarm' if signed else 'magma',extend='both' if signed else 'max')
        fig.colorbar(cf,ax=ax,label='ln(gamma)' if signed else 'SD ln(gamma)')
        if column=='Tm_induced_ln_gamma_SD' and grid.Tm_std_K.isna().all():
            title += '\nNo supported Tm SD; held fixed here'
        if column=='Hfus_induced_ln_gamma_SD' and grid.Hfus_std_J_per_mol.isna().all():
            title += '\nNo supported Hfus SD; held fixed here'
        ax.set(title=title,xlabel='Primary mole fraction x_i',ylabel='Temperature / K')
        if key[0]!=HOLDOUT:
            ax.scatter(chosen.x_i,chosen.T_K,marker='*',s=70,facecolors='none',edgecolors='lime')
    flags = ctx['flags'][key]
    notice = ('Code 11 optimizer warning. ' if flags['code11_optimizer_warning'] else '')+('Ill-conditioned reference. ' if flags['numerically_fragile_reference'] else '')
    fig.suptitle(key[0]+' — '+ctx['metadata'][key]['solid_name']+'\n'+notice+
        '\nIndependent pure Tm/Hfus inputs; shared compound errors; mixture T fixed; GP kernels fixed.',fontsize=11)
    fig.savefig(path,dpi=125); plt.close(fig)


def phase_plot(ctx, system, central, table, props, path):
    teacher = reference_curve(ctx,system)
    fig, ax = plt.subplots(figsize=(10,6),layout='constrained')
    fig.get_layout_engine().set(rect=(0,.045,1,.955))
    ax.plot(teacher.x1,teacher.stable_liquidus_K,c='black',lw=2,label='Code 11 central reference')
    ax.plot(central.x1,central.stable_liquidus_K,c='tab:blue',ls='--',lw=2,label='Retained GP, central properties')
    if table.property_lower_95_K.notna().any():
        ax.fill_between(table.x1,table.property_lower_95_K,table.property_upper_95_K,color='tab:blue',alpha=.22,
            label='95% pure-property spread envelope (resolved draws)')
        low_coverage = table.root_coverage_fraction.lt(.95)
        if low_coverage.any():
            ax.scatter(table.loc[low_coverage,'x1'],table.loc[low_coverage,'central_liquidus_K'],marker='x',c='red',s=25,label='Root coverage below 95%')
    else:
        ax.text(.02,.03,'No supported property SD assigned.',transform=ax.transAxes)
    raw = ctx['raw'][system]
    ax.scatter(raw.x1,raw.T_K,c='gray',s=22,label='Observed SLE',zorder=5)
    if system!=HOLDOUT:
        chosen = ctx['chosen'][ctx['chosen'].system.eq(system)]
        ax.scatter(chosen.x1,chosen.T_K,marker='*',s=100,facecolors='none',edgecolors='black',label='Original selected observations',zorder=6)
    notes=[]
    for c in (0,1):
        p=props[(system,c)]
        if p['Tm_std_applied']:
            ax.errorbar([1 if c==0 else 0],[p['Tm_K']],yerr=[p['Tm_std_K']],fmt='o',capsize=5,c='tab:orange',zorder=7)
        notes.append(p['component_name']+': '+('Tm SD assigned' if p['Tm_std_applied'] else 'no Tm SD')+', '+('Hfus SD assigned' if p['Hfus_std_applied'] else 'no Hfus SD'))
    flags=[ctx['flags'][(system,c)] for c in (0,1)]
    notice=('Code 11 optimizer warning. ' if any(f['code11_optimizer_warning'] for f in flags) else '')+('Ill-conditioned reference. ' if any(f['numerically_fragile_reference'] for f in flags) else '')
    ax.set(title=system+'\n'+notice+'\nBoth target inference and SLE equation use the same pure-property draws',
           xlabel='Original component-1 mole fraction x1',ylabel='Temperature / K',xlim=(0,1))
    fig.text(.01,.005,'; '.join(notes),fontsize=7)
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(path,dpi=140); plt.close(fig)


def run_case(payload):
    root, points, mode, attached, sampled_tm, sampled_h, sample_count = payload
    torch.set_num_threads(1)
    destination = root/('points_'+str(points))/mode
    if (destination/'COMPLETED.json').exists():
        return str(destination)
    destination.mkdir(parents=True,exist_ok=True)
    plots=destination/'plots'; plots.mkdir(exist_ok=True)
    source=SOURCE/('02_partner_identity_sharing' if mode=='identity' else '03_descriptor_sharing')/('points_'+str(points))
    ctx=context(points)
    models=load_models(source,pd.read_csv(source/'training_data.csv',float_precision='round_trip'))
    props={(p.system,int(p.component_index)):p._asdict() for p in attached.itertuples(index=False)}
    responses={primary:PurePropertyResponse(model,props) for primary,model in models.items()}
    phase_metrics, contour_metrics, links = [], [], []
    for system in sorted({key[0] for key in ctx['metadata']}):
        print('PURE PROPERTY',points,mode,system,flush=True)
        stem=slug(system)
        central=pd.read_csv(source/'plots'/(stem+'_phase_curve.csv'))
        eligible=any(props[(system,c)]['Tm_std_applied'] or props[(system,c)]['Hfus_std_applied'] for c in (0,1))
        table=pd.DataFrame(dict(x1=central.x1,central_liquidus_K=central.stable_liquidus_K))
        maximum=max(600.,max(props[(system,c)]['Tm_K'] for c in (0,1))+100.,ctx['raw'][system].T_K.max()+50.)
        temperatures=np.linspace(100.,maximum,501)
        largest=max([float(sampled_tm[props[(system,c)]['component_name']].max())
            for c in (0,1) if props[(system,c)]['Tm_std_applied']]+[maximum-100])
        if largest+100>maximum:
            step=temperatures[1]-temperatures[0]
            temperatures=np.r_[temperatures,np.arange(maximum+step,largest+100+step,step)]
        branches=[]; reconstruction=[]; multiroot=0
        for c in (0,1):
            p=props[(system,c)]
            active=p['Tm_std_applied'] or p['Hfus_std_applied']
            if not active:
                branches.append(np.tile(central['branch_'+str(c)+'_K'].to_numpy(),(sample_count+1,1)))
                continue
            key=(system,c); meta=ctx['metadata'][key]; response=responses[meta['primary_key']]
            xi=central.x1.to_numpy()[1:-1] if c==0 else 1-central.x1.to_numpy()[1:-1]
            query=np.column_stack((np.repeat(xi,len(temperatures)),np.tile(temperatures,len(xi))))
            mean,coefficients=response.predict(query,meta['partner_key'],meta['partner_descriptor'])
            t_draw=np.r_[p['Tm_K'],sampled_tm[p['component_name']] if p['Tm_std_applied'] else np.full(sample_count,p['Tm_K'])]
            h_draw=np.r_[p['Hfus_J_per_mol'],sampled_h[p['component_name']] if p['Hfus_std_applied'] else np.full(sample_count,p['Hfus_J_per_mol'])]
            curves,counts=solve_sampled_branch(central.x1.to_numpy(),c,temperatures,
                mean.reshape(len(xi),len(temperatures)),coefficients.reshape(len(xi),len(temperatures),3),
                p['Tm_K'],p['Hfus_J_per_mol'],t_draw,h_draw)
            branches.append(curves)
            multiroot+=int((counts[1:]>1).sum())
            difference=curves[0]-central['branch_'+str(c)+'_K'].to_numpy()
            reconstruction.extend(np.abs(difference[np.isfinite(difference)]))
            grid=pd.read_csv(source/'plots'/(stem+'_component'+str(c)+'_contours.csv'),float_precision='round_trip')
            rebuilt,coef=response.predict(grid[['x_i','T_K']].to_numpy(),meta['partner_key'],meta['partner_descriptor'])
            st=p['Tm_std_K'] if p['Tm_std_applied'] else 0.
            sh=p['Hfus_std_J_per_mol'] if p['Hfus_std_applied'] else 0.
            moments=response_moments(coef[:,0],coef[:,1],coef[:,2],p['Tm_K'],st,sh)
            for i,name in enumerate(('inverse_Tm','Hfus','inverse_Tm_Hfus_interaction')):
                grid['response_'+name]=coef[:,i]
            for field,col in [('Tm_variance','Tm'),('Hfus_variance','Hfus'),('interaction_variance','interaction'),('variance','property')]:
                grid[col+'_induced_ln_gamma_variance']=moments[field]
                grid[col+'_induced_ln_gamma_SD']=np.sqrt(moments[field])
            grid['property_marginal_ln_gamma_mean']=grid.full_ln_gamma_mean+moments['mean_shift']
            grid['conditional_GP_ln_gamma_variance']=grid.full_ln_gamma_sd**2
            grid['combined_conditional_ln_gamma_variance']=grid.conditional_GP_ln_gamma_variance+moments['variance']
            grid['combined_conditional_ln_gamma_SD']=np.sqrt(grid.combined_conditional_ln_gamma_variance)
            grid['Tm_std_K']=p['Tm_std_K'];grid['Hfus_std_J_per_mol']=p['Hfus_std_J_per_mol']
            grid.to_csv(plots/(stem+'_component'+str(c)+'_uncertainty_contours.csv'),index=False)
            image=stem+'_component'+str(c)+'_uncertainty_contours.png'
            uncertainty_contour(ctx,key,grid,plots/image)
            links.append((system+' — '+meta['solid_name']+' uncertainty contours','plots/'+image))
            contour_metrics.append(dict(system=system,component_index=c,
                max_property_ln_gamma_SD=float(grid.property_induced_ln_gamma_SD.max()),
                central_reconstruction_max_abs_difference=float(np.max(np.abs(rebuilt-grid.full_ln_gamma_mean))),
                Tm_std_K=st,Hfus_std_J_per_mol=sh))
        if eligible:
            stable=np.fmax(branches[0],branches[1]); samples=stable[1:]
            coverage=np.isfinite(samples).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                low,high=np.nanquantile(samples,[.025,.975],axis=0)
                average=np.nanmean(samples,axis=0);sd=np.nanstd(samples,axis=0,ddof=1)
            table['property_lower_95_K']=low;table['property_upper_95_K']=high
            table['property_mean_K']=average;table['property_SD_K']=sd
            table['n_resolved_draws']=coverage;table['root_coverage_fraction']=coverage/sample_count
            table['branch_0_n_resolved_draws']=np.isfinite(branches[0][1:]).sum(axis=0)
            table['branch_1_n_resolved_draws']=np.isfinite(branches[1][1:]).sum(axis=0)
            table['central_reconstructed_extended_grid_K']=stable[0]
            np.savez_compressed(plots/(stem+'_property_curve_draws.npz'),x1=central.x1.to_numpy(),
                stable_liquidus_K=samples,branch_0_K=branches[0][1:],branch_1_K=branches[1][1:])
        else:
            for field in ('property_lower_95_K','property_upper_95_K','property_mean_K','property_SD_K','root_coverage_fraction'):
                table[field]=np.nan
        table.to_csv(plots/(stem+'_property_uncertainty_phase_curve.csv'),index=False)
        image=stem+'_property_uncertainty_sle.png'
        phase_plot(ctx,system,central,table,props,plots/image)
        links.append((system+' — phase uncertainty','plots/'+image))
        phase_metrics.append(dict(system=system,points_per_branch=points,mode=mode,
            property_uncertainty_applied=eligible,
            minimum_root_coverage_fraction=float(table.root_coverage_fraction.min()) if eligible else np.nan,
            maximum_95_percent_envelope_width_K=float((table.property_upper_95_K-table.property_lower_95_K).max()) if eligible else np.nan,
            central_branch_reconstruction_max_abs_difference_K=max(reconstruction,default=0.),
            branch_draw_grid_points_with_multiple_roots=multiroot))
        pd.DataFrame(phase_metrics).to_csv(destination/'phase_uncertainty_summary.csv',index=False)
        pd.DataFrame(contour_metrics).to_csv(destination/'contour_uncertainty_summary.csv',index=False)
    write_index(destination/'index.html',str(points)+' point(s), '+mode+': Tm + Hfus spread',
        'Code 11 and central GP predictions are retained. Pure-property spread is propagated through correlated targets and the SLE equation at fixed GP kernels. Mixture T and x are fixed. Source spread is not a calibrated measurement confidence interval.',
        [('Phase coverage','phase_uncertainty_summary.csv'),('Contour summary','contour_uncertainty_summary.csv')]+links,
        '<h2>Multiple-root cases</h2><p>Nearest-root continuation chooses among these roots; full resolved-root coverage does not establish a unique physical branch.</p>'+
        pd.DataFrame(phase_metrics).loc[lambda f:f.branch_draw_grid_points_with_multiple_roots.gt(0),
            ['system','branch_draw_grid_points_with_multiple_roots']].to_html(index=False))
    dump(destination/'COMPLETED.json',dict(mixtures=len(phase_metrics),points_per_branch=points,mode=mode))
    return str(destination)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--samples',type=int,default=512)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.samples<2:
        raise ValueError('At least two property draws required')
    torch.set_num_threads(1)
    root=args.output or ROOT/'data/output/20261201'/('pure_property_std_'+datetime.now(ZoneInfo('America/New_York')).strftime('%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=args.resume)
    print('OUTPUT',root,flush=True)
    before=tm.source_hashes()
    if args.resume and (root/'run_manifest.json').exists():
        previous=json.loads((root/'run_manifest.json').read_text())
        if previous['samples']!=args.samples or previous['source_hashes_before']!=before:
            raise ValueError('Resume inputs differ; use a new output folder')
    benchmark=context(2)
    systems={s for s,c in benchmark['metadata']}
    properties=pd.read_csv(SOURCE/'03_descriptor_sharing/points_2/selected_pure_properties.csv',float_precision='round_trip')
    properties=properties[properties.system.isin(systems)].copy()
    tc,hc=tm.catalog(),inputs.fusion_catalog()
    attached=inputs.attach(properties,tc,hc)
    for table in (tc,hc):
        table['used_by_current_SLE']=table.component_name.isin(properties.component_name)
    tc.to_csv(root/'melting_point_SD_eligibility.csv',index=False)
    hc.to_csv(root/'fusion_enthalpy_SD_eligibility.csv',index=False)
    attached.to_csv(root/'selected_properties_with_pure_property_SD.csv',index=False)
    sampled_tm,sampled_h,tm_meta,h_meta=inputs.draws(attached,args.samples)
    tm_meta.to_csv(root/'Tm_input_distributions.csv',index=False)
    h_meta.to_csv(root/'Hfus_input_distributions.csv',index=False)
    pd.DataFrame(dict(draw_index=np.arange(args.samples),**{slug(n)+'_Tm_K':v for n,v in sampled_tm.items()},
        **{slug(n)+'_Hfus_J_per_mol':v for n,v in sampled_h.items()})).to_csv(root/'shared_property_draws.csv',index=False)
    targets,covariance,rows=inputs.annotate_targets(benchmark['observed'],attached,sampled_tm,sampled_h)
    targets.to_csv(root/'inferred_activity_coefficients_with_property_uncertainty.csv',index=False)
    np.savez_compressed(root/'ln_gamma_property_covariance.npz',covariance=covariance)
    rows.to_csv(root/'covariance_row_index.csv',index=False)
    eligible_h=hc[hc.eligible&hc.used_by_current_SLE]
    manifest=dict(date='2026-12-01',samples=args.samples,source_models=str(SOURCE.relative_to(ROOT)),
        source_hashes_before=before,mixtures=len(systems),inferred_activity_observations=len(targets),
        observations_with_Tm_SD=int(targets.Tm_std_applied.sum()), observations_with_Hfus_SD=int(targets.Hfus_std_applied.sum()),
        observations_with_either_SD=int(targets.property_uncertainty_assigned.sum()),
        eligible_current_Hfus_compounds=int(attached.loc[attached.Hfus_std_applied,'component_name'].nunique()),
        eligible_current_Tm_compounds=int(attached.loc[attached.Tm_std_applied,'component_name'].nunique()),
        eligibility='At least 2 distinct numeric literature records and source strings, recorded SD, positive Hfus spread, selected literature mean matches catalog. Generic Value Uncertainty is not treated as SD.',
        units='Tm and T: K; Hfus and Hfus SD: J/mol; mole fraction x_i of named solid; ln_gamma variances dimensionless squared.',
        interpretation='Between-source descriptive sample SD, not measurement noise or standard error; not divided by sqrt(n). Source-derived enthalpy estimates retain their recorded provenance.',
        independence='No joint Tm-Hfus covariance is supplied. Independent Tm/Hfus inputs are assumed; different compounds independent. One draw per property/compound is shared across all its mixtures and targets.',
        distribution='Positive lognormal inputs matched to arithmetic means and SDs. Tm seed 20261130 retained; independent Hfus seed 20261201. Shape is an assumption, not supplied by literature.',
        target_variance='Exact ln_gamma moments under stated input laws, orthogonal Tm/Hfus/interaction contributions, and first-order propagation stored separately. Gamma variance is first-order only; 95% gamma intervals are sampled percentiles, not Gaussian intervals.',
        covariance='NPZ rows indexed by covariance_row_index.csv. Different supported compounds have zero covariance under independence. Any pair involving a wholly unsupported target is NaN (unassigned), not a claim of zero total uncertainty.',
        fixed_inputs='No mixture SLE-temperature, composition, processing or fusion-heat-capacity uncertainty. Existing central observations unchanged; virtual gamma=1 labels stay zero.',
        gp='Exact conditional-mean response at fixed retained kernel/noise parameters, scalers and anchor locations. No refit, acquisition, tuning or holdout selection. GP latent uncertainty stored separately; conditional marginal variance is GP latent variance plus propagated property variance.',
        phase='Same draws used in inferred GP targets and pure-solid constant-Hfus SLE equation. Retained central curves and Code 11 references stay unchanged. Root coverage, multiplicity and extended-domain reconstruction differences reported; resolved-draw envelopes exclude GP function samples.',
        missing='Unsupported properties held fixed only in this sensitivity calculation; their true uncertainty is not asserted zero.',
        no_tests='No test suite added or run; requested scientific propagation executed.')
    dump(root/'run_manifest.json',manifest)
    payloads=[(root,p,m,attached,sampled_tm,sampled_h,args.samples) for p in (1,2) for m in ('identity','descriptor')]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for future in as_completed([executor.submit(run_case,payload) for payload in payloads]):
            print('CASE COMPLETED',future.result(),flush=True)
    summaries=pd.concat([pd.read_csv(root/('points_'+str(p))/m/'phase_uncertainty_summary.csv') for p in (1,2) for m in ('identity','descriptor')],ignore_index=True)
    summaries.to_csv(root/'phase_uncertainty_summary.csv',index=False)
    after=tm.source_hashes()
    dump(root/'source_preservation.json',dict(before=before,after=after,workbooks_unchanged=before==after))
    hashes=[]
    for relative in SNAPSHOT:
        target=root/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target)
        hashes.append(dict(file=relative,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    pd.DataFrame(hashes).to_csv(root/'source_snapshot/source_hashes.csv',index=False)
    links=[(str(p)+' point(s), '+m,'points_'+str(p)+'/'+m+'/index.html') for p in (1,2) for m in ('identity','descriptor')]
    links += [('Inferred activity coefficients: all uncertainty contributions','inferred_activity_coefficients_with_property_uncertainty.csv'),
        ('Fusion-enthalpy eligibility and sources','fusion_enthalpy_SD_eligibility.csv'),
        ('Melting-point eligibility and sources','melting_point_SD_eligibility.csv'),
        ('Selected pure properties','selected_properties_with_pure_property_SD.csv'),
        ('Correlated ln(gamma) covariance','ln_gamma_property_covariance.npz'),('Covariance row index','covariance_row_index.csv'),
        ('Shared property draws','shared_property_draws.csv'),('Phase uncertainty summary','phase_uncertainty_summary.csv'),
        ('Assumptions and provenance','run_manifest.json'),('Source preservation','source_preservation.json'),
        ('Method documentation','source_snapshot/models/PURE_PROPERTY_STD.md')]
    write_index(root/'index.html','Joint pure melting-point and fusion-enthalpy spread',
        'Pure-property source spread only: mixture SLE temperatures and compositions stay fixed. Central activity targets, retained GPs and Code 11 remain unchanged. Tm and Hfus contributions are reported separately and together; compound-wise errors are correlated across partners.',
        links,'<p>Some two-point cases have multiple SLE roots. Nearest-root continuation is used; consult each case gallery and the phase summary. Resolved-root coverage does not establish a unique physical branch.</p>'+
        eligible_h[['component_name','literature_mean_Hfus_J_per_mol','Hfus_std_J_per_mol','n_distinct_literature_records']].to_html(index=False))
    dump(root/'COMPLETED.json',dict(cases=4,mixtures_per_case=len(systems),source_workbooks_unchanged=before==after))
    print('COMPLETED',root,flush=True)


if __name__=='__main__':
    main()
