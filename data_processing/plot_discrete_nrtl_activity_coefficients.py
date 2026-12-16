"""Discrete gamma(x) at observed T: two fitted NRTL laws and direct SLE inversion."""
import argparse,json,hashlib,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_processing.refit_nrtl_without_minima import setup
from data_processing.run_partner_sharing_study import slug,write_index,dump
from data_processing.run_component_expert_study import prepare
from models.uncertain_nrtl_sle import log_gamma_own,R
CASES=[('01_constant_tau','constant_tau','NRTL: constant tau'),('02_constant_energy','energy_over_RT','NRTL: constant energy')]
SOURCE=ROOT/'data/output/20261202/nrtl_without_minimum'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def statistics(values):
    values=np.asarray(values);finite=np.isfinite(values)&(values>0)
    if not finite.any():return dict(gamma_median=np.nan,gamma_lower_95=np.nan,gamma_upper_95=np.nan,finite_draw_fraction=0.)
    low,med,high=np.quantile(values[finite],[.025,.5,.975])
    return dict(gamma_median=float(med),gamma_lower_95=float(low),gamma_upper_95=float(high),finite_draw_fraction=float(finite.mean()))
def main():
    global SOURCE
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--fit-root',type=Path,default=SOURCE);parser.add_argument('--extra-mixture-sd',type=float,default=2.);parser.add_argument('--pure-policy',choices=['legacy','source_only'],default='legacy');args=parser.parse_args()
    SOURCE=args.fit_root.resolve()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    ctx,props,_,omitted=setup('constant_tau',args.extra_mixture_sd,args.pure_policy)
    assignments,assigned,_=prepare(ctx)
    models={};hashes={}
    for name,law,label in CASES:
        _,_,m,_=setup(law,args.extra_mixture_sd,args.pure_policy);path=SOURCE/name/'nrtl_posterior.npz';state=np.load(path)
        if not np.array_equal(state['initial'],m.initial):raise ValueError('Fit layout differs from current input contract')
        m.map=state['map'];m.covariance=state['covariance'];m.fit_record=json.loads((SOURCE/name/'fit.json').read_text())
        m.sample();models[law]=m;hashes[str(path.relative_to(ROOT))]=digest(path)
    systems=set(models['constant_tau'].systems)
    frame=assigned[assigned.system.isin(systems)].copy()
    omittedkeys=set(zip(omitted.system,omitted.source_row))
    frame=frame[[(r.system,int(r.source_row)) not in omittedkeys for r in frame.itertuples(index=False)]]
    inp=out/'inputs';inp.mkdir(exist_ok=True)
    frame.to_csv(inp/'branch_assigned_observations.csv',index=False)
    assignments[assignments.mixture.isin(systems)&assignments.branch_component_index.isna()].to_csv(inp/'unassigned_observations_without_direct_gamma.csv',index=False)
    pd.DataFrame(props.values()).to_csv(inp/'direct_source_pure_properties.csv',index=False)
    rng=np.random.default_rng(20261202);draws={};drawrows=[]
    for key in sorted(props):
        p=props[key];draws[key]={}
        for field,sdcol in [('Tm_K','Tm_std_K'),('Hfus_J_per_mol','Hfus_std_J_per_mol')]:
            mean=float(p[field]);sd=p[sdcol]
            if sd is None or not np.isfinite(sd) or sd<=0:values=np.full(4096,mean)
            else:
                scale=np.sqrt(np.log1p((sd/mean)**2))
                z=rng.normal(size=2048);z=np.r_[z,-z]
                values=np.exp(np.log(mean)-.5*scale**2+scale*z)
            draws[key][field]=values
            drawrows.extend(dict(primary_key=key,compound=p['component_name'],property=field,draw=i,value=float(v)) for i,v in enumerate(values))
    pd.DataFrame(drawrows).to_csv(inp/'shared_source_property_draws.csv',index=False)
    rows=[];samples={}
    for row in frame.itertuples(index=False):
        common=dict(system=row.system,source_row=int(row.source_row),component_index=int(row.component_index),
            compound=row.solid_name,partner=row.partner_name,x1=float(row.x1),own_x=float(row.x_i),observed_T_K=float(row.T_K),
            solid_assignment=row.branch_status,excluded_minimum=False)
        p=props[row.primary_key];dd=draws[row.primary_key];t=float(row.T_K);x=float(row.x_i)
        # Same measured T for all methods; only pure-property distributions enter direct bars.
        lng=-np.log(x)-dd['Hfus_J_per_mol']/R*(1/t-1/dd['Tm_K'])
        direct=np.exp(lng)
        central=float(np.exp(-np.log(x)-p['Hfus_J_per_mol']/R*(1/t-1/p['Tm_K'])))
        record=dict(common,method='Direct SLE',gamma_at_central_values=central,
            uncertainty='Supplied pure Tm/Hfus spreads only; observed T and x fixed',
            pure_Hfus_contains_SLE_estimate=p['Hfus_contains_explicit_SLE_estimate'],
            Tm_source_SD_available=p['Tm_std_K'] is not None,Hfus_source_SD_available=p['Hfus_std_J_per_mol'] is not None,**statistics(direct))
        rows.append(record);samples[(row.system,int(row.component_index),int(row.source_row),'Direct SLE')]=direct
        for name,law,label in CASES:
            m=models[law];j=m.system_ids[row.system];c=int(row.component_index)
            z=m.draw_cache['parameters'];a=z[:,2*j+c];b=z[:,2*j+1-c]
            gamma=np.exp(log_gamma_own(x,t,a,b,m.alpha,law))
            central=float(np.exp(log_gamma_own(x,t,m.map[2*j+c],m.map[2*j+1-c],m.alpha,law)))
            rows.append(dict(common,method=label,gamma_at_central_values=central,
                uncertainty='Fitted joint local parameter Gaussian; fixed observed T and x; fit includes mixture noise and pure-property inference',**statistics(gamma)))
            samples[(row.system,c,int(row.source_row),label)]=gamma
    data=pd.DataFrame(rows);data.to_csv(out/'activity_coefficients_at_observed_T.csv',index=False)
    # NRTL can be evaluated at unknown-solid minima, but direct SLE inversion cannot assign a branch.
    unknown=[]
    for row in omitted.itertuples(index=False):
        for c in [0,1]:
            x=row.x1 if c==0 else 1-row.x1
            for name,law,label in CASES:
                m=models[law];j=m.system_ids[row.system];z=m.draw_cache['parameters']
                g=np.exp(log_gamma_own(x,row.T_K,z[:,2*j+c],z[:,2*j+1-c],m.alpha,law))
                unknown.append(dict(system=row.system,source_row=row.source_row,component_index=c,own_x=x,observed_T_K=row.T_K,
                    method=label,interpretation='NRTL-only evaluation at excluded minimum; no solid identity assigned and no direct gamma',**statistics(g)))
    pd.DataFrame(unknown).to_csv(out/'excluded_minima_NRTL_only_evaluations.csv',index=False)
    gallery=out/'plots';gallery.mkdir(exist_ok=True);links=[];viewflags=[]
    methods=['Direct SLE','NRTL: constant tau','NRTL: constant energy'];colors=['black','tab:orange','tab:blue'];markers=['o','s','^']
    for system,g in data.groupby('system',sort=True):
        for logscale in [False,True]:
            fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
            for c,ax in enumerate(axes):
                part=g[g.component_index.eq(c)]
                for method,color,marker in zip(methods,colors,markers):
                    a=part[part.method.eq(method)].sort_values('own_x')
                    med=a.gamma_median.to_numpy();low=a.gamma_lower_95.to_numpy();high=a.gamma_upper_95.to_numpy()
                    ax.errorbar(a.own_x,med,yerr=np.stack([med-low,high-med]),fmt=marker,linestyle='none',
                        color=color,ecolor=color,alpha=.8,capsize=3,markersize=5,label=method,elinewidth=1)
                compound=ctx['metadata'][(system,c)]['solid_name']
                ax.set(title=compound+'-solid observations',xlabel='Own-component mole fraction',ylabel='Activity coefficient gamma (dimensionless)',xlim=(0,1))
                if logscale:ax.set_yscale('log')
                ax.grid(alpha=.2);ax.legend(fontsize=8)
                vals=part.gamma_upper_95.to_numpy();finite=vals[np.isfinite(vals)]
                viewflags.append(dict(system=system,component_index=c,scale='log' if logscale else 'linear',largest_upper_gamma_95=float(finite.max()) if len(finite) else np.nan))
            scale='log' if logscale else 'linear'
            fig.suptitle(system+'\nDiscrete evaluations at each observed x,T; markers = propagated medians; vertical bars = central 95% intervals.\nNRTL: fitted parameter uncertainty. Direct: source pure-property spread. No trendlines or GP fitting.',fontsize=11)
            image=slug(system)+'_gamma_'+scale+'.png';fig.savefig(gallery/image,dpi=140);plt.close(fig)
            links.append((system+' — '+scale+' gamma axis',image))
        # Preserve paired raw draws for each method and component; source draw is common across mixtures.
        for c in [0,1]:
            ids=sorted(g[g.component_index.eq(c)].source_row.unique())
            np.savez_compressed(gallery/(slug(system)+'_component'+str(c)+'_gamma_draws.npz'),
                source_rows=np.asarray(ids),direct_gamma=np.asarray([samples[(system,c,int(i),'Direct SLE')] for i in ids]),
                constant_tau_gamma=np.asarray([samples[(system,c,int(i),'NRTL: constant tau')] for i in ids]),
                constant_energy_gamma=np.asarray([samples[(system,c,int(i),'NRTL: constant energy')] for i in ids]))
        print('PLOTTED',system,flush=True)
    pd.DataFrame(viewflags).to_csv(out/'display_range_diagnostics.csv',index=False)
    write_index(gallery/'index.html','Discrete activity coefficients at observed temperatures',
        'Each component uses its own mole fraction and only its branch-assigned experimental observations. No lines or extrapolated points. Error bars are central 95% propagated intervals, not one standard deviation. Linear and logarithmic gamma axes expose broad ranges.',links)
    text='# Discrete activity coefficients at observed x,T\n\n'
    text+='Both saved minimum-excluded NRTL fits are evaluated directly at each original branch-assigned composition and measured mixture temperature. No model is refitted and no GP is fitted. Component panels use own-component mole fraction. All three methods use exactly the same 253 branch-assigned observations across the 30 fitted mixtures.\n\n'
    text+='Direct SLE inversion uses ln(gamma_i)=-ln(x_i)-Hfus_i/R*(1/Tobs-1/Tm_i), assuming equilibrium with the corresponding pure crystalline solid, a single liquid, and neglected heat-capacity correction. The values are thermodynamically inferred, not measured activities. The directly inferred value is not obtained by evaluating a GP or Code 11 fit.\n\n'
    text+='NRTL markers are medians of the 512 local joint parameter draws from the saved fit; bars are 2.5th/97.5th percentiles. The fit includes reported mixture scales plus assumed 2 K SD and pure-property uncertainty/inference. At fixed measured T the NRTL gamma formula directly depends on the correlated fitted interaction parameters. Pure-property uncertainty affects those parameters through joint fitting; pure properties must not be added again as independent noise. These clipped local Gaussian draws are approximate and can miss alternative modes. Draw clipping diagnostics are exported.\n\n'
    text+='Direct markers are medians from 4096 compound-shared positive lognormal source-property draws, retaining supplied Tm and Hfus mean/SD. Missing SD remains unassigned and conditionally fixed. Tm and Hfus are independent where no covariance is available. Temperature and composition are held at their observed values for the requested evaluation; no additional independent mixture-temperature noise is added to these bars. Thus direct and NRTL bars have different uncertainty budgets. Direct bars do not include NRTL model uncertainty or discrepancy; neither set is a calibrated experimental confidence interval.\n\n'
    text+='Direct SLE uses the supplied source pure-property values, while NRTL uses the previously fitted joint model. Some fusion compilations are SLE-derived and NRTL permits them to move without an independent measurement prior. A difference between direct and NRTL activities can therefore reflect changes to pure inputs as well as NRTL curve misfit. Source and fitted pure-property tables are included for this comparison. No observed-point gamma should be interpreted as ground truth from which a chemical partner effect has been established.\n\n'
    text+='The minimum observations have no assigned solid identity and were excluded from NRTL fitting. They are omitted from the three-way plots rather than assigning a fictitious direct gamma. NRTL-only evaluations at these excluded minima are saved separately without claiming a solid assignment. The legacy holdout and historically unmodeled mixture remain outside these local-fit plots. Linear plots preserve all finite error bars; logarithmic companion plots are supplied to inspect large ranges without dropping extreme intervals.\n\n'
    text+='[Gamma plots](plots/index.html) · [All values and intervals](activity_coefficients_at_observed_T.csv) · [NRTL-only minimum evaluations](excluded_minima_NRTL_only_evaluations.csv)\n'
    if args.extra_mixture_sd!=2.:
        text=text.replace('reported mixture scales plus assumed 2 K SD','reported mixture scales plus '+str(args.extra_mixture_sd)+' K additional assumed SD')
    if args.pure_policy=='source_only':
        text=text.replace('Some fusion compilations are SLE-derived and NRTL permits them to move without an independent measurement prior.','Some fusion compilations are SLE-derived; in this source-only run, only supplied spreads create uncertain pure variables. Other estimates remain fixed conditionally.')
    text+='\nActive NRTL fit policy: '+args.pure_policy+'; additional mixture SD: '+str(args.extra_mixture_sd)+' K. See the source-fit manifest for the complete likelihood configuration.\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    clip=[]
    for name,law,label in CASES:
        m=models[law];clip.append(dict(law=law,**{k:m.draw_cache[k] for k in ['clipping_fraction','samples_with_clipping']}))
        shutil.copy2(SOURCE/name/'fitted_pure_properties.csv',inp/(law+'_fitted_pure_properties.csv'))
    pd.DataFrame(clip).to_csv(out/'NRTL_draw_clipping_diagnostics.csv',index=False)
    if any(digest(ROOT/f)!=v for f,v in hashes.items()):raise ValueError('Saved NRTL state changed')
    dump(out/'run_manifest.json',dict(source_fit=str(SOURCE),source_fit_hashes=hashes,temperature='Observed temperature, fixed in all queries',
        direct_property_draws=4096,NRTL_joint_parameter_draws=512,uncertainty_interval='central 95%',markers='propagated medians',
        direct_formula='ln(gamma)=-ln(x)-Hfus/R*(1/Tobs-1/Tm)',direct_uses_source_pure_values=True,minimum_points_no_direct_assignment=True,
        no_GP_fitting=True,no_NRTL_refitting=True))
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True);shutil.copy2(Path(__file__),snap/Path(__file__).name)
    dump(out/'COMPLETED.json',dict(mixtures=len(systems),assigned_points=len(frame),plotted_rows=len(data),figures=len(links),excluded_minimum_observations=len(omitted)))
    write_index(out/'index.html','Discrete gamma comparisons at observed x,T','Two fitted NRTL laws and direct SLE inversion; points with vertical 95% intervals, no trendlines.',
        [('Gamma plot gallery','plots/index.html'),('Methods and interpretation','REPORT.md'),('Discrete activity coefficients','activity_coefficients_at_observed_T.csv'),('Uncertainty clipping diagnostics','NRTL_draw_clipping_diagnostics.csv')])
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
