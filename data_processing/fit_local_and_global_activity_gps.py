"""Local GP(x) and three global GP(x, ordered molecular pair) fits to ln(gamma)."""
import argparse,hashlib,json,sys,shutil,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.composition_pair_activity_gp import ActivityCompositionGP,molecular_fingerprints
from data_processing.plot_activity_across_partners import METHODS,legends,draw
from data_processing.run_partner_sharing_study import slug,dump
from data_processing.run_mixture_generalization_assessment import md_table
SOURCE=ROOT/'data/output/20261202/nrtl_discrete_activity_coefficients'
VIEWS=ROOT/'data/output/20261202/activity_coefficients_across_partners'
STAGES=['01_separate_gp_x','02_global_gp_ordered_pair']
DRAW_KEYS={'Direct SLE':'direct_gamma','NRTL: constant tau':'constant_tau_gamma','NRTL: constant energy':'constant_energy_gamma'}
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def curve_table(model,queries):
    mean,var=model.predict(queries);sd=np.sqrt(var)
    with np.errstate(over='ignore',under='ignore'):
        median=np.exp(mean);low=np.exp(mean-1.95996398454*sd);high=np.exp(mean+1.95996398454*sd)
    return pd.DataFrame(dict(own_x=queries[:,0],ln_gamma_mean=mean,ln_gamma_SD=sd,
        gamma_median=median,gamma_lower_95=low,gamma_upper_95=high,
        gamma_interval_finite=np.isfinite(median)&np.isfinite(low)&np.isfinite(high)&(low>0)))
def plot_curves(ax,pred,partners,styles,method=None):
    for partner in partners:
        for name,color in METHODS.items():
            if method is not None and name!=method:continue
            g=pred[pred.partner.eq(partner)&pred.method.eq(name)].sort_values('own_x')
            ok=g.gamma_interval_finite.to_numpy()
            ax.plot(g.own_x,g.gamma_median,c=color,lw=1.4,ls=styles[partner],alpha=.85)
            ax.fill_between(g.own_x,g.gamma_lower_95,g.gamma_upper_95,where=ok,color=color,alpha=.055 if method is None else .09)
def draw_activity_points(ax,frame,partners,markers,method=None,log=False):
    anchored='data_role' in frame and frame.data_role.eq('pure_activity_anchor').any()
    source=frame[frame.data_role.ne('pure_activity_anchor')] if 'data_role' in frame else frame
    draw(ax,source,partners,markers,method=method,log=log)
    if anchored:
        ax.scatter([1.],[1.],marker='*',s=105,c='crimson',edgecolors='white',linewidths=.6,zorder=20,clip_on=False)
def gp_legends(ax,partners,markers,counts,methods=True,anchors=False):
    legends(ax,partners,markers,counts,methods=methods)
    if anchors:
        ax.scatter([.025],[.025],marker='*',s=100,c='crimson',transform=ax.transAxes,clip_on=False)
        ax.text(.075,.025,'Pure anchor: x=1, gamma=1',transform=ax.transAxes,va='center',fontsize=8)
def plots(out,data,predictions,markers):
    gallery=out/'comparison_plots';gallery.mkdir(exist_ok=True);inventory=[]
    partnerorder=list(markers)
    anchored='data_role' in data and data.data_role.eq('pure_activity_anchor').any()
    stylelist=['solid','dashed','dotted','dashdot',(0,(6,2)),(0,(3,1,1,1,1,1)),(0,(1,1)),(0,(8,2,2,2)),(0,(5,1,1,1))]
    for compound,g in data.groupby('compound',sort=True):
        partners=sorted(g.partner.unique(),key=lambda v:partnerorder.index(v))
        counts=g[g.data_role.ne('pure_activity_anchor')][['partner','source_row']].drop_duplicates().groupby('partner').size().to_dict() if 'data_role' in g else g[['partner','source_row']].drop_duplicates().groupby('partner').size().to_dict()
        styles={p:stylelist[i%len(stylelist)] for i,p in enumerate(partners)}
        stem=slug(compound)
        for stage,title in [(STAGES[0],'Separate GP(x) for each method and ordered pair'),(STAGES[1],'One global ordered-pair GP per method')]:
            p=predictions[predictions.stage.eq(stage)&predictions.compound.eq(compound)]
            folder=out/stage/'plots';folder.mkdir(exist_ok=True)
            fig=plt.figure(figsize=(18,7.5),layout='constrained');grid=fig.add_gridspec(1,3,width_ratios=[1,1,.8])
            for j,log in enumerate([False,True]):
                ax=fig.add_subplot(grid[0,j]);draw_activity_points(ax,g,partners,markers,log=log);plot_curves(ax,p,partners,styles)
                ax.set_title('Linear gamma axis' if not log else 'Logarithmic gamma axis')
            gp_legends(fig.add_subplot(grid[0,2]),partners,markers,counts,anchors=anchored)
            fig.suptitle(compound+'\n'+title+'\nColor = inference method; shape = partner; curves fitted to ln(gamma), displayed as gamma.',fontsize=12)
            fig.supxlabel(('Point bars: original 95% intervals. Shading: conditional GP 95% latent intervals. Red star: theoretical pure anchor.\nCurves extend from the observed minimum x to x=1; no lower-x extrapolation. Temperature is not a GP input.' if anchored else 'Point bars: original 95% intervals. Shading: conditional GP 95% latent intervals. No pure anchors or shape constraints.\nCurves stop at each partner branch observed x range. Temperature is not a GP input; labels retain measured-T provenance.'),fontsize=9)
            filename=stem+'_gp_overlay.png';fig.savefig(folder/filename,dpi=140);plt.close(fig)
            inventory.append(dict(stage=stage,compound=compound,n_partners=len(partners),plot=stage+'/plots/'+filename))
        fig=plt.figure(figsize=(21,12),layout='constrained');grid=fig.add_gridspec(2,4,width_ratios=[1,1,1,.85])
        axlist=[]
        for row,stage in enumerate(STAGES):
            p=predictions[predictions.stage.eq(stage)&predictions.compound.eq(compound)]
            for col,method in enumerate(METHODS):
                ax=fig.add_subplot(grid[row,col]);draw_activity_points(ax,g,partners,markers,method=method,log=True);plot_curves(ax,p,partners,styles,method=method)
                ax.set_title(('Separate GP(x)' if row==0 else 'Global ordered-pair GP')+'\n'+method,color=METHODS[method]);axlist.append(ax)
        bottom=min(a.get_ylim()[0] for a in axlist);top=max(a.get_ylim()[1] for a in axlist)
        if np.isfinite(bottom) and np.isfinite(top) and bottom>0:
            for a in axlist:a.set_ylim(bottom,top)
        gp_legends(fig.add_subplot(grid[:,3]),partners,markers,counts,methods=False,anchors=anchored)
        fig.suptitle(compound+' — separate composition GPs versus global mixture-pair GPs\nAll panels share a log-gamma range; colors identify methods and marker shapes identify partners.',fontsize=13)
        fig.supxlabel('Same points and uncertainties in both stages. Curves: exp(GP ln-gamma mean). Bands: conditional latent GP 95% intervals.\nThis is descriptive fitting of inferred labels; it is not a held-out mixture prediction assessment.',fontsize=9)
        fig.savefig(gallery/(stem+'_local_vs_global.png'),dpi=140);plt.close(fig)
        print('PLOTTED',compound,flush=True)
    inventory=pd.DataFrame(inventory);inventory.to_csv(out/'plot_inventory.csv',index=False)
    for stage in STAGES:
        rows=inventory[inventory.stage.eq(stage)]
        page='<html><head><meta charset="utf-8"></head><body><h1>'+stage+'</h1><ul>'
        for row in rows.itertuples(index=False):page+='<li><a href="plots/'+Path(row.plot).name+'">'+html.escape(row.compound)+' ('+str(row.n_partners)+' partners)</a></li>'
        (out/stage/'index.html').write_text(page+'</ul></body></html>',encoding='utf-8')
def main():
    global SOURCE
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--pure-anchors',action='store_true');parser.add_argument('--source',type=Path,default=SOURCE);args=parser.parse_args()
    SOURCE=args.source.resolve()
    torch.set_num_threads(1);out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source=SOURCE/'activity_coefficients_at_observed_T.csv';sourcehash=hashfile(source)
    data=pd.read_csv(source)
    assigned=pd.read_csv(SOURCE/'inputs/branch_assigned_observations.csv')
    data=data.merge(assigned[['system','source_row','component_index','primary_key','partner_key']],
        on=['system','source_row','component_index'],how='left',validate='many_to_one')
    if data[['primary_key','partner_key']].isna().any().any():raise ValueError('Missing molecular identities')
    data['data_role']='inferred_activity'
    original_method_rows=len(data)
    if args.pure_anchors:
        anchors=[]
        for j,((system,c,method),g) in enumerate(data.groupby(['system','component_index','method'],sort=True)):
            record=g.iloc[0].to_dict()
            record.update(source_row=-j-1,x1=1. if c==0 else 0.,own_x=1.,observed_T_K=np.nan,
                solid_assignment='thermodynamic pure-component activity identity',
                excluded_minimum=False,gamma_at_central_values=1.,gamma_median=1.,gamma_lower_95=1.,gamma_upper_95=1.,
                uncertainty='Virtual deterministic pure-limit activity anchor; numerical GP jitter only',
                finite_draw_fraction=1.,data_role='pure_activity_anchor')
            anchors.append(record)
        data=pd.concat([data,pd.DataFrame(anchors)],ignore_index=True)
    keys=sorted(set(data.primary_key)|set(data.partner_key));keyids={key:i for i,key in enumerate(keys)}
    features=molecular_fingerprints(keys)
    inp=out/'inputs';inp.mkdir(exist_ok=True)
    data[data.data_role.eq('inferred_activity')].to_csv(inp/'source_activity_points.csv',index=False)
    data[data.data_role.eq('pure_activity_anchor')].to_csv(inp/'pure_activity_anchors.csv',index=False)
    data.to_csv(inp/'gp_training_points_with_roles.csv',index=False)
    molecular_names=dict(zip(data.primary_key,data.compound));molecular_names.update(dict(zip(data.partner_key,data.partner)))
    pd.DataFrame([dict(index=i,canonical_smiles=key,compound=molecular_names[key]) for i,key in enumerate(keys)]).to_csv(inp/'compound_identity_map.csv',index=False)
    np.savez_compressed(inp/'normalized_molecular_fingerprints.npz',smiles=np.array(keys),features=features)
    collisions=[dict(compound_a=molecular_names[keys[a]],compound_b=molecular_names[keys[b]]) for a in range(len(keys)) for b in range(a) if np.array_equal(features[a],features[b])]
    pd.DataFrame(collisions,columns=['compound_a','compound_b']).to_csv(inp/'fingerprint_collisions.csv',index=False)
    markerframe=pd.read_csv(VIEWS/'partner_marker_key.csv');markers=dict(zip(markerframe.partner,markerframe.marker))
    markerframe.to_csv(inp/'partner_marker_key.csv',index=False)
    predictions=[];fits=[];noiseinfo=[]
    for method,drawkey in DRAW_KEYS.items():
        frame=data[data.method.eq(method)].sort_values(['system','component_index','source_row']).reset_index(drop=True)
        x=np.column_stack([frame.own_x,frame.primary_key.map(keyids),frame.partner_key.map(keyids)])
        y=np.log(frame.gamma_median.to_numpy())
        samples=[]
        for row in frame.itertuples(index=False):
            if row.data_role=='pure_activity_anchor':
                samples.append(None);continue
            path=SOURCE/'plots'/(slug(row.system)+'_component'+str(row.component_index)+'_gamma_draws.npz')
            with np.load(path) as state:
                ids=state['source_rows'].tolist();v=state[drawkey][ids.index(row.source_row)]
            if not (np.isfinite(v)&(v>0)).all():raise ValueError('Invalid uncertainty draw')
            samples.append(np.log(v))
        n_draws=len(next(v for v in samples if v is not None))
        samples=np.asarray([np.zeros(n_draws) if v is None else v for v in samples]);noise=np.cov(samples,ddof=1)
        if method=='Direct SLE':
            same=frame.primary_key.to_numpy()[:,None]==frame.primary_key.to_numpy()[None,:]
            noise=np.where(same,noise,0.)
        noise=(noise+noise.T)/2
        np.save(inp/(slug(method)+'_label_covariance_ln_gamma.npy'),noise)
        frame[['system','component_index','source_row','compound','partner','own_x','data_role']].to_csv(inp/(slug(method)+'_covariance_row_order.csv'),index=False)
        noiseinfo.append(dict(method=method,n_points=len(frame),n_draws=samples.shape[1],minimum_eigenvalue=float(np.linalg.eigvalsh(noise).min()),
            interpretation='Shared pure-compound covariance; independent primary compounds' if method=='Direct SLE' else 'Full joint NRTL-derived label covariance across components and mixtures'))
        for stage in STAGES:(out/stage/'models').mkdir(parents=True,exist_ok=True)
        for (system,c),g in frame.groupby(['system','component_index'],sort=True):
            ids=g.index.to_numpy();observed_ids=g[g.data_role.eq('inferred_activity')].index.to_numpy();model=ActivityCompositionGP(x[ids],y[ids],noise[np.ix_(ids,ids)],features,False).fit()
            name=slug(system)+'_component'+str(c)+'_'+slug(method)
            record=dict(model.record,method=method,system=system,component_index=int(c),compound=g.compound.iloc[0],partner=g.partner.iloc[0])
            dump(out/STAGES[0]/'models'/(name+'.json'),record)
            fits.append(dict(stage=STAGES[0],method=method,system=system,component_index=int(c),
                n_points=len(g),in_sample_RMSE_ln_gamma=float(np.sqrt(np.mean((model.predict(x[observed_ids])[0]-y[observed_ids])**2))),
                kernel_variance=model.record['variance'],length_x=model.record['length_x'],any_optimizer_success=any(v['success'] for v in model.record['attempts'])))
            q=np.column_stack([np.linspace(g.own_x.min(),g.own_x.max(),121),np.full(121,keyids[g.primary_key.iloc[0]]),np.full(121,keyids[g.partner_key.iloc[0]])])
            table=curve_table(model,q);table=table.assign(stage=STAGES[0],method=method,system=system,component_index=c,compound=g.compound.iloc[0],partner=g.partner.iloc[0])
            predictions.append(table)
        print('FITTED separate GP(x)',method,flush=True)
        globalmodel=ActivityCompositionGP(x,y,noise,features,True).fit()
        dump(out/STAGES[1]/'models'/(slug(method)+'.json'),dict(globalmodel.record,method=method,
            input_order=['own_x','target_compound_fingerprint','partner_compound_fingerprint'],training_compounds=keys))
        np.savez_compressed(out/STAGES[1]/'models'/(slug(method)+'_training_state.npz'),x=x,y=y,noise=noise,theta=globalmodel.theta)
        for (system,c),g in frame.groupby(['system','component_index'],sort=True):
            ids=g.index.to_numpy();observed_ids=g[g.data_role.eq('inferred_activity')].index.to_numpy()
            fits.append(dict(stage=STAGES[1],method=method,system=system,component_index=int(c),n_points=len(g),
                in_sample_RMSE_ln_gamma=float(np.sqrt(np.mean((globalmodel.predict(x[observed_ids])[0]-y[observed_ids])**2))),
                kernel_variance=globalmodel.record['variance'],length_x=globalmodel.record['length_x'],
                any_optimizer_success=any(v['success'] for v in globalmodel.record['attempts'])))
            q=np.column_stack([np.linspace(g.own_x.min(),g.own_x.max(),121),np.full(121,keyids[g.primary_key.iloc[0]]),np.full(121,keyids[g.partner_key.iloc[0]])])
            table=curve_table(globalmodel,q);predictions.append(table.assign(stage=STAGES[1],method=method,system=system,component_index=c,compound=g.compound.iloc[0],partner=g.partner.iloc[0]))
        print('FITTED one global GP',method,globalmodel.record,flush=True)
    predictions=pd.concat(predictions,ignore_index=True);fitdata=pd.DataFrame(fits)
    fitdata.to_csv(out/'in_sample_fit_diagnostics.csv',index=False);predictions.to_csv(out/'all_gp_curves.csv',index=False)
    pd.DataFrame(noiseinfo).to_csv(inp/'label_covariance_diagnostics.csv',index=False)
    for stage in STAGES:
        predictions[predictions.stage.eq(stage)].to_csv(out/stage/'gp_curves.csv',index=False)
        data.to_csv(out/stage/'activity_points.csv',index=False)
    plots(out,data,predictions,markers)
    summary=fitdata.groupby(['stage','method']).agg(branch_fits=('system','size'),mean_branch_RMSE_ln_gamma=('in_sample_RMSE_ln_gamma','mean'),maximum_branch_RMSE_ln_gamma=('in_sample_RMSE_ln_gamma','max'),branches_with_optimizer_success=('any_optimizer_success','sum')).reset_index()
    summary.to_csv(out/'fit_summary.csv',index=False)
    if args.pure_anchors:
        endpoints=predictions[np.isclose(predictions.own_x,1.,atol=1e-12,rtol=0)].copy()
        endpoints['absolute_gamma_error_from_one']=np.abs(endpoints.gamma_median-1.)
        endpoints.to_csv(out/'pure_anchor_endpoint_predictions.csv',index=False)
    text='# Composition-only activity GPs: separate fits and global ordered-pair models\n\n'
    text+='## Requested comparison\n\nStage 1 fits one independent GP(x) per inference method, target compound and partner: 180 branch/method models. Stage 2 fits exactly ONE global GP per inference method: three models covering every primary compound and mixture. The input is own-component mole fraction plus an ordered target/partner molecular encoding. There are no compound-specific model instances or compound-specific kernel parameters in stage 2. Source inference methods remain separate as requested.\n\n'
    text+='Both stages fit log of the existing gamma medians and display exp(GP mean) with transformed conditional latent 95% intervals. The supplied point error bars are unchanged. The kernels use a Matern-5/2 composition covariance with a zero ln(gamma) prior mean. Composition length has a weak log-normal prior centered on .25 mole fraction, with bounds .03–2. Kernel variance has a weak log prior and is fitted. No pure anchors, monotonicity conditions, thermodynamic mean, or extra discrepancy noise is imposed in this basic comparison. Only each pair branch observed x interval is drawn; blank ranges are not predictions of missing branches.\n\n'
    text+='## Global encoding and covariance\n\nBoth full canonical salt/compound structures are encoded using 1024-bin radius-2 Morgan count fingerprints with chirality, each L2-normalized. All disconnected ionic fragments are retained. The global kernel multiplies the composition kernel by separate RBF kernels for target and partner fingerprints, with two globally fitted chemical lengths (.1–5). Role ordering identifies which activity is predicted and makes the representation independent of workbook component order. Features use no target-driven selection. Fingerprints and any collisions are exported. The global model is an initial explicit chemical encoding choice, not a claim of a novel representation.\n\n'
    text+='The saved joint gamma draws are transformed to ln(gamma) to estimate full Gaussian label covariance. Local fits use the relevant submatrix. Global NRTL fits retain correlations across components and mixtures from the same upstream parameter draws. Direct labels retain shared Tm/Hfus covariance across all partners of a primary compound; different compounds remain independent under the supplied-source assumption. Thus repeated points are not treated as independent copies of the same uncertain pure input. A 1e-8 diagonal numerical variance stabilizes matrix solves; it is not an asserted experimental SD. Missing source uncertainty remains conditional as before.\n\n'
    text+='This is modular Gaussian treatment of inferred labels, not independent experimental gamma data or an exact Bayesian reanalysis of the original SLE observations. Existing NRTL clipping and identifiability limitations propagate into the label covariance. GP bands condition on fitted kernel parameters; hyperparameter uncertainty and structural discrepancy are not included. NRTL and direct uncertainty budgets still differ. Bands are conditional GP intervals, not validated physical-activity confidence intervals.\n\n'
    text+='## Interpretation and scope\n\nTemperature is omitted from both GPs, but the target points retain their original measured-temperature dependence. These are fits to observed liquidus paths, not full isothermal gamma(x,T) surfaces. The GP does not impose Gibbs-Duhem consistency between activities. Some branches have only two points. Wide uncertainty can make posterior curves depart from source medians; zero reported source SD leads to near interpolation under the conditional assumptions.\n\n'
    text+='All 30 locally modeled mixtures and 253 assigned observations are included, as in the immediately preceding descriptive gamma plots. Previously excluded unassigned minima, the legacy unfitted system and the historical unmodeled source mixture remain excluded. No NRTL fit, pure-property source, raw observation or frozen transfer benchmark is altered. These in-sample diagnostics are not held-out generalization scores and are not used to select a final paper model. A new transfer evaluation would require an explicit agreed protocol.\n\n'
    text+=md_table(summary)+'\n\n[Stage 1: separate GP(x) plots](01_separate_gp_x/index.html) · [Stage 2: global GP plots](02_global_gp_ordered_pair/index.html) · [Complete curves](all_gp_curves.csv)\n'
    if args.pure_anchors:
        text=text.replace('No pure anchors, monotonicity conditions, thermodynamic mean, or extra discrepancy noise is imposed in this basic comparison. Only each pair branch observed x interval is drawn; blank ranges are not predictions of missing branches.',
            'One virtual gamma=1 observation at own x=1 is included for every ordered compound pair and method, with ln(gamma)=0 and zero observation variance. Only the same 1e-8 numerical variance jitter remains. No monotonicity, thermodynamic mean or extra discrepancy noise is introduced. Curves extend from the lowest observed x to the theoretical anchor at x=1; they do not extend below the observed range.')
        text+='\n## Pure-component activity anchors\n\nThere are 180 virtual anchor rows (60 ordered compound pairs times three methods), added separately from the 759 inferred activity labels. Each local GP receives one anchor; each global GP receives 60. Anchors are thermodynamic identities, not experimental data, and have no assigned observed temperature. The red star is drawn at x=1, gamma=1; when multiple partner anchors coincide, one symbol represents the overlaid identities. Point covariance, molecular encoding, kernel family and priors are otherwise unchanged from the unanchored run. No pure-property or NRTL model is refitted.\n\nThe existing numerical jitter makes these near-exact GP observations, not a symbolic hard boundary constraint. Endpoint deviations and intervals are exported. Anchors cover the current ordered pairs; the unconstrained kernel does not guarantee the pure limit for an entirely unseen chemical pair. No other thermodynamic consistency is implied. In-sample fit errors exclude anchor rows.\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    compounds=sorted(data.compound.unique());page='<!doctype html><html><head><meta charset="utf-8"><title>Activity GP comparison</title><style>body{font:16px sans-serif;max-width:1400px;margin:2rem auto}td,th{padding:.6rem;text-align:left;border-bottom:1px solid #ddd}</style></head><body><h1>Composition GPs: separate versus global mixture models</h1><p>Stage 1: one GP(x) per method and ordered compound pair. Stage 2: one global GP per method, with x and both molecular structures. Original points retain method colors and partner shapes. Pure-limit anchors, when enabled, are shown as red stars.</p><p><a href="REPORT.md">Methods and assumptions</a> | <a href="fit_summary.csv">Descriptive fit summary</a></p><table><tr><th>Compound</th><th>Separate GP(x)</th><th>Global pair GP</th><th>Direct comparison</th></tr>'
    for compound in compounds:
        stem=slug(compound);page+='<tr><td>'+html.escape(compound)+'</td><td><a href="01_separate_gp_x/plots/'+stem+'_gp_overlay.png">Plots</a></td><td><a href="02_global_gp_ordered_pair/plots/'+stem+'_gp_overlay.png">Plots</a></td><td><a href="comparison_plots/'+stem+'_local_vs_global.png">Side by side</a></td></tr>'
    (out/'index.html').write_text(page+'</table></body></html>',encoding='utf-8')
    if hashfile(source)!=sourcehash:raise ValueError('Source labels changed')
    dump(out/'run_manifest.json',dict(source=str(source),source_sha256=sourcehash,stages=STAGES,global_models_per_method=1,
        fingerprint='Morgan radius2 1024 count bins chirality; L2 norm; disconnected salt fragments retained',temperature_input=False,pure_activity_anchors=bool(args.pure_anchors),virtual_anchor_rows=len(data)-original_method_rows,
        fit_scope='Descriptive fit of all existing local activity observations, no held-out assessment',
        jitter_variance_ln_gamma=1e-8,label_uncertainty='Empirical full covariance from joint upstream draws'))
    snap=out/'source_snapshot'
    for f in ['models/composition_pair_activity_gp.py','data_processing/fit_local_and_global_activity_gps.py']:
        p=snap/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,p)
    dump(out/'COMPLETED.json',dict(local_GPs=180,global_GPs=3,compounds=len(compounds),assigned_points=253,method_point_rows=original_method_rows,virtual_anchor_rows=len(data)-original_method_rows,training_rows_with_anchors=len(data),
        phase_overlay_figures=len(list(out.glob('0*/plots/*.png'))),comparison_figures=len(list((out/'comparison_plots').glob('*.png'))),
        nonfinite_gamma_intervals=int((~predictions.gamma_interval_finite).sum()),source_activity_points_unchanged=True))
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
