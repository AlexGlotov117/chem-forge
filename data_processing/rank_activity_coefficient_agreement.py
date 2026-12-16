"""Descriptive agreement/precision ranking of three inferred gamma estimates."""
import argparse,json,hashlib,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_processing.run_partner_sharing_study import slug,write_index,dump
from data_processing.run_mixture_generalization_assessment import md_table
SOURCE=ROOT/'data/output/20261202/nrtl_discrete_activity_coefficients'
METHODS=['Direct SLE','NRTL: constant tau','NRTL: constant energy']
PAIRS=[(0,1),(0,2),(1,2)]
def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))
def main():
    global SOURCE
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--source',type=Path,default=SOURCE)
    args=parser.parse_args();SOURCE=args.source.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(SOURCE/'activity_coefficients_at_observed_T.csv')
    sourcehash=hashlib.sha256((SOURCE/'activity_coefficients_at_observed_T.csv').read_bytes()).hexdigest()
    quantiles=np.linspace(.01,.99,99);point=[];components=[]
    for (system,c),frame in data.groupby(['system','component_index'],sort=True):
        saved=np.load(SOURCE/'plots'/(slug(system)+'_component'+str(c)+'_gamma_draws.npz'))
        raw=[saved[k] for k in ['direct_gamma','constant_tau_gamma','constant_energy_gamma']]
        ids=saved['source_rows'].tolist();component_rows=[]
        for source_row,g in frame.groupby('source_row',sort=True):
            g=g.set_index('method').loc[METHODS];idx=ids.index(source_row)
            arrays=[v[idx] for v in raw]
            if any((~np.isfinite(v)|(v<=0)).any() for v in arrays):raise ValueError('Nonpositive/nonfinite draws require an explicit missing-data policy')
            q=np.asarray([np.quantile(np.log(v),quantiles) for v in arrays])
            med=np.log(g.gamma_median.to_numpy());low=np.log(g.gamma_lower_95.to_numpy());high=np.log(g.gamma_upper_95.to_numpy())
            record=dict(system=system,component_index=int(c),compound=g.compound.iloc[0],source_row=int(source_row),own_x=float(g.own_x.iloc[0]),observed_T_K=float(g.observed_T_K.iloc[0]),
                center_MSE_log=float(np.mean([(med[a]-med[b])**2 for a,b in PAIRS])),
                distribution_MSE_log=float(np.mean([np.mean((q[a]-q[b])**2) for a,b in PAIRS])),
                NRTL_center_MSE_log=float((med[1]-med[2])**2),
                direct_NRTL_center_MSE_log=float(np.mean([(med[0]-med[k])**2 for k in [1,2]])),
                all_three_95_intervals_overlap=bool(max(low)<=min(high)),
                NRTL_95_intervals_overlap=bool(max(low[1:])<=min(high[1:])),
                direct_both_pure_SDs_missing=bool(str(g.Tm_source_SD_available.iloc[0]).lower()!='true' and str(g.Hfus_source_SD_available.iloc[0]).lower()!='true'),
                direct_fusion_contains_SLE_estimate=bool(str(g.pure_Hfus_contains_SLE_estimate.iloc[0]).lower()=='true'))
            for k,short in enumerate(['direct','tau','energy']):
                record[short+'_log95_span_squared']=float((high[k]-low[k])**2)
                record[short+'_log95_span']=float(high[k]-low[k])
            point.append(record);component_rows.append(record)
        a=pd.DataFrame(component_rows)
        record=dict(system=system,component_index=int(c),compound=frame.compound.iloc[0],n_points=len(a))
        for name in ['center_MSE_log','distribution_MSE_log','NRTL_center_MSE_log','direct_NRTL_center_MSE_log',
            'all_three_95_intervals_overlap','NRTL_95_intervals_overlap','direct_both_pure_SDs_missing','direct_fusion_contains_SLE_estimate',
            'direct_log95_span_squared','tau_log95_span_squared','energy_log95_span_squared']:
            record[name]=float(a[name].mean())
        components.append(record)
    pts=pd.DataFrame(point);branch=pd.DataFrame(components);rank=[]
    for system,g in branch.groupby('system',sort=True):
        if len(g)!=2:raise ValueError('Expected both component branches')
        center=float(np.sqrt(g.center_MSE_log.mean()));dist=float(np.sqrt(g.distribution_MSE_log.mean()))
        widths={short:float(np.sqrt(g[short+'_log95_span_squared'].mean())) for short in ['direct','tau','energy']}
        worst=max(widths.values());half=worst/2.
        nr=float(np.sqrt(g.NRTL_center_MSE_log.mean()));dr=float(np.sqrt(g.direct_NRTL_center_MSE_log.mean()))
        if worst>np.log(10):category='Broad uncertainty'
        elif max(nr,dr)<=np.log(1.25) and worst<=np.log(3) and g.all_three_95_intervals_overlap.mean()>=.5:category='Three-way agreement including intervals'
        elif nr<=np.log(1.25) and dr>np.log(1.25):category='NRTL agrees; direct differs'
        elif max(nr,dr)<=np.log(1.25):category='Close centers; partial interval agreement'
        else:category='Mixed or weak agreement'
        record=dict(system=system,category=category,n_points=int(g.n_points.sum()),center_RMS_log=center,
            typical_pairwise_center_factor=float(np.exp(center)),distribution_RMS_log=dist,
            widest_RMS_log95_span=worst,widest_typical_95_span_factor=float(np.exp(worst)),
            NRTL_center_RMS_log=nr,NRTL_center_factor=float(np.exp(nr)),direct_NRTL_center_factor=float(np.exp(dr)),
            all_three_overlap_fraction=float(g.all_three_95_intervals_overlap.mean()),
            NRTL_overlap_fraction=float(g.NRTL_95_intervals_overlap.mean()),
            direct_both_pure_SDs_missing_fraction=float(g.direct_both_pure_SDs_missing.mean()),
            direct_fusion_SLE_estimate_fraction=float(g.direct_fusion_contains_SLE_estimate.mean()),
            balanced_score_log=float(np.sqrt(dist**2+half**2)),
            width_half_weight_score=float(np.sqrt(dist**2+(.5*half)**2)),
            width_double_weight_score=float(np.sqrt(dist**2+(2*half)**2)))
        record.update({short+'_typical_95_span_factor':float(np.exp(v)) for short,v in widths.items()})
        rank.append(record)
    ranked=pd.DataFrame(rank)
    for name,col in [('central_agreement_rank','center_RMS_log'),('distribution_agreement_rank','distribution_RMS_log'),
        ('precision_rank','widest_RMS_log95_span'),('balanced_rank','balanced_score_log'),
        ('half_width_weight_rank','width_half_weight_score'),('double_width_weight_rank','width_double_weight_score')]:
        ranked[name]=ranked[col].rank(method='min',ascending=True).astype(int)
    ranked['sensitivity_min_rank']=ranked[['balanced_rank','half_width_weight_rank','double_width_weight_rank']].min(axis=1)
    ranked['sensitivity_max_rank']=ranked[['balanced_rank','half_width_weight_rank','double_width_weight_rank']].max(axis=1)
    ranked=ranked.sort_values(['balanced_score_log','system'])
    interval=ranked[(ranked.widest_typical_95_span_factor<=3)&(ranked.typical_pairwise_center_factor<=1.25)].sort_values(['all_three_overlap_fraction','balanced_score_log'],ascending=[False,True])
    interval.to_csv(out/'close_centers_limited_width_sorted_by_overlap.csv',index=False)
    ranked.to_csv(out/'mixture_agreement_ranking.csv',index=False);branch.to_csv(out/'component_agreement_metrics.csv',index=False);pts.to_csv(out/'point_agreement_metrics.csv',index=False)
    for category,g in ranked.groupby('category'):
        g.to_csv(out/(slug(category)+'_mixtures.csv'),index=False)
    # Two diagnostics: complete ranking and center-agreement versus interval breadth.
    fig,axes=plt.subplots(1,3,figsize=(18,12),layout='constrained',sharey=True)
    labels=[str(int(row.balanced_rank))+'. '+row.system for row in ranked.itertuples(index=False)]
    for ax,column,label in zip(axes,['center_RMS_log','distribution_RMS_log','widest_RMS_log95_span'],
        ['Central-value disagreement / ln(gamma)','Marginal-distribution disagreement / ln(gamma)','Widest typical 95% interval span / ln(gamma)']):
        ax.barh(labels,ranked[column],color='tab:blue');ax.grid(axis='x',alpha=.2);ax.set_xlabel(label)
    axes[0].invert_yaxis();fig.suptitle('Activity-coefficient agreement: rank includes a penalty for broad intervals',fontsize=14)
    fig.savefig(out/'agreement_ranking.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
    colors={v:plt.get_cmap('tab10')(i) for i,v in enumerate(sorted(ranked.category.unique()))}
    for category,g in ranked.groupby('category'):
        ax.scatter(g.center_RMS_log,g.widest_RMS_log95_span,c=[colors[category]],label=category,s=45)
        for row in g.itertuples(index=False):ax.annotate(str(row.balanced_rank),(row.center_RMS_log,row.widest_RMS_log95_span),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Pairwise central disagreement / ln(gamma)',ylabel='Widest RMS 95% interval span / ln(gamma)',title='Lower left: closer agreement and narrower reported intervals\nNumbers identify rows in the ranking')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.savefig(out/'agreement_vs_uncertainty.png',dpi=140);plt.close(fig)
    # Human-readable ranked gallery links directly to existing plots without copying source figures.
    sections=[]
    import html
    for row in ranked.itertuples(index=False):
        import os
        link=os.path.relpath(SOURCE/'plots'/(slug(row.system)+'_gamma_log.png'),out)
        sections.append('<tr><td>'+str(row.balanced_rank)+'</td><td><a href="'+link+'">'+html.escape(row.system)+'</a></td><td>'+html.escape(row.category)+'</td><td>'+f'{row.typical_pairwise_center_factor:.2g}'+'</td><td>'+f'{row.widest_typical_95_span_factor:.2g}'+'</td><td>'+f'{100*row.all_three_overlap_fraction:.0f}%'+'</td></tr>')
    page='<!doctype html><html><head><meta charset="utf-8"><title>Ranked gamma agreement</title><style>body{font:15px sans-serif;max-width:1500px;margin:2rem auto}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #ddd}img{max-width:100%}</style></head><body><h1>Ranked activity-coefficient agreement</h1><p>Descriptive agreement, not experimental accuracy or a training-selection rule. Each component has equal weight. Central values are the plotted medians. Wide intervals are penalized.</p><p><a href="REPORT.md">Methods and limitations</a> | <a href="mixture_agreement_ranking.csv">Complete metrics CSV</a></p><img src="agreement_vs_uncertainty.png"><table><tr><th>Rank</th><th>Mixture — click for gamma plot</th><th>Descriptive category</th><th>Typical center mismatch factor</th><th>Widest typical 95% upper/lower factor</th><th>Three-way interval overlap</th></tr>'+''.join(sections)+'</table></body></html>'
    (out/'index.html').write_text(page,encoding='utf-8')
    text='# Ranking agreement among inferred activity coefficients\n\n'
    text+='All 30 fitted mixtures and 253 branch-assigned observations are retained. No GP or NRTL refit, observation relabeling, new split or automatic training exclusion is performed. Central values mean the medians plotted in the source figures, not arithmetic means. Each solid branch is weighted equally, and observations within a branch are weighted equally, so a densely sampled branch does not dominate the other.\n\n'
    text+='## Metrics and ranking\n\n1. Central disagreement: RMS pairwise differences of ln(gamma medians), across the three method pairs. Its exponential is a typical multiplicative mismatch factor (1 means identical).\n2. Distribution disagreement: at each observation, compare the three empirical ln(gamma) marginal distributions using RMS differences between 99 quantiles from 1% to 99%. Average squared distances across pairs and equally weighted branches, then take the square root. This approximates a marginal Wasserstein-2 distance over the central 98%, retaining both central and uncertainty-shape differences. It is not a hypothesis test and does not assume the methods are independent.\n3. Interval breadth: RMS ln(upper95/lower95), calculated for each method with equal branch weighting, then take the widest method. Its exponential is a typical multiplicative upper/lower interval span. A value 10 means roughly a factor-ten interval span; it is not a standard deviation.\n4. Balanced score: sqrt(distribution_disagreement^2 + (widest_log95_span/2)^2), smaller is better. The second term prevents huge overlapping intervals from being rewarded as strong agreement. This is a declared descriptive preference for agreement and precision, not a validated scientific quality scale. Separate central, distribution and precision ranks are exported, along with rank sensitivity when the width penalty is halved/doubled.\n5. Overlap: fraction of observations whose three 95% intervals have a nonempty common intersection, equally weighted by branch. Zero-width direct intervals count as a point; overlap means that point lies in both NRTL intervals. Overlap is not itself used to improve the rank.\n\n'
    text+='## Descriptive categories\n\nThresholds are chosen for interpretation, not learned from outcomes or experimental acceptance criteria. Broad uncertainty: widest typical 95% span exceeds a factor of 10. Otherwise, three-way agreement including intervals requires NRTL/NRTL and direct/NRTL central mismatch factors <=1.25 and the widest span <=3, plus common interval overlap at >=50% of equally branch-weighted observations. NRTL agrees/direct differs means NRTL mismatch <=1.25 but direct/NRTL mismatch >1.25. Close centers/partial interval agreement covers the remaining center-agreement cases, including narrow but nonoverlapping intervals. All other cases are mixed/weak. Raw metrics should guide interpretation, not category labels alone.\n\n'
    text+='## Interpretation limits\n\nThese are three inferred estimates sharing observations and thermodynamic assumptions, not three independent activity measurements. Agreement does not establish physical accuracy or identify NRTL parameters uniquely. Direct and NRTL uncertainty budgets differ: direct bars propagate supplied pure-property spreads at fixed observed T, while NRTL bars use fitted local parameter uncertainty and can include pure-property adjustments. Missing pure-property SD creates conditionally fixed direct values, not proof of precise measurements. The CSV flags the fraction of points with both direct pure SDs missing and the fraction involving SLE-derived fusion estimates. These flags are not used to exclude systems or manufacture uncertainty.\n\n'
    text+='NRTL draws are bounded local Gaussian approximations; many joint draws have at least one clipped parameter. The source clipping diagnostics remain relevant. All ranks are exploratory, conditional on those interval assumptions. The component table exposes asymmetric success between branches. Nothing here justifies silently selecting a training cohort; that would require an explicit study-design decision.\n\n'
    columns=['balanced_rank','system','category','typical_pairwise_center_factor','widest_typical_95_span_factor','all_three_overlap_fraction','sensitivity_min_rank','sensitivity_max_rank']
    text+=md_table(ranked[columns])+'\n\n[Ranked clickable plot gallery](index.html) · [Complete rankings](mixture_agreement_ranking.csv) · [Component metrics](component_agreement_metrics.csv) · [Point metrics](point_agreement_metrics.csv)\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    dump(out/'run_manifest.json',dict(source=str(SOURCE),source_csv_sha256=sourcehash,log_gamma_quantiles=quantiles.tolist(),ranking='sqrt(distribution_RMS_log^2+(widest_RMS_log95_span/2)^2)',width_sensitivity_weights=[.5,1.,2.],branch_weights='equal',all_mixtures_retained=True,no_model_refits=True,no_training_selection=True,threshold_center_factor=1.25,threshold_limited_interval_span=3.,threshold_broad_interval_span=10.))
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True);shutil.copy2(Path(__file__),snap/Path(__file__).name)
    print(ranked[['balanced_rank','system','category','typical_pairwise_center_factor','widest_typical_95_span_factor']].to_string(index=False))
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
