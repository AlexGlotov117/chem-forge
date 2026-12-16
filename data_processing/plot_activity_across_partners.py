"""Activity coefficient observations grouped by primary: method color, partner shape."""
import argparse,hashlib,json,shutil,sys,textwrap,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from data_processing.run_partner_sharing_study import slug,dump
from data_processing.run_mixture_generalization_assessment import md_table
SOURCE=ROOT/'data/output/20261202/nrtl_discrete_activity_coefficients'
METHODS={'Direct SLE':'black','NRTL: constant tau':'#D55E00','NRTL: constant energy':'#0072B2'}
SHAPES=['o','s','^','v','D','P','X','h','p','<','>','*','d','H','8','+','x','1','2']
def legends(ax,partners,markers,counts,methods=True):
    ax.axis('off')
    if methods:
        handles=[Line2D([],[],c=color,marker='o',ls='none',ms=7,label=method) for method,color in METHODS.items()]
        first=ax.legend(handles=handles,title='Method — color',loc='upper left',frameon=False,fontsize=9,title_fontsize=10)
        ax.add_artist(first)
    handles=[Line2D([],[],c='black',marker=markers[p],ls='none',ms=8,label=textwrap.fill(p+' (n='+str(counts[p])+')',35)) for p in partners]
    ax.legend(handles=handles,title='Partner — marker shape',loc='upper left',bbox_to_anchor=(0,.76 if methods else 1),
        frameon=False,fontsize=8.5,title_fontsize=10,labelspacing=.9)
def draw(ax,frame,partners,markers,method=None,log=False):
    chosen=list(METHODS) if method is None else [method]
    for partner in partners:
        for name in chosen:
            g=frame[frame.partner.eq(partner)&frame.method.eq(name)].sort_values('own_x')
            med=g.gamma_median.to_numpy();low=g.gamma_lower_95.to_numpy();high=g.gamma_upper_95.to_numpy()
            ax.errorbar(g.own_x,med,yerr=np.stack([med-low,high-med]),fmt=markers[partner],
                ls='none',color=METHODS[name],ecolor=METHODS[name],capsize=2,elinewidth=.75,
                markersize=6,alpha=.7,markeredgewidth=.9)
    ax.set(xlabel='Primary-compound mole fraction',ylabel='Activity coefficient gamma (dimensionless)',xlim=(0,1))
    if log:ax.set_yscale('log')
    else:ax.set_ylim(bottom=0)
    ax.grid(alpha=.2)
def main():
    global SOURCE
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--source',type=Path,default=SOURCE);args=parser.parse_args()
    SOURCE=args.source.resolve()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    file=SOURCE/'activity_coefficients_at_observed_T.csv';before=hashlib.sha256(file.read_bytes()).hexdigest()
    data=pd.read_csv(file)
    if set(data.method)!=set(METHODS):raise ValueError('Unconfigured inference method')
    cols=['gamma_median','gamma_lower_95','gamma_upper_95','own_x','observed_T_K']
    if not np.isfinite(data[cols].to_numpy()).all():raise ValueError('Nonfinite values require explicit review')
    if not data.gamma_lower_95.gt(0).all():raise ValueError('Log companion requires positive intervals')
    counts=data[['compound','partner']].drop_duplicates().groupby('partner').size()
    partnerorder=sorted(counts.index,key=lambda p:(-counts[p],p))
    if len(partnerorder)>len(SHAPES):raise ValueError('Not enough distinct partner markers')
    markers=dict(zip(partnerorder,SHAPES))
    pd.DataFrame([dict(partner=p,marker=markers[p],primary_compounds=int(counts[p])) for p in partnerorder]).to_csv(out/'partner_marker_key.csv',index=False)
    pd.DataFrame([dict(method=k,color=v) for k,v in METHODS.items()]).to_csv(out/'method_color_key.csv',index=False)
    data.to_csv(out/'all_grouped_activity_points.csv',index=False)
    folder=out/'plots';folder.mkdir(exist_ok=True);tables=out/'compound_tables';tables.mkdir(exist_ok=True)
    links=[];inventory=[];coverage=[]
    order=data.groupby('compound').partner.nunique().sort_values(ascending=False).index
    for compound in order:
        g=data[data.compound.eq(compound)].copy()
        partners=sorted(g.partner.unique(),key=lambda p:partnerorder.index(p))
        points=g[['system','source_row','partner','own_x','observed_T_K']].drop_duplicates()
        n=points.groupby('partner').size().to_dict()
        stem=slug(compound)
        g.to_csv(tables/(stem+'_gamma_points.csv'),index=False)
        for partner,part in points.groupby('partner'):
            coverage.append(dict(compound=compound,partner=partner,marker=markers[partner],n_points=len(part),
                minimum_own_x=float(part.own_x.min()),maximum_own_x=float(part.own_x.max()),
                minimum_observed_T_K=float(part.observed_T_K.min()),maximum_observed_T_K=float(part.observed_T_K.max())))
        fig=plt.figure(figsize=(18,7.5),layout='constrained');grid=fig.add_gridspec(1,3,width_ratios=[1,1,.8])
        for j,log in enumerate([False,True]):
            ax=fig.add_subplot(grid[0,j]);draw(ax,g,partners,markers,log=log)
            ax.set_title('All methods — '+('logarithmic gamma axis' if log else 'linear gamma axis'))
        legends(fig.add_subplot(grid[0,2]),partners,markers,n)
        fig.suptitle(compound+' across '+str(len(partners))+' partner'+('s' if len(partners)>1 else '')+
            '\nMethod = color; partner = marker shape; every point evaluated at its measured temperature.',fontsize=13)
        fig.supxlabel('Markers: propagated medians. Vertical bars: central 95% intervals. No trendlines, interpolation, or extrapolation.\nDirect bars: supplied pure-property spread; NRTL bars: fitted parameter uncertainty. Temperature varies across observations.',fontsize=9)
        overlay=stem+'_methods_by_partner.png';fig.savefig(folder/overlay,dpi=150);plt.close(fig)
        fig=plt.figure(figsize=(21,7.5),layout='constrained');grid=fig.add_gridspec(1,4,width_ratios=[1,1,1,.9])
        for j,method in enumerate(METHODS):
            ax=fig.add_subplot(grid[0,j]);draw(ax,g,partners,markers,method=method,log=True);ax.set_title(method,color=METHODS[method])
        # Same y limits on method panels permit direct visual comparison.
        axes=fig.axes[:3];ymin=min(a.get_ylim()[0] for a in axes);ymax=max(a.get_ylim()[1] for a in axes)
        for ax in axes:ax.set_ylim(ymin,ymax)
        legends(fig.add_subplot(grid[0,3]),partners,markers,n,methods=False)
        fig.suptitle(compound+' — partners compared separately within each inference method\nSame observations, own-component x, measured T, and partner markers as the overlay.',fontsize=13)
        fig.supxlabel('Discrete medians and vertical 95% intervals; shared logarithmic gamma range across panels. No fitted trendlines.',fontsize=9)
        facet=stem+'_partners_by_method.png';fig.savefig(folder/facet,dpi=150);plt.close(fig)
        inventory.append(dict(compound=compound,n_partners=len(partners),n_observations=len(points),n_method_rows=len(g),
            overlay='plots/'+overlay,method_panels='plots/'+facet,table='compound_tables/'+stem+'_gamma_points.csv'))
        print('PLOTTED',compound,len(partners),'partners',flush=True)
    inventory=pd.DataFrame(inventory);inventory.to_csv(out/'compound_plot_inventory.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'partner_composition_temperature_coverage.csv',index=False)
    body='<!doctype html><html><head><meta charset="utf-8"><title>Activities across partners</title><style>body{font:16px sans-serif;max-width:1500px;margin:2rem auto}td,th{padding:.6rem;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}</style></head><body><h1>Activity coefficients across mixture partners</h1><p>Color identifies inference method; shape identifies partner. Symbols are consistent across all compounds and views. Discrete values at observed T, with vertical 95% intervals and no trendlines.</p><p><a href="REPORT.md">Methods and limitations</a> | <a href="partner_composition_temperature_coverage.csv">Composition and temperature coverage</a> | <a href="partner_marker_key.csv">Global partner marker key</a></p>'
    for multi,title in [(True,'Compounds with multiple partners'),(False,'Compounds with one available partner')]:
        body+='<h2>'+title+'</h2><table><tr><th>Primary compound</th><th>Partners</th><th>Observed points</th><th>Plots and values</th></tr>'
        for row in inventory[(inventory.n_partners>1) if multi else (inventory.n_partners==1)].itertuples(index=False):
            body+='<tr><td>'+html.escape(row.compound)+'</td><td>'+str(row.n_partners)+'</td><td>'+str(row.n_observations)+'</td><td><a href="'+row.overlay+'">Color/shape overlay</a> | <a href="'+row.method_panels+'">Separate method panels</a> | <a href="'+row.table+'">CSV</a></td></tr>'
        body+='</table>'
    body+='</body></html>';(out/'index.html').write_text(body,encoding='utf-8')
    text='# Activity coefficients compared across partners\n\n'
    text+='Each primary compound has one overlay comparing all its available partners. Color identifies the existing inference method (direct SLE, constant-tau NRTL, constant-energy NRTL); marker shape identifies the partner, with one global shape mapping across all views. Both axes of every comparison use the primary compound own mole fraction and its inferred activity coefficient. The compound may have appeared on either side of the original stored x1 ordering; own_x is preserved explicitly.\n\n'
    text+='Every value and interval is copied from the existing discrete activity comparison; no GP/NRTL refitting, smoothing, interpolation, new chemical descriptor, additional inference method, or changed solid assignment is introduced. Unknown-solid minimum points remain omitted from direct inference. All 19 available compounds and all 759 method/point rows are retained; compounds with one partner are listed separately. Multi-partner compounds are the focus for partner comparisons.\n\n'
    text+='The main figure has linear and logarithmic gamma views. A second figure separates the methods into panels with a common log-gamma range to help with overlapping symbols and wide error bars. No horizontal offsets or horizontal error bars are added. Partner-specific CSVs retain original composition and measured temperature. Temperature/composition coverage is exported so that apparent partner effects can be assessed in context.\n\n'
    text+='Markers are propagated medians, not arithmetic means; error bars are central 95% intervals under the earlier assumptions. Direct intervals contain supplied pure Tm/Hfus spread at fixed measured T; missing SD is conditionally fixed. NRTL intervals use the local fitted joint parameter approximation, including indirect pure-property inference. The source clipping diagnostics and potential parameter ambiguity still apply. These are inferred activities, not direct experimental gamma measurements.\n\n'
    text+='For temperature-dependent methods, differences across partner point clouds may partly reflect different observed temperatures and composition ranges; these are not isothermal chemical-effect comparisons. NRTL allowed some SLE-derived pure fusion properties to move, while direct inversion used supplied source values. Therefore method differences can reflect pure-property assumptions as well as NRTL misfit. Do not attribute all separation between clouds to chemistry alone.\n\n'
    text+='The current three methods are displayed as a baseline for evaluating further inference approaches. No extra method has been selected or fitted in this plotting step, and no training/holdout designation changes.\n\n'
    text+=md_table(inventory[['compound','n_partners','n_observations']])+'\n\n[Plot gallery](index.html) · [All values](all_grouped_activity_points.csv) · [Temperature/composition coverage](partner_composition_temperature_coverage.csv)\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    after=hashlib.sha256(file.read_bytes()).hexdigest()
    if before!=after:raise ValueError('Source activities changed')
    dump(out/'run_manifest.json',dict(source=str(file),source_sha256=before,source_unchanged=True,method_colors=METHODS,
        partner_markers=markers,temperature='Original measured temperature at each point',x_basis='Own primary-compound mole fraction',
        point_estimate='propagated median',vertical_bars='central 95% intervals',trendlines=False,new_methods_fitted=False))
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True);shutil.copy2(Path(__file__),snap/Path(__file__).name)
    dump(out/'COMPLETED.json',dict(primary_compounds=len(inventory),multiple_partner_compounds=int(inventory.n_partners.gt(1).sum()),
        observations=int(inventory.n_observations.sum()),method_rows=len(data),figures=len(list(folder.glob('*.png')))))
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
