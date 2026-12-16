"""Plot the completed validation-only descriptor development experiment."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_processing.run_partner_sharing_study import slug,write_index
out=Path(sys.argv[1]).resolve()
if not (out/'COMPLETED.json').exists():raise RuntimeError('Finish development run before plotting')
protocol=json.loads((out/'development_protocol.json').read_text())
prior=ROOT/'data/output/20261201/mixture_generalization_191815'
raw=pd.read_csv(prior/'inputs/unchanged_branch_assignments.csv')
gallery=out/'figures';gallery.mkdir(exist_ok=True)
links=[]
methods=['T_constant_ID','T_ideal_ID','T_ideal_MR_log','T_ideal_MR_asinh','T_ideal_MR_linear']
colors=['black','tab:blue','tab:orange','tab:green','tab:purple']
for system in protocol['validation']:
    fig,(ax,res)=plt.subplots(2,1,figsize=(12,8),layout='constrained',sharex=True,gridspec_kw={'height_ratios':[3,1]})
    for method,color in zip(methods,colors):
        curve=pd.read_csv(out/'validation/predictions'/(slug(system)+'_'+method+'_curve.csv'))
        ax.plot(curve.x1,curve.stable_liquidus_K,c=color,label=method,lw=1.7)
        if method=='T_ideal_MR_asinh':
            ax.fill_between(curve.x1,curve.stable_lower_95_K,curve.stable_upper_95_K,color=color,alpha=.12,label='Asinh MR: approximate latent 95% envelope')
        pp=pd.read_csv(out/'validation/point_predictions.csv')
        g=pp[pp.system.eq(system)&pp.model.eq(method)]
        res.scatter(g.x1,g.error_K,c=color,s=20)
    for seed in [101,202,303]:
        method='T_ideal_MR_asinh_shuffled_'+str(seed)
        curve=pd.read_csv(out/'validation/predictions'/(slug(system)+'_'+method+'_curve.csv'))
        ax.plot(curve.x1,curve.stable_liquidus_K,c='gray',alpha=.6,ls=':',label='Shuffled chemical assignments' if seed==101 else None)
    reference=pd.read_csv(out/'validation/predictions'/(slug(system)+'_Code11_local_curve.csv'))
    ax.plot(reference.x1,reference.stable_liquidus_K,c='red',ls='--',lw=1.2,label='Code 11: LOCAL sparse reference')
    obs=raw[raw.mixture.eq(system)];ax.scatter(obs.x1,obs.T_K,c='black',s=30,zorder=10,label='Validation observations')
    ax.set(title=system+'\nExisting validation split; supplied pure-property spread retained',ylabel='Temperature / K')
    res.axhline(0,c='black',lw=.6);res.set(xlabel='Stored component-1 mole fraction x1',ylabel='Prediction error / K')
    for axis in [ax,res]:axis.grid(alpha=.2);axis.set_xlim(0,1)
    ax.legend(fontsize=7)
    name=slug(system)+'_phase_comparison.png';fig.savefig(gallery/name,dpi=140);plt.close(fig)
    links.append((system,name))
macro=pd.read_csv(out/'validation/macro_scores.csv')
table=macro[macro.information.eq('zero_mixture_labels')].sort_values('macro_RMSE_K')
fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained',sharey=True)
for ax,column,label in zip(axes,['macro_RMSE_K','mean_interval_width_K'],['Mean mixture-level RMSE / K','Mean approximate observed 95% interval width / K']):
    ax.barh(table.model,table[column]);ax.set_xlabel(label);ax.grid(axis='x',alpha=.2)
axes[0].invert_yaxis();fig.suptitle('Descriptor controls: development on three validation mixtures')
fig.savefig(gallery/'validation_summary.png',dpi=140);plt.close(fig)
links.insert(0,('Validation accuracy and interval width','validation_summary.png'))
write_index(gallery/'index.html','JCIM descriptor controls','Development only. No outer-test evaluation. Code 11 uses local validation-mixture labels and is contextual.',links)
p=out/'REPORT.md';text=p.read_text();marker='\n## Figures\n'
if marker in text:text=text[:text.index(marker)]
p.write_text(text+marker+'\n[Phase-diagram gallery](figures/index.html)\n',encoding='utf-8')
print('Saved',len(links),'figures.')

# Secondary central-property diagnostics and reproducible interpretation.
from data_processing.run_mixture_generalization_assessment import md_table
import shutil
points=pd.read_csv(out/'validation/point_predictions.csv')
rows=[]
for (model,system),g in points[points.information.eq('zero_mixture_labels')].groupby(['model','system']):
    error=g.central_property_prediction_K-g.observed_T_K
    rows.append(dict(model=model,system=system,central_property_RMSE_K=float(np.sqrt(np.mean(error**2)))))
central=pd.DataFrame(rows)
central.to_csv(out/'validation/central_property_per_mixture_scores.csv',index=False)
central.groupby('model').central_property_RMSE_K.mean().reset_index().to_csv(out/'validation/central_property_macro_scores.csv',index=False)
report=out/'REPORT.md';body=report.read_text()
start='## Interpretation of this development run\n'
if start in body:
    a=body.index(start);b=body.index('## JCIM development priorities\n',a)
    body=body[:a]+body[b:]
scores=pd.read_csv(out/'validation/macro_scores.csv').set_index('model')
names=['T_ideal_MR_asinh','T_ideal_MR_log','T_ideal_MR_linear','T_constant_ID']
summary=scores.loc[names,['macro_RMSE_K','mean_interval_width_K']].reset_index()
control=[float(scores.loc['T_ideal_MR_asinh_shuffled_'+str(seed),'macro_RMSE_K']) for seed in [101,202,303]]
interpretation=start+'\n'+md_table(summary)+'\n\n'
interpretation+='Alternative MR scaling gives only small score differences. Different method IDs receive different random GP paths, so these differences do not establish a preprocessing improvement. The three shuffled-MR controls gave macro RMSE '+', '.join(str(round(v,2)) for v in control)+' K. Their worse results are consistent with useful chemical assignment information on this panel, but three permutations are not a significance test.\n\n'
interpretation+='The constant-mean identity-sharing baseline remains better on this validation panel. This experiment does not establish superiority of descriptor-based transfer. Descriptor aliasing, limited partner coverage, mean-function choice, and extrapolation shape remain unresolved. Central-property metrics are exported separately. No candidate replaces the frozen assessment winner.\n\n'
body=body.replace('## JCIM development priorities\n',interpretation+'## JCIM development priorities\n')
report.write_text(body,encoding='utf-8')
for relative in ['data_processing/plot_jcim_descriptor_controls.py','data_processing/run_jcim_descriptor_controls.py','models/descriptor_control_expert.py']:
    dest=out/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,dest)
