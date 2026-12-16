"""Compare saved branch smoothness on identical grids; no fitting or tuning."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_processing.run_partner_sharing_study import slug,HOLDOUT

def summarize(output):
    assigned=pd.read_csv(output/'inputs/unchanged_assigned_observations.csv')
    cases=['01_soft_monotonicity','02_ideal_mean','03_van_laar_mean']
    regimes=['00_retained_no_mixture_noise','01_reported_uncertainty','02_reported_plus_2K_SD']
    baseline=ROOT/'data/output/20261201/monotonic_mean_comparison'
    rows=[]
    for case in cases:
        for mode in ['identity','descriptor']:
            for regime in regimes:
                folder=baseline/case/mode if regime==regimes[0] else output/case/regime/mode
                for system,group in assigned.groupby('system'):
                    curve=pd.read_csv(folder/'plots'/(slug(system)+'_phase_curve.csv'))
                    for c in [0,1]:
                        branch=group[group.component_index.eq(c)]
                        x=curve.x1.to_numpy() if c==0 else 1-curve.x1.to_numpy()
                        t=curve['branch_'+str(c)+'_K'].to_numpy()
                        order=np.argsort(x);x=x[order];t=t[order]
                        finite=np.isfinite(t);x=x[finite];t=t[finite]
                        slope=np.gradient(t,x);second=np.gradient(slope,x)
                        spans=[('x_0.05_to_0.95',(x>=.05)&(x<=.95)),
                            ('observed_branch_span',(x>=branch.x_i.min())&(x<=branch.x_i.max()))]
                        for scope,mask in spans:
                            xx,yy,ss,cc=x[mask],t[mask],slope[mask],second[mask]
                            signs=np.sign(ss[np.abs(ss)>1e-3])
                            rows.append(dict(mean_case=case,partner_mode=mode,noise_regime=regime,system=system,
                                component_index=c,heldout_system=system==HOLDOUT,scope=scope,n_grid_points=len(xx),
                                negative_slope_grid_points=int((ss< -1e-3).sum()),
                                slope_sign_changes=int((signs[1:]*signs[:-1]<0).sum()),
                                max_downward_excursion_K=float(np.max(np.maximum.accumulate(yy)-yy)) if len(yy) else np.nan,
                                integrated_squared_curvature_K2=float(np.trapz(cc**2,xx)) if len(xx)>1 else np.nan))
    data=pd.DataFrame(rows);data.to_csv(output/'common_grid_smoothness.csv',index=False)
    groups=['mean_case','partner_mode','noise_regime','heldout_system','scope']
    summary=data.groupby(groups).agg(branches=('system','size'),
        median_squared_curvature_K2=('integrated_squared_curvature_K2','median'),
        mean_squared_curvature_K2=('integrated_squared_curvature_K2','mean'),
        total_slope_sign_changes=('slope_sign_changes','sum'),
        total_negative_slope_grid_points=('negative_slope_grid_points','sum'),
        maximum_downward_excursion_K=('max_downward_excursion_K','max')).reset_index()
    summary.to_csv(output/'common_grid_smoothness_summary.csv',index=False)
    training=summary[~summary.heldout_system & summary.scope.eq('observed_branch_span')]
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for mode,marker in [('identity','o'),('descriptor','s')]:
        for case,color in zip(cases,['tab:blue','tab:orange','tab:purple']):
            g=training[training.partner_mode.eq(mode)&training.mean_case.eq(case)].set_index('noise_regime').loc[regimes]
            axes[0].plot(range(3),g.median_squared_curvature_K2,marker=marker,color=color,
                ls='-' if mode=='identity' else '--',label=case[3:]+' / '+mode)
            axes[1].plot(range(3),g.total_slope_sign_changes,marker=marker,color=color,
                ls='-' if mode=='identity' else '--',label=case[3:]+' / '+mode)
    axes[0].set(ylabel='Median integrated squared curvature / K2',yscale='log',
        title='Observed branch span: curvature')
    axes[1].set(ylabel='Total derivative sign changes',title='Observed branch span: reversals')
    for ax in axes:
        ax.set(xticks=range(3),xticklabels=['Retained','Reported','Reported + 2 K SD'])
        ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.suptitle('Training-branch smoothness on identical saved grids\nLower curvature alone does not establish better phase predictions. Rebounds remain a separate issue.',fontsize=10)
    fig.savefig(output/'noise_smoothness_comparison.png',dpi=140);plt.close(fig)
    page=output/'index.html'
    note='<p><a href="noise_smoothness_comparison.png">Common-grid smoothness comparison</a> | <a href="common_grid_smoothness_summary.csv">Smoothness summary including baseline</a> | <a href="common_grid_smoothness.csv">All branch-level diagnostics</a></p><p>Finite-difference diagnostics use identical saved 0.01-spaced composition grids. They can miss narrower oscillations; exact derivative diagnostics are retained for the new fits. Source values, branch labels and the evaluation split were unchanged.</p>'
    page.write_text(page.read_text().replace('</body>',note+'</body>'))
    print(training.to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    summarize(parser.parse_args().output)
