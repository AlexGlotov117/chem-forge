"""Render existing training predictions; no fitting or data changes."""
import argparse,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_processing.run_partner_sharing_study import slug,write_index

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);args=parser.parse_args();root=args.source.resolve()
    if ROOT not in root.parents:raise ValueError('Output must remain inside Eutectics')
    curves=pd.read_csv(root/'curves.csv');points=pd.read_csv(root/'point_predictions.csv');diag=pd.read_csv(root/'model_diagnostics.csv')
    excluded=pd.read_csv(root/'inputs/excluded_minima.csv');methods=list(diag.model);colors=dict(zip(methods,plt.get_cmap('tab10').colors))
    folder=root/'training_fits';folder.mkdir(exist_ok=True);links=[];scores=[]
    for system,g in curves[curves.role.eq('train')].groupby('system'):
        fig,ax=plt.subplots(figsize=(12,7),layout='constrained')
        for method,a in g.groupby('model'):
            a=a.sort_values('x1');obs=points[(points.system.eq(system))&points.model.eq(method)]
            complete=np.isfinite(obs.error_K).all();rmse=float(np.sqrt(np.mean(obs.error_K**2))) if complete else np.nan
            scores.append(dict(system=system,model=method,n_training_points=len(obs),n_finite=int(np.isfinite(obs.error_K).sum()),training_RMSE_K=rmse))
            label=method+(' | RMSE '+f'{rmse:.2f} K' if complete else ' | incomplete predictions')
            ax.plot(a.x1,a.predicted_T_K,color=colors[method],label=label)
            ax.fill_between(a.x1,a.lower_95_K,a.upper_95_K,color=colors[method],alpha=.1)
        obs=points[(points.system.eq(system))&points.model.eq(methods[0])]
        ax.scatter(obs.x1,obs.observed_T_K,color='black',marker='o',s=30,zorder=10,label='Retained observations used in fitting')
        omit=excluded[excluded.system.eq(system)]
        if len(omit):ax.scatter(omit.x1,omit.T_K,c='red',marker='X',s=65,zorder=11,label='Observed minimum excluded from fitting')
        ax.set(xlabel='Component-1 mole fraction',ylabel='Temperature / K',title=system+'\nTraining-mixture fits: same global models as the zero-shot validation plots')
        ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.supxlabel('Lines: posterior median liquidus; shading: approximate central 95% model intervals.\nThese are in-sample fits, not held-out prediction scores.',fontsize=9)
        name=slug(system)+'_training_phase.png';fig.savefig(folder/name,dpi=140);plt.close(fig);links.append((system,name))
    pd.DataFrame(scores).to_csv(folder/'training_fit_scores.csv',index=False)
    write_index(folder/'index.html','Training-mixture liquidus fits','Fourteen mixtures and 119 retained fitting observations. Colors match the validation figures. Red crosses mark excluded minima. All plots use saved predictions; no model was refitted.',links,extra='<p><a href="training_fit_scores.csv">Per-mixture training RMSE</a> | <a href="../figures/index.html">Unseen validation mixtures</a></p>')
    index=root/'index.html';text=index.read_text();link='<li><a href="training_fits/index.html">Training-mixture phase diagrams (14 mixtures)</a></li>'
    if 'training_fits/index.html' not in text:index.write_text(text.replace('<ul>','<ul>'+link,1))
    (folder/'plot_manifest.json').write_text(json.dumps(dict(created_local_date='2026-12-04',training_mixtures=len(links),source_tables=['../curves.csv','../point_predictions.csv'],models_refitted=False),indent=2))
    print('CREATED',len(links),'training figures at',folder)
if __name__=='__main__':main()
