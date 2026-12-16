"""Publish explicit match gates and optimizer status in strict reproduction reports."""
import argparse,json,html
from pathlib import Path
import numpy as np,pandas as pd


def run(output):
    contours=pd.read_csv(output/'strict_contour_metrics.csv')
    phases=pd.read_csv(output/'strict_phase_metrics.csv')
    fits=pd.read_csv(output/'independent_fits/fit_metrics.csv')
    summaries=[]
    for (mode,warn,fragile),group in contours.groupby(['mode','code11_optimizer_warning','numerically_fragile_reference']):
        summaries.append({'mode':mode,'code11_optimizer_warning':bool(warn),'numerically_fragile_reference':bool(fragile),
            'n_branches':len(group),'n_contour_gate_pass':int(group.contour_pass_1e_3.sum()),
            'ln_gamma_RMSE':float(np.sqrt(np.mean(group.ln_gamma_RMSE**2))),
            'worst_branch_RMSE':float(group.ln_gamma_RMSE.max()),
            'n_independent_optimizer_warnings':int(group.optimizer_success.eq(False).sum()) if mode=='independent' else 0})
    summary=pd.DataFrame(summaries);summary.to_csv(output/'match_summary.csv',index=False)
    contours[~contours.contour_pass_1e_3].to_csv(output/'unmatched_contours.csv',index=False)
    phases[~phases.phase_pass_0_05K].to_csv(output/'unmatched_phases.csv',index=False)
    index=output/'index.html';page=index.read_text()
    if 'Match summary by reference quality' not in page:
        page+='<h2>Match summary by reference quality</h2>'+summary.to_html(index=False,float_format=lambda x:f'{x:.6g}')
        page+='<p><a href="unmatched_contours.csv">Contours outside tolerance</a> | <a href="unmatched_phases.csv">Phase curves outside tolerance</a></p>'
        if (output/'ill_conditioning_diagnostics.csv').exists():
            page+='<p><a href="ill_conditioning_diagnostics.csv">Live GPflow/PyTorch conditioning diagnosis</a></p>'
        refined=output/'independent_refinement'
        if refined.exists():
            page+='<p>Additional likelihood-only RQ-shape restarts are retained in independent_refinement/. They are not substituted into the default independent-fit panels.</p>'
        for system,group in fits[fits.status.eq('completed')].groupby('system'):
            warnings=group[group.optimizer_success.eq(False)]
            if len(warnings):
                marker='<tr><td>'+html.escape(system)
                message='<br><strong>Independent GPyTorch optimizer warning: component(s) '+', '.join(str(int(c)+1) for c in warnings.component_index)+'</strong>'
                page=page.replace(marker,marker+message)
        index.write_text(page)
    print(output,flush=True)
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);run(parser.parse_args().output)
