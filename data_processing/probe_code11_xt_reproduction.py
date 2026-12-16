"""Measure numerical reproduction of saved Code 11 fits without contour calibration."""
import sys,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from models.code11_branch_gp import Code11BranchGP
from data_processing.run_expanded_shared_identity_sle import _slug


def run(stage):
    torch.set_num_threads(1)
    reference=stage/'code11_vs_gpytorch'
    records=json.loads((reference/'code11_parameters.json').read_text())
    training=pd.read_csv(reference/'code11_training_data.csv')
    statuses=pd.read_csv(reference/'code11_fit_status.csv')
    statuses=statuses.sort_values(['optimizer_failure_warning','system','component_index'])
    output=ROOT/'data/output'/datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d/code11_xt_reproduction_%H%M%S_%f')
    output.mkdir()
    rows=[]
    for row in statuses.itertuples(index=False):
        frame=training[training.system.eq(row.system)&training.component_index.eq(row.component_index)]
        model=Code11BranchGP.from_reference(frame,records[row.system][str(row.component_index)])
        grid=pd.read_csv(reference/f'{_slug(row.system)}_component{row.component_index}_contours.csv')
        query=np.column_stack((grid.x_i if row.component_index==0 else 1-grid.x_i,grid.T_K))
        mean,sd=model.predict_ln(query)
        difference=mean-grid.code11_ln_gamma_mean.to_numpy()
        sd_difference=sd-grid.code11_ln_gamma_sd.to_numpy()
        rows.append({'system':row.system,'component_index':row.component_index,
            'code11_optimizer_warning':bool(row.optimizer_failure_warning),
            'ln_gamma_RMSE':float(np.sqrt(np.mean(difference**2))),
            'ln_gamma_max_abs_error':float(np.max(np.abs(difference))),
            'ln_gamma_sd_RMSE':float(np.sqrt(np.mean(sd_difference**2))),
            'n_grid':len(mean)})
        pd.DataFrame(rows).to_csv(output/'parameter_transfer_metrics.csv',index=False)
        print(row.system,row.component_index,rows[-1]['ln_gamma_RMSE'],flush=True)
    (output/'run_manifest.json').write_text(json.dumps({'source_stage_run':str(stage),
        'mode':'Code 11 hyperparameter transfer into independent GPyTorch component GPs; no optimization or contour fitting',
        'inputs':['overall_x1','T_K'],'priority':'Non-warning references processed first'},indent=2))
    print('COMPLETED',output,flush=True)
    print(pd.DataFrame(rows).groupby('code11_optimizer_warning').ln_gamma_RMSE.agg(['mean','max']),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
