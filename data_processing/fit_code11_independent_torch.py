"""Independent Code 11-style GPyTorch fitting from the same default initialization."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from models.code11_branch_gp import Code11BranchGP
from data_processing.run_expanded_shared_identity_sle import _slug,HOLDOUT


def run(stage,output):
    torch.set_num_threads(1)
    reference=stage/'code11_vs_gpytorch'
    records=json.loads((reference/'code11_parameters.json').read_text())
    training=pd.read_csv(reference/'code11_training_data.csv',float_precision='round_trip')
    statuses=pd.read_csv(reference/'code11_fit_status.csv').sort_values(['optimizer_failure_warning','system','component_index'])
    destination=output/'independent_fits'
    destination.mkdir()
    rows=[]
    for row in statuses.itertuples(index=False):
        # Preserve the designated holdout for the study; only transferred-model parity is shown there.
        if row.system==HOLDOUT:
            rows.append({'system':row.system,'component_index':row.component_index,'code11_optimizer_warning':row.optimizer_failure_warning,
                         'status':'not_fit_designated_holdout'})
            continue
        print('Independent fit:',row.system,row.component_index,flush=True)
        frame=training[training.system.eq(row.system)&training.component_index.eq(row.component_index)]
        record=records[row.system][str(row.component_index)]
        stem=f'{_slug(row.system)}_component{row.component_index}'
        try:
            model=Code11BranchGP.fit_independent(frame,record)
            grid=pd.read_csv(reference/f'{stem}_contours.csv',float_precision='round_trip')
            query=np.column_stack((grid.x_i if row.component_index==0 else 1-grid.x_i,grid.T_K))
            mean,sd=model.predict_ln(query)
            residual=mean-grid.code11_ln_gamma_mean.to_numpy()
            pd.DataFrame({'x_i':grid.x_i,'T_K':grid.T_K,'ln_gamma_mean':mean,'ln_gamma_sd':sd}).to_csv(destination/f'{stem}_contours.csv',index=False)
            state=model.parameter_record()
            (destination/f'{stem}_parameters.json').write_text(json.dumps(state,indent=2))
            torch.save({'state_dict':model.model.state_dict(),'train_x':model.model.train_inputs[0],
                        'train_y':model.model.train_targets},destination/f'{stem}.pt')
            rows.append({'system':row.system,'component_index':row.component_index,'code11_optimizer_warning':row.optimizer_failure_warning,
                'status':'completed','optimizer_success':model.optimization_record['optimizer_success'],
                'ln_gamma_RMSE':float(np.sqrt(np.mean(residual**2))),
                'max_abs_ln_gamma_error':float(np.max(np.abs(residual))),
                'negative_log_marginal_likelihood':model.optimization_record['negative_log_marginal_likelihood']})
        except Exception as error:
            rows.append({'system':row.system,'component_index':row.component_index,'code11_optimizer_warning':row.optimizer_failure_warning,
                         'status':'fit_or_prediction_failure','error':f'{type(error).__name__}: {error}'})
        pd.DataFrame(rows).to_csv(destination/'fit_metrics.csv',index=False)
    print('COMPLETED',destination,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
