"""Diagnose finite-precision reproducibility of extreme Code 11 reference fits."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
os.environ['TF_NUM_INTRAOP_THREADS']='1'
os.environ['TF_NUM_INTEROP_THREADS']='1'
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch,gpflow,tensorflow as tf
from models.code11_branch_gp import Code11BranchGP
from data_processing.run_expanded_shared_identity_sle import _slug


def run(stage,probe):
    torch.set_num_threads(1)
    ref=stage/'code11_vs_gpytorch'
    records=json.loads((ref/'code11_parameters.json').read_text())
    selected=pd.read_csv(probe/'parameter_transfer_metrics.csv')
    selected=selected[selected.ln_gamma_RMSE.gt(1e-5)]
    rows=[]
    for source in selected.itertuples(index=False):
        system,c=source.system,int(source.component_index)
        record=records[system][str(c)]
        grid=pd.read_csv(ref/f'{_slug(system)}_component{c}_contours.csv',float_precision='round_trip')
        query=np.column_stack((grid.x_i if c==0 else 1-grid.x_i,grid.T_K))
        for precision in (None,'round_trip'):
            data=pd.read_csv(ref/'code11_training_data.csv',float_precision=precision)
            data=data[data.system.eq(system)&data.component_index.eq(c)]
            model=Code11BranchGP.from_reference(data,record)
            mx,_=model.predict_ln(query,False)
            kernel=gpflow.kernels.RationalQuadratic()+gpflow.kernels.White()
            parameters=gpflow.utilities.parameter_dict(kernel)
            for name,value in record['kernel'].items():
                parameter=parameters[name]
                parameter.unconstrained_variable.assign(parameter.transform.inverse(tf.constant(value,dtype=tf.float64)))
            x=model.scaler.transform(data[['x1','T_K']].to_numpy())
            y=np.log(data.gamma.to_numpy())[:,None]
            flow=gpflow.models.GPR((x,y),kernel,noise_variance=1e-5)
            noise=flow.likelihood.variance
            noise.unconstrained_variable.assign(noise.transform.inverse(tf.constant(record['likelihood_variance'],dtype=tf.float64)))
            posterior=flow.posterior()
            posterior.predict_f=tf.function(posterior.predict_f,input_signature=[tf.TensorSpec([None,2],tf.float64)])
            values=[]
            for i in range(0,len(query),2048):
                values.extend(posterior.predict_f(model.scaler.transform(query[i:i+2048]))[0].numpy().ravel())
            values=np.array(values)
            covariance=kernel(x).numpy()+record['likelihood_variance']*np.eye(len(x))
            with torch.no_grad():
                xt=model.model.train_inputs[0]
                kt=model.model.rq(xt).to_dense().numpy()+(model.model.white.variance.item()+model.model.likelihood.noise.item())*np.eye(len(x))
            result={'system':system,'component_index':c,'csv_float_precision':str(precision),
                'code11_optimizer_warning':source.code11_optimizer_warning,
                'covariance_condition_number':float(np.linalg.cond(covariance)),
                'max_covariance_difference':float(np.max(np.abs(covariance-kt))),
                'torch_vs_saved_RMSE':float(np.sqrt(np.mean((mx-grid.code11_ln_gamma_mean)**2))),
                'reconstructed_flow_vs_saved_RMSE':float(np.sqrt(np.mean((values-grid.code11_ln_gamma_mean)**2))),
                'flow_vs_torch_RMSE':float(np.sqrt(np.mean((values-mx)**2)))}
            rows.append(result)
            print(result,flush=True)
            pd.DataFrame(rows).to_csv(probe/'ill_conditioning_diagnostics.csv',index=False)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
