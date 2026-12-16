"""Continue a local x,T-only fit using tighter likelihood tolerances, without reference parameters."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from scipy.optimize import minimize
from models.code11_branch_gp import Code11BranchGP
from data_processing.run_expanded_shared_identity_sle import _slug


def run(stage,output,system,c):
    torch.set_num_threads(1)
    stem=f'{_slug(system)}_component{c}'
    before=json.loads((output/'independent_fits'/f'{stem}_parameters.json').read_text())
    data=pd.read_csv(stage/'code11_vs_gpytorch/code11_training_data.csv',float_precision='round_trip')
    data=data[data.system.eq(system)&data.component_index.eq(c)]
    model=Code11BranchGP.from_fitted_record(data,before)
    x,y=model.model.train_inputs[0],model.model.train_targets
    # The initial independent optimum reached the Code 11 noise floor. Keep that boundary exact.
    if before['likelihood_variance']<=1e-6*(1+1e-6):
        model.model.likelihood.noise=torch.tensor(1e-6,dtype=torch.float64)
        model.model.likelihood.noise_covar.raw_noise.requires_grad_(False)
    if before['white_variance']<1e-20:
        model.model.white.raw_variance.requires_grad_(False)
    params=[p for p in model.model.parameters() if p.requires_grad]
    initial=np.concatenate([p.detach().numpy().ravel() for p in params])
    eye=torch.eye(len(y),dtype=torch.float64)
    best={'loss':np.inf,'x':initial.copy()};rejected=0
    def unpack(values):
        offset=0
        with torch.no_grad():
            for p in params:
                n=p.numel();p.copy_(torch.tensor(values[offset:offset+n],dtype=torch.float64).reshape(p.shape));offset+=n
    def objective(values):
        nonlocal rejected
        unpack(values);model.model.zero_grad()
        try:
            covariance=model.model.rq(x).to_dense()+model.model.white.variance*eye
            covariance=covariance+model.model.likelihood.noise*eye
            factor=torch.linalg.cholesky(covariance)
            whitened=torch.linalg.solve_triangular(factor,y[:,None],upper=False)
            loss=.5*whitened.square().sum()+factor.diag().log().sum()+.5*len(y)*np.log(2*np.pi)
            loss.backward();gradient=np.concatenate([p.grad.numpy().ravel() for p in params]);value=float(loss.detach())
            if not np.isfinite(value) or not np.isfinite(gradient).all():raise ValueError('Nonfinite proposal')
            if value<best['loss']:best.update(loss=value,x=values.copy())
            return value,gradient
        except (RuntimeError,ValueError):
            rejected+=1;return np.inf,np.zeros_like(values)
    attempts=[]
    for alpha_start in (before['alpha'],1.0,100.0,1e4,1e6):
        unpack(initial)
        model.model.rq.base_kernel.alpha=torch.tensor(alpha_start,dtype=torch.float64)
        start=np.concatenate([p.detach().numpy().ravel() for p in params])
        result=minimize(objective,start,jac=True,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-9,'maxiter':2000,'maxls':50})
        attempts.append({'alpha_start':alpha_start,'success':bool(result.success),'loss':float(result.fun) if np.isfinite(result.fun) else None,'message':str(result.message),'iterations':int(result.nit)})
    unpack(best['x']);model.model.eval();model.model.prediction_strategy=None
    model.optimization_record={'mode':'Continuation of independent fit; no Code 11 hyperparameter initialization; tighter marginal-likelihood optimization',
        'optimizer_success':bool(result.success),'optimizer_message':str(result.message),'n_iterations':int(result.nit),
        'n_rejected_proposals':rejected,'negative_log_marginal_likelihood':best['loss'],
        'noise_floor_handling':'Noise at numerical floor fixed exactly at Code 11 1e-6; negligible White parameter frozen',
        'initial_nll':before['optimization']['negative_log_marginal_likelihood'],'alpha_initialization_attempts':attempts}
    grid=pd.read_csv(stage/'code11_vs_gpytorch'/f'{stem}_contours.csv',float_precision='round_trip')
    query=np.column_stack((grid.x_i if c==0 else 1-grid.x_i,grid.T_K))
    mean,sd=model.predict_ln(query);rmse=float(np.sqrt(np.mean((mean-grid.code11_ln_gamma_mean.to_numpy())**2)))
    destination=output/'independent_refinement';destination.mkdir(exist_ok=True)
    record=model.parameter_record();record['contour_RMSE']=rmse
    (destination/f'{stem}_parameters.json').write_text(json.dumps(record,indent=2))
    torch.save({'state_dict':model.model.state_dict(),'train_x':x,'train_y':y},destination/f'{stem}.pt')
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',type=Path);parser.add_argument('output',type=Path);parser.add_argument('system');parser.add_argument('component',type=int)
    args=parser.parse_args();run(args.stage,args.output,args.system,args.component)

