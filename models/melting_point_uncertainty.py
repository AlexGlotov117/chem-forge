"""Correlated melting-point target response for a fixed-kernel partner GP."""
import numpy as np
import torch
from data_processing.calculate_activity_coefficients import R_GAS

R_PHASE = 8.31446261815324  # Preserve the existing phase solver constant.


def inverse_temperature_moments(mean, sd):
    cv2 = (float(sd)/float(mean))**2
    return cv2/float(mean), (1+cv2)*float(sd)/float(mean)**2


class MeltingPointResponse:
    """Exact conditional-mean response to 1/Tm at fixed kernel hyperparameters.

    The same pure Tm shifts all inferred experimental ln(gamma) labels for one
    primary. Anchor labels remain zero. No independent per-point noise is added.
    """
    def __init__(self, gp, properties):
        self.gp = gp
        coefficients = []
        for row in gp.frame.itertuples(index=False):
            if row.data_role == 'virtual_pure_endpoint':
                coefficients.append(0.)
            else:
                coefficients.append(float(properties[(row.system,int(row.component_index))]['Hfus_J_per_mol'])/R_GAS)
        self.coefficients = torch.tensor(coefficients,dtype=torch.float64)
        self.weights = None

    def predict(self, values, partner_key, descriptor):
        gp = self.gp
        task = gp.add_unseen_task(partner_key, descriptor)
        query = torch.tensor(np.column_stack((np.asarray(values,dtype=float),
            np.full(len(values),task),np.full(len(values),gp.scale_descriptor(descriptor)))),dtype=torch.float64)
        means, responses = [], []
        with torch.no_grad():
            x,factor,scale,central_weights,jitter = gp.conditioning('full')
            if self.weights is None:
                self.weights = torch.cholesky_solve((self.coefficients/scale)[:,None],factor).squeeze(-1)/scale
            joint_weights = torch.stack((central_weights,self.weights),dim=1)
            for chunk in query.split(4096):
                result = (gp.kernel(chunk,x).to_dense()@joint_weights).numpy()
                means.append(result[:,0]); responses.append(result[:,1])
        return np.concatenate(means),np.concatenate(responses)


def solve_sampled_branch(x1, component, temperature_grid, mean_grid, response_grid,
                         central_Tm, Hfus, sampled_Tm):
    """Same nearest-root continuation as the benchmark, without hiding failures."""
    count, nx = len(sampled_Tm),len(x1)
    curves = np.full((count,nx),np.nan)
    roots_count = np.zeros((count,nx),dtype=int)
    curves[:,-1 if component==0 else 0] = sampled_Tm
    inverse_delta = 1/np.asarray(sampled_Tm)-1/central_Tm
    previous = np.asarray(sampled_Tm).copy()
    order = range(nx-2,0,-1) if component==0 else range(1,nx-1)
    for index in order:
        xi = x1[index] if component==0 else 1-x1[index]
        baseline = mean_grid[index-1]+np.log(xi)-Hfus/R_PHASE*(1/central_Tm-1/temperature_grid)
        residual = baseline[None,:]+inverse_delta[:,None]*(response_grid[index-1][None,:]-Hfus/R_PHASE)
        left,right = residual[:,:-1],residual[:,1:]
        bracket = np.isfinite(left)&np.isfinite(right)&(left*right<=0)
        roots_count[:,index] = bracket.sum(axis=1)
        denominator = right-left
        candidate = np.full_like(left,np.nan)
        np.divide(left*(temperature_grid[1:]-temperature_grid[:-1])[None,:],denominator,
                  out=candidate,where=bracket&(denominator!=0))
        candidate = temperature_grid[:-1][None,:]-candidate
        candidate = np.where(bracket&(left==0),temperature_grid[:-1][None,:],candidate)
        candidate = np.where(bracket&(right==0),temperature_grid[1:][None,:],candidate)
        distance = np.where(np.isfinite(candidate),np.abs(candidate-previous[:,None]),np.inf)
        selected = distance.argmin(axis=1)
        valid = np.isfinite(distance[np.arange(count),selected])
        curves[valid,index] = candidate[np.arange(count)[valid],selected[valid]]
        previous[valid] = curves[valid,index]
    return curves,roots_count
