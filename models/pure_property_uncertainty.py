"""Correlated Tm/Hfus propagation at fixed mixture temperature and GP kernels."""
import numpy as np
import torch
from data_processing.calculate_activity_coefficients import R_GAS
from models.melting_point_uncertainty import R_PHASE


def response_moments(a, b, c, mean_tm, sd_tm, sd_h):
    """Exact moments of a*dU+b*dH+c*dU*dH, U=1/Tm, independent H and Tm.

    Tm is positive lognormal matched to arithmetic mean and SD; H has its
    recorded arithmetic mean and variance. Inputs may be scalars or arrays.
    The three nonnegative variance terms are an orthogonal decomposition.
    """
    cv2 = (sd_tm/mean_tm)**2
    mean_du = cv2/mean_tm
    var_u = ((1+cv2)*sd_tm/mean_tm**2)**2
    vt = np.asarray(a)**2*var_u
    vh = (np.asarray(b)+np.asarray(c)*mean_du)**2*sd_h**2
    vi = np.asarray(c)**2*var_u*sd_h**2
    return dict(mean_shift=np.asarray(a)*mean_du, Tm_variance=vt,
                Hfus_variance=vh, interaction_variance=vi, variance=vt+vh+vi)


class PurePropertyResponse:
    """Exact conditional mean response; experimental targets move together.

    Virtual gamma=1 labels remain zero. No per-observation independent noise
    is injected and hyperparameters/anchor input locations are not refitted.
    """
    def __init__(self, gp, properties):
        self.gp, self.weights = gp, None
        coefficients = []
        for row in gp.frame.itertuples(index=False):
            if row.data_role == 'virtual_pure_endpoint':
                coefficients.append([0., 0., 0.])
                continue
            p = properties[(row.system, int(row.component_index))]
            t, h = p['Tm_std_applied'], p['Hfus_std_applied']
            coefficients.append([p['Hfus_J_per_mol']/R_GAS if t else 0.,
                (1/p['Tm_K']-1/row.T_K)/R_GAS if h else 0.,
                1/R_GAS if t and h else 0.])
        self.coefficients = torch.tensor(coefficients, dtype=torch.float64)

    def predict(self, values, partner_key, descriptor):
        gp = self.gp
        task = gp.add_unseen_task(partner_key, descriptor)
        query = torch.tensor(np.column_stack((np.asarray(values, dtype=float),
            np.full(len(values), task), np.full(len(values), gp.scale_descriptor(descriptor)))), dtype=torch.float64)
        results = []
        with torch.no_grad():
            x, factor, scale, central_weights, jitter = gp.conditioning('full')
            if self.weights is None:
                self.weights = torch.cholesky_solve(self.coefficients/scale[:,None], factor)/scale[:,None]
            weights = torch.cat((central_weights[:,None], self.weights), dim=1)
            for chunk in query.split(4096):
                results.append((gp.kernel(chunk,x).to_dense()@weights).numpy())
        values = np.concatenate(results)
        return values[:,0], values[:,1:]


def solve_sampled_branch(x1, component, temperature_grid, mean_grid, response_grid,
                         central_tm, central_h, sampled_tm, sampled_h):
    """Nearest-root continuation, perturbing both target response and SLE."""
    sampled_tm, sampled_h = np.broadcast_arrays(sampled_tm, sampled_h)
    count, nx = len(sampled_tm), len(x1)
    curves = np.full((count,nx),np.nan)
    roots_count = np.zeros((count,nx),dtype=int)
    curves[:,-1 if component==0 else 0] = sampled_tm
    du, dh = 1/sampled_tm-1/central_tm, sampled_h-central_h
    previous = np.asarray(sampled_tm).copy()
    order = range(nx-2,0,-1) if component==0 else range(1,nx-1)
    for index in order:
        xi = x1[index] if component==0 else 1-x1[index]
        baseline = mean_grid[index-1]+np.log(xi)-central_h/R_PHASE*(1/central_tm-1/temperature_grid)
        a, b, c = response_grid[index-1].T
        residual = baseline[None,:]+du[:,None]*a+dh[:,None]*b+(du*dh)[:,None]*c
        residual -= ((sampled_h/sampled_tm-central_h/central_tm)[:,None]
                     -dh[:,None]/temperature_grid[None,:])/R_PHASE
        left,right = residual[:,:-1],residual[:,1:]
        bracket = np.isfinite(left)&np.isfinite(right)&(left*right<=0)
        roots_count[:,index] = bracket.sum(axis=1)
        denominator = right-left
        candidate = np.full_like(left,np.nan)
        np.divide(left*np.diff(temperature_grid)[None,:],denominator,
                  out=candidate,where=bracket&(denominator!=0))
        candidate = temperature_grid[:-1][None,:]-candidate
        candidate = np.where(bracket&(left==0),temperature_grid[:-1][None,:],candidate)
        candidate = np.where(bracket&(right==0),temperature_grid[1:][None,:],candidate)
        distance = np.where(np.isfinite(candidate),np.abs(candidate-previous[:,None]),np.inf)
        selected = distance.argmin(axis=1)
        valid = np.isfinite(distance[np.arange(count),selected])
        curves[valid,index] = candidate[np.arange(count)[valid],selected[valid]]
        previous[valid] = curves[valid,index]
    return curves, roots_count
