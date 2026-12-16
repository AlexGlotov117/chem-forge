"""Direct-temperature likelihood and constrained enthalpy profiles for option 1.

Separate from the preserved implementation. The closed-form liquidus solve is
exact for the composition/identity-only direct activity GP used here.
"""
import time
import numpy as np
import torch
from scipy.linalg import null_space
from scipy.optimize import least_squares
from models.joint_pure_activity_gp import JointPureActivityGP, D
from models.hybrid_gp_nrtl import R

class TemperatureLikelihoodJointGP(JointPureActivityGP):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not self.is_direct or self.uses_T:
            raise ValueError('Analytic temperature likelihood requires direct ln-gamma with no T input')

    def branch_temperatures_tensor(self,z):
        tm,hh=self._pure_tensor(z[None,:])
        _,logs=self._predict_tensor(z[None,:],self.x,self.T,self.pair_i,self.pair_j)
        own=torch.stack((self.x,1-self.x),dim=-1).clamp_min(1e-12)
        ids=torch.stack((self.pair_i,self.pair_j),dim=-1)
        denominator=1/tm[0,ids]-R/hh[0,ids]*(torch.log(own)+logs[0])
        # Linear reciprocal continuation below the declared solver domain keeps
        # trial optimizer steps finite. It is not used to accept invalid roots.
        floor=1/5000.
        reciprocal=1/denominator.clamp_min(floor)
        extension=5000.+(floor-denominator)/(floor*floor)
        return torch.where(denominator>=floor,reciprocal,extension),denominator

    def _data_residual(self,z):
        branch,_=self.branch_temperatures_tensor(z)
        index=torch.arange(len(self.frame))
        own=(branch[index,self.components]-self.T)/self.sigma
        if not self.phase_factor:return own
        foreign=(branch[index,1-self.components]-self.T)/self.sigma
        # Soft branch identity: the other solid's liquidus must be below Tobs.
        phase=torch.sqrt((-2*torch.special.log_ndtr(-foreign)).clamp_min(1e-14))
        return torch.cat((own,phase))

    def fit(self,max_nfev=350):
        super().fit(max_nfev=max_nfev)
        with torch.enable_grad():
            branch,den=self.branch_temperatures_tensor(torch.tensor(self.map,dtype=D))
        self.record.update(likelihood='Gaussian error on analytically solved own-solid liquidus temperature; other-solid temperature undersaturation probit',
            root_equation='T=1/[1/Tm-R/Hfus*(log(x_i)+lnGamma_i(x,pair))]',
            residual_continuation='Linear reciprocal continuation below denominator 1/5000 K^-1 during optimizer trial steps only; accepted-state counts disclosed',
            final_training_branches_outside_root_domain=int(((den<1/5000.)|(branch<1.)).sum().detach()),
            exact_temperature_likelihood=True)
        return self


def fit_enthalpy_profile(model,property_index,value,max_nfev=350):
    """Fix one physical property exactly; retain its prior penalty, refit nuisances.

    Orthogonal coordinates enforce L[row] z_pure = log(value)-mu[row].
    No pseudo-observation or tiny-variance approximation is introduced.
    """
    n=len(model.initial);a=np.zeros(n);a[model.latent_count:]=model.pure_L[property_index]
    target=np.log(value)-model.pure_log_mean[property_index]
    z0=a*target/(a@a);N=null_space(a[None,:]);cache={}
    def full(u):return torch.tensor(z0,dtype=D)+torch.tensor(N,dtype=D)@u
    def evaluate(u):
        if 'u' not in cache or not np.array_equal(u,cache['u']):
            v=torch.tensor(u,dtype=D,requires_grad=True)
            res=model._residual(full(v));J=torch.autograd.functional.jacobian(lambda q:model._residual(full(q)),v,vectorize=True)
            cache.update(u=u.copy(),r=res.detach().numpy(),J=J.detach().numpy())
        return cache
    trials=[];start=time.perf_counter()
    for label,initial in [('unrestricted_MAP',N.T@(model.map-z0)),('prior_projection',np.zeros(N.shape[1]))]:
        cache.clear()
        fit=least_squares(lambda u:evaluate(u)['r'],initial,jac=lambda u:evaluate(u)['J'],max_nfev=max_nfev,x_scale='jac',ftol=1e-7,xtol=1e-7,gtol=1e-6)
        trials.append((fit.cost,label,fit))
    _,label,fit=min(trials,key=lambda a:a[0]);z=z0+N@fit.x
    data=model._data_residual(torch.tensor(z,dtype=D)).detach().numpy();nobs=len(model.frame)
    with torch.enable_grad():bt,den=model.branch_temperatures_tensor(torch.tensor(z,dtype=D))
    branch=bt.detach().numpy();own=branch[np.arange(nobs),model.frame.component_index.to_numpy(int)]
    logs=model.pure_log_mean+model.pure_L@z[model.latent_count:]
    result=dict(fixed_Hfus_J_per_mol=float(value),success=bool(fit.success),message=str(fit.message),nfev=int(fit.nfev),objective=float(fit.cost),
        temperature_half_chi2=float(.5*(data[:nobs]@data[:nobs])),phase_half_deviance=float(.5*(data[nobs:]@data[nobs:])),
        activity_prior_half_penalty=float(.5*(z[:model.latent_count]@z[:model.latent_count])),pure_prior_half_penalty=float(.5*(z[model.latent_count:]@z[model.latent_count:])),
        training_branch_RMSE_K=float(np.sqrt(np.mean((own-model.frame.T_K.to_numpy())**2))),
        urea_Tm_K=float(np.exp(logs[property_index-1])),constraint_error_J_per_mol=float(np.exp(logs[property_index])-value),
        invalid_training_branch_count=int(((den<1/5000.)|(bt<1.)).sum().detach()),best_start=label,
        seconds=time.perf_counter()-start,starts=[dict(label=l,cost=float(f.cost),success=bool(f.success)) for _,l,f in trials])
    return result,z
