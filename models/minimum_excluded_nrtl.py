"""NRTL residual that also supports removing every unassigned minimum."""
import torch
import numpy as np
import shutil,json
from scipy.optimize import least_squares
from models.uncertain_nrtl_sle import UncertainNRTL,torch_log_gamma,R
class MinimumExcludedNRTL(UncertainNRTL):
    def residual(self,z):
        if self.unknown_rows:return super().residual(z)
        own,f=self.evaluate(z,self.own,True)
        system,key,c,x=self.other;tm,h=self.pure(z)
        params=z[:2*len(self.systems)].reshape(-1,2)[system]
        a=torch.where(c==0,params[:,0],params[:,1]);b=torch.where(c==0,params[:,1],params[:,0])
        foreign=torch.log(x)+torch_log_gamma(x,own,a,b,self.alpha,self.law)+h[key]/R*(1/own-1/tm[key])
        label=torch.sqrt((-2*torch.special.log_ndtr(-foreign*R*own**2/h[key])).clamp_min(1e-14))
        return torch.cat(((own-self.y)/self.sd,label,z[:2*len(self.systems)]/5.,z[self.source_indices],100*f))

    def polish_if_needed(self,path):
        if self.fit_record['selected_optimizer_success'] or self.fit_record.get('selected_refinement_attempted'):return
        archive=path/'before_selected_refinement';archive.mkdir(exist_ok=True)
        for name in ['fit.json','nrtl_posterior.npz']:
            if (path/name).exists():shutil.copy2(path/name,archive/name)
        cache={}
        def evaluate(v):
            if 'x' not in cache or not np.array_equal(cache['x'],v):
                z=torch.tensor(v,dtype=torch.float64,requires_grad=True)
                residual=self.residual(z)
                jac=torch.autograd.functional.jacobian(self.residual,z,vectorize=True).detach().numpy()
                cache.update(x=v.copy(),r=residual.detach().numpy(),jac=jac)
            return cache
        bounds=np.asarray(self.bounds)
        fit=least_squares(lambda v:evaluate(v)['r'],self.map,jac=lambda v:evaluate(v)['jac'],
            bounds=(bounds[:,0],bounds[:,1]),method='trf',tr_solver='lsmr',x_scale='jac',
            max_nfev=600,ftol=1e-8,xtol=1e-8,gtol=1e-6,tr_options=dict(regularize=True,maxiter=300))
        value=float(.5*np.sum(fit.fun**2))
        attempt=dict(start='selected_solution_refinement',success=bool(fit.success),message=str(fit.message),
            objective=value,evaluations=int(fit.nfev),optimality=float(fit.optimality),parameters=fit.x.tolist())
        self.fit_record['attempts'].append(attempt);self.fit_record['selected_refinement_attempted']=True
        if value<=self.fit_record['objective']:
            self.map=fit.x;self.fit_record['objective']=value;self.fit_record['selected_optimizer_success']=bool(fit.success)
            jac=evaluate(self.map)['jac'];v,q=np.linalg.eigh(jac.T@jac);floor=1e-8
            self.covariance=(q/np.maximum(v,floor))@q.T
            self.fit_record['information_minimum_eigenvalue']=float(v.min())
            self.fit_record['information_floored_eigenvalues']=int((v<floor).sum())
        self.draw_cache=None;self.save(path)
        print('SELECTED REFINEMENT',self.law,value,fit.success,fit.nfev,flush=True)
