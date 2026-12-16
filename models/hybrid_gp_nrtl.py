"""Nonlinear latent Gaussian NRTL/direct-activity models fitted through SLE.

Finite-rank RBF priors, MAP fitting and a local Gauss--Newton Gaussian
approximation. This is neither MCMC nor variational inference. One binary
system per instance; source pure variables are shared between its two branches.
"""
import time
import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares
DTYPE=torch.float64
R=8.31446261815324
METHODS=('constant_tau','constant_energy','quadratic_energy','gp_T','direct_GP_x','direct_GP_xT')

def nrtl_ln_gamma(x,tau12,tau21,alpha=.3):
    """Both activities for composition-independent tau at a given temperature."""
    lx=torch.log(x);ly=torch.log1p(-x)
    g12=-alpha*tau12;g21=-alpha*tau21
    d21=torch.logaddexp(lx,ly+g21);d12=torch.logaddexp(ly,lx+g12)
    l1=tau21*torch.exp(2*(ly+g21-d21))+tau12*torch.exp(2*ly+g12-2*d12)
    l2=tau12*torch.exp(2*(lx+g12-d12))+tau21*torch.exp(2*lx+g21-2*d21)
    return torch.stack((l1,l2),dim=-1)

def nrtl_dimensionless_ge(x,tau12,tau21,alpha=.3):
    """h=gE/(RT); composition-dependent energies require total differentiation."""
    lx=torch.log(x);ly=torch.log1p(-x)
    g12=-alpha*tau12;g21=-alpha*tau21
    d21=torch.logaddexp(lx,ly+g21);d12=torch.logaddexp(ly,lx+g12)
    return x*(1-x)*(tau21*torch.exp(g21-d21)+tau12*torch.exp(g12-d12))

def activities_from_composition_energies(x,T,energy_function,alpha=.3):
    """Autograd-safe h derivative, including composition-dependent GP energies.

    x must be an interior-composition Tensor and energy_function(x,T) returns
    (...,2) ordered energies in J/mol. Keep T and descriptors fixed in dx.
    """
    if not x.requires_grad:x=x.clone().requires_grad_(True)
    energy=energy_function(x,T);tau=energy/(R*T[...,None])
    h=nrtl_dimensionless_ge(x,tau[...,0],tau[...,1],alpha)
    derivative=torch.autograd.grad(h.sum(),x,create_graph=True)[0]
    logs=torch.stack((h+(1-x)*derivative,h-x*derivative),dim=-1)
    return dict(energies=energy,h=h,ln_gamma=logs,gamma=torch.exp(logs))

class HybridNRTL:
    def __init__(self,frame,pure,method='gp_T',gp_sd=2000.,length_K=100.,n_inducing=6,
                 seed=20261203,energy_sd=10000.,length_x=.3,direct_gp_sd=1.,phase_factor=False):
        if method not in METHODS:raise ValueError('Unknown method '+str(method))
        torch.set_num_threads(1)
        self.frame=pd.DataFrame(frame).copy();self.pure_sources=[dict(p) for p in pure]
        self.method=method;self.gp_sd=float(gp_sd);self.length_K=float(length_K);self.phase_factor=bool(phase_factor)
        self.energy_sd=float(energy_sd);self.length_x=float(length_x);self.direct_gp_sd=float(direct_gp_sd);self.seed=int(seed)
        for column in ['x1','T_K','component_index','sigma_K']:
            if column not in self.frame:raise ValueError('Missing observation column '+column)
        if len(self.pure_sources)!=2:raise ValueError('Supply exactly two ordered pure compounds')
        if (self.frame.sigma_K<=0).any():raise ValueError('Fitting scales must be positive, including any explicit numerical tolerance')
        self.x=torch.as_tensor(self.frame.x1.to_numpy(),dtype=DTYPE)
        self.T=torch.as_tensor(self.frame.T_K.to_numpy(),dtype=DTYPE)
        self.component=torch.as_tensor(self.frame.component_index.to_numpy(),dtype=torch.long)
        self.sigma=torch.as_tensor(self.frame.sigma_K.to_numpy(),dtype=DTYPE)
        self.Tref=float(self.frame.T_K.mean());self.temperature_scale_K=100.
        self.tm_source=np.asarray([p['Tm_K'] for p in self.pure_sources],float)
        self.h_source=np.asarray([p['Hfus_J_per_mol'] for p in self.pure_sources],float)
        self.scale_K=(R*self.T*self.T/torch.as_tensor(self.h_source,dtype=DTYPE)[self.component]).detach()
        low=float(self.frame.T_K.min());high=float(max(self.frame.T_K.max(),self.tm_source.max()))
        if high-low<1.:high=low+1.
        self.temperature_support_K=[low,high];self.inducing=None;self.inverse_cholesky_transpose=None
        if method=='gp_T':
            self.inducing=torch.linspace(low,high,int(n_inducing),dtype=DTYPE)[:,None]
            self.lengths=torch.tensor([self.length_K],dtype=DTYPE)
            self.latent_count=2+2*len(self.inducing)
        elif method=='direct_GP_x':
            self.inducing=torch.linspace(0,1,6,dtype=DTYPE)[:,None]
            self.lengths=torch.tensor([self.length_x],dtype=DTYPE);self.latent_count=12
        elif method=='direct_GP_xT':
            xx,tt=torch.meshgrid(torch.linspace(0,1,4,dtype=DTYPE),torch.linspace(low,high,3,dtype=DTYPE),indexing='ij')
            self.inducing=torch.stack((xx.reshape(-1),tt.reshape(-1)),dim=1)
            self.lengths=torch.tensor([self.length_x,self.length_K],dtype=DTYPE);self.latent_count=24
        else:self.latent_count=7 if method=='quadratic_energy' else 2
        self.initial=np.zeros(self.latent_count);self.lower=np.full(self.latent_count,-5.);self.upper=np.full(self.latent_count,5.)
        if method in ['constant_tau','constant_energy','gp_T']:
            self.lower[:2]=-10.;self.upper[:2]=10.
        if method=='quadratic_energy':
            self.lower[:6]=-10.;self.upper[:6]=10.;self.initial[6]=.3;self.lower[6]=.1;self.upper[6]=.6
        if self.inducing is not None:
            K=self._kernel(self.inducing,self.inducing)
            self.kernel_jitter=1e-8
            chol=torch.linalg.cholesky(K+self.kernel_jitter*torch.eye(len(K),dtype=DTYPE))
            self.inverse_cholesky_transpose=torch.linalg.solve_triangular(chol,torch.eye(len(K),dtype=DTYPE),upper=False).T
        else:self.kernel_jitter=0.
        self.property_specs=[]
        for component,p in enumerate(self.pure_sources):
            for field,sdfield in [('Tm_K','Tm_std_K'),('Hfus_J_per_mol','Hfus_std_J_per_mol')]:
                value=float(p[field]);sd=p.get(sdfield)
                supported=sd is not None and np.isfinite(sd) and sd>0
                s=float(np.sqrt(np.log1p((float(sd)/value)**2))) if supported else 0.
                index=len(self.initial) if supported else None
                self.property_specs.append(dict(component=component,field=field,mean=value,sd=float(sd) if supported else None,
                    log_center=float(np.log(value)-.5*s*s),log_scale=s,index=index))
                if supported:
                    self.initial=np.r_[self.initial,0.];self.lower=np.r_[self.lower,-5.];self.upper=np.r_[self.upper,5.]
        self.map=None;self.covariance=None;self.record={};self.data_jacobian=None

    def _kernel(self,a,b):
        delta=(a[...,None,:]-b)/self.lengths
        return torch.exp(-.5*torch.sum(delta*delta,dim=-1))

    def _features(self,query):
        return self._kernel(query,self.inducing)@self.inverse_cholesky_transpose

    def _pure_tensor(self,z):
        n=z.shape[0];tm=[];hh=[]
        for field,output in [('Tm_K',tm),('Hfus_J_per_mol',hh)]:
            for c in [0,1]:
                p=next(p for p in self.property_specs if p['component']==c and p['field']==field)
                v=torch.full((n,),p['mean'],dtype=DTYPE) if p['index'] is None else torch.exp(p['log_center']+p['log_scale']*z[:,p['index']])
                output.append(v)
        return torch.stack(tm,dim=1),torch.stack(hh,dim=1)

    def _predict_tensor(self,z,x,T):
        n=z.shape[0]
        if x.ndim==0:x=x[None]
        if T.ndim==0:T=T[None]
        if x.ndim==1:x=x[None,:].expand(n,-1)
        if T.ndim==1:T=T[None,:].expand(n,-1)
        x,T=torch.broadcast_tensors(x,T)
        # Exact pure-component activities are inserted below; interior evaluation
        # avoids log(0) in the otherwise equivalent closed form.
        interior=x.clamp(1e-10,1-1e-10);nq=x.shape[-1]
        energy=None
        if self.method=='constant_tau':
            tau=(self.energy_sd/(R*self.Tref))*z[:,:2]
            energy=R*T[...,None]*tau[:,None,:]
        elif self.method=='constant_energy':energy=(self.energy_sd*z[:,:2])[:,None,:].expand(n,nq,2)
        elif self.method=='quadratic_energy':
            u=(T-self.Tref)/self.temperature_scale_K
            basis=torch.stack((torch.ones_like(u),u,u*u),dim=-1)
            coeff=self.energy_sd*z[:,:6].reshape(n,2,3)
            energy=torch.einsum('nqk,nck->nqc',basis,coeff)
        elif self.method=='gp_T':
            basis=self._features(T[...,None]);anchor=self._features(torch.tensor([[self.Tref]],dtype=DTYPE))
            basis=basis-anchor
            coeff=z[:,2:self.latent_count].reshape(n,2,-1)
            energy=(self.energy_sd*z[:,:2])[:,None,:]+self.gp_sd*torch.einsum('nqk,nck->nqc',basis,coeff)
        if energy is not None:
            tau=energy/(R*T[...,None])
            alpha=z[:,6,None] if self.method=='quadratic_energy' else .3
            logs=nrtl_ln_gamma(interior,tau[...,0],tau[...,1],alpha)
        else:
            values=[];coeff=z[:,:self.latent_count].reshape(n,2,-1)
            for c in [0,1]:
                own=interior if c==0 else 1-interior
                query=own[...,None] if self.method=='direct_GP_x' else torch.stack((own,T),dim=-1)
                basis=self._features(query)
                value=self.direct_gp_sd*(1-own)*torch.einsum('nqk,nk->nq',basis,coeff[:,c,:])
                values.append(value)
            logs=torch.stack(values,dim=-1)
        logs=torch.stack((torch.where(x==1,torch.zeros_like(x),logs[...,0]),torch.where(x==0,torch.zeros_like(x),logs[...,1])),dim=-1)
        return energy,logs

    def _data_residual(self,z):
        zz=z[None,:];tm,hh=self._pure_tensor(zz)
        _,logs=self._predict_tensor(zz,self.x,self.T)
        own=torch.where(self.component==0,self.x,1-self.x).clamp_min(1e-12)
        index=torch.arange(len(self.frame))
        F=torch.log(own)+logs[0,index,self.component]+hh[0,self.component]/R*(1/self.T-1/tm[0,self.component])
        own_residual=F*self.scale_K/self.sigma
        if not getattr(self,'phase_factor',False):return own_residual
        other=1-self.component
        other_x=1-own
        foreign=torch.log(other_x.clamp_min(1e-12))+logs[0,index,other]+hh[0,other]/R*(1/self.T-1/tm[0,other])
        fixed_other_scale=R*self.T*self.T/torch.as_tensor(self.h_source,dtype=DTYPE)[other]
        phase=torch.sqrt((-2*torch.special.log_ndtr(-foreign*fixed_other_scale/self.sigma)).clamp_min(1e-14))
        return torch.cat((own_residual,phase))

    def _prior_residual(self,z):
        if self.method!='quadratic_energy':return z
        return torch.cat((z[:6],((z[6]-.3)/.2)[None],z[7:]))

    def _residual(self,z):return torch.cat((self._data_residual(z),self._prior_residual(z)))

    def fit(self,initial_energy=None,max_nfev=250):
        start=self.initial.copy()
        if initial_energy is not None:
            ee=np.asarray(initial_energy,float)/self.energy_sd
            if self.method in ['constant_tau','constant_energy','gp_T']:start[:2]=ee
            elif self.method=='quadratic_energy':start[0]=ee[0];start[3]=ee[1]
        start=np.clip(start,self.lower+1e-9,self.upper-1e-9);cache={}
        def evaluate(v):
            if 'x' not in cache or not np.array_equal(v,cache['x']):
                z=torch.tensor(v,dtype=DTYPE,requires_grad=True)
                residual=self._residual(z)
                jac=torch.autograd.functional.jacobian(self._residual,z,vectorize=True)
                cache.update(x=v.copy(),r=residual.detach().numpy(),jac=jac.detach().numpy())
            return cache
        clock=time.perf_counter()
        result=least_squares(lambda z:evaluate(z)['r'],start,jac=lambda z:evaluate(z)['jac'],bounds=(self.lower,self.upper),
            method='trf',x_scale='jac',max_nfev=int(max_nfev),ftol=1e-7,xtol=1e-7,gtol=1e-6)
        self.map=result.x.copy()
        z=torch.tensor(self.map,dtype=DTYPE,requires_grad=True)
        J=evaluate(self.map)['jac'];Jdata=torch.autograd.functional.jacobian(self._data_residual,z,vectorize=True).detach().numpy()
        self.data_jacobian=Jdata
        info=J.T@J;values,vectors=np.linalg.eigh((info+info.T)*.5);floor=1e-9
        self.covariance=(vectors/np.maximum(values,floor))@vectors.T
        s=np.linalg.svd(Jdata,compute_uv=False);tol=(s.max()*1e-6 if len(s) else 0.)
        self.record=dict(method=self.method,success=bool(result.success),message=str(result.message),status=int(result.status),nfev=int(result.nfev),
            objective=float(result.cost),optimality=float(result.optimality),runtime_seconds=time.perf_counter()-clock,
            n_observations=len(self.frame),n_phase_identity_factors=len(self.frame) if getattr(self,'phase_factor',False) else 0,phase_factor=getattr(self,'phase_factor',False),n_parameters=len(self.map),n_latent_parameters=self.latent_count,
            data_jacobian_scope='SLE proxy residuals plus branch-identity probit factors when phase_factor=True; phase factors are inequality information, not additional independent temperature measurements',
            data_jacobian_rank=int((s>tol).sum()),data_jacobian_singular_values=s.tolist(),data_rank_relative_tolerance=1e-6,
            data_effective_degrees_of_freedom=float(np.trace(self.covariance@(Jdata.T@Jdata))),
            information_minimum_eigenvalue=float(values.min()),information_floored_eigenvalues=int((values<floor).sum()),
            at_parameter_bound=bool(np.any(np.isclose(self.map,self.lower,atol=1e-5,rtol=0)) or np.any(np.isclose(self.map,self.upper,atol=1e-5,rtol=0))),
            energy_prior_SD_J_mol=self.energy_sd,gp_prior_SD_J_mol=self.gp_sd if self.method=='gp_T' else None,
            direct_GP_prior_SD_ln_gamma=self.direct_gp_sd if self.method.startswith('direct_GP') else None,
            GP_length_K=self.length_K,GP_length_x=self.length_x,Tref_K=self.Tref,temperature_scale_K=self.temperature_scale_K,
            temperature_support_K=self.temperature_support_K,inducing_points=None if self.inducing is None else self.inducing.tolist(),kernel_jitter=self.kernel_jitter,
            likelihood='Fixed-source Jacobian Kelvin proxy F*R*Tobs^2/Hsource, Gaussian supplied sigma_K; ignores dln(gamma)/dT. Optional other-solid undersaturation probit uses the same sigma_K as label softening, not extra temperature variance. Root-temperature accuracy is evaluated separately.',
            prior='Whitened Gaussian energy/residual GP and supported source-lognormal pure priors; alpha quadratic Gaussian(.3,.2), bounded [.1,.6].',
            uncertainty='Local Gauss-Newton Gaussian around one selected MAP; finite-rank GP, fixed hyperparameters, not MCMC or VI; misses other modes and hyperparameter uncertainty.',
            shared_pure_scope='Within this binary only; separate binary fits do not pool pure-property posterior information across systems.',
            GP_residual_anchor='Energy residual zero at training-mean Tref, keeping joint uncertain constant energy as GP prior mean.',
            finite_rank_note='Inducing feature GP covariance Q; residual k-Q is not added. This is explicitly a finite-rank prior, not exact unrestricted RBF GP inference.')
        return self

    def sample(self,n=64,seed=None):
        if self.map is None:raise ValueError('Fit the model first')
        rng=np.random.default_rng(self.seed if seed is None else seed)
        values,vectors=np.linalg.eigh(self.covariance)
        noise=rng.normal(size=(int(n),len(self.map)))
        draws=self.map+noise@(vectors*np.sqrt(np.maximum(values,0.))).T
        clipped=(draws<self.lower)|(draws>self.upper)
        self.record['sample_parameter_clipping_fraction']=float(clipped.mean())
        self.record['sample_rows_with_clipping_fraction']=float(clipped.any(axis=1).mean())
        return np.clip(draws,self.lower,self.upper)

    def predict(self,x1,T,draws=None):
        raw=self.map if draws is None else np.asarray(draws,float)
        if raw is None:raise ValueError('Fit first or provide latent parameters')
        single=np.asarray(raw).ndim==1
        z=torch.as_tensor(np.atleast_2d(raw),dtype=DTYPE)
        xx=torch.as_tensor(np.asarray(x1,float),dtype=DTYPE);tt=torch.as_tensor(np.asarray(T,float),dtype=DTYPE)
        with torch.no_grad():energy,logs=self._predict_tensor(z,xx,tt)
        ll=logs.numpy();ee=np.full_like(ll,np.nan) if energy is None else energy.numpy()
        with np.errstate(over='ignore',under='ignore'):gg=np.exp(ll)
        result=dict(energies=ee,ln_gamma=ll,gamma=gg)
        return {k:v[0] for k,v in result.items()} if single else result

    def pure_values(self,draws=None):
        raw=self.map if draws is None else np.asarray(draws,float)
        if raw is None:raise ValueError('Fit first or provide latent parameters')
        single=np.asarray(raw).ndim==1
        with torch.no_grad():tm,hh=self._pure_tensor(torch.as_tensor(np.atleast_2d(raw),dtype=DTYPE))
        result=dict(Tm_K=tm.numpy(),Hfus_J_per_mol=hh.numpy())
        return {k:v[0] for k,v in result.items()} if single else result
