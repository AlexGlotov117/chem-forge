"""Exploratory global ordered GP--NRTL energy/descriptor models.

All ordered compound pairs use one scalar latent GP. Composition-dependent
energies enter an excess Gibbs energy that is fully differentiated; conventional
NRTL gamma equations are not used for composition-varying energies.
"""
import time
import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares
from models.composition_pair_activity_gp import molecular_fingerprints
from models.hybrid_gp_nrtl import R,DTYPE,nrtl_dimensionless_ge
METHODS=('energy_descriptor','composition_descriptor','composition_temperature_descriptor',
         'direct_activity_descriptor','direct_activity_temperature_descriptor')

class GlobalHybridNRTL:
    def __init__(self,frame,pure_dict,pairs,method='composition_descriptor',gp_sd=2000.,energy_sd=10000.,
                 length_x=.3,length_K=100.,length_chem=1.,direct_gp_sd=1.,seed=20261203,phase_factor=False):
        if method not in METHODS:raise ValueError('Unknown global method '+str(method))
        torch.set_num_threads(1)
        self.frame=pd.DataFrame(frame).copy();self.pure_sources={str(k):dict(v) for k,v in pure_dict.items()}
        self.pairs={str(k):tuple(v) for k,v in pairs.items()};self.method=method;self.phase_factor=bool(phase_factor)
        self.gp_sd=float(gp_sd);self.energy_sd=float(energy_sd);self.direct_gp_sd=float(direct_gp_sd)
        self.length_x=float(length_x);self.length_K=float(length_K);self.length_chem=float(length_chem);self.seed=int(seed)
        self.is_direct=method.startswith('direct_activity')
        self.uses_x=method!='energy_descriptor';self.uses_T='temperature' in method
        for column in ['system','x1','T_K','component_index','sigma_K']:
            if column not in self.frame:raise ValueError('Missing observation column '+column)
        if (self.frame.sigma_K<=0).any():raise ValueError('All numerical fitting scales must be positive')
        self.keys=sorted(self.pure_sources);self.key_ids={k:i for i,k in enumerate(self.keys)}
        self.fingerprints=molecular_fingerprints(self.keys)
        distance=np.maximum(np.sum(self.fingerprints**2,axis=1)[:,None]+np.sum(self.fingerprints**2,axis=1)[None,:]-2*self.fingerprints@self.fingerprints.T,0.)
        self.chemical_similarity=torch.as_tensor(np.exp(-.5*distance/self.length_chem**2),dtype=DTYPE)
        self.fingerprint_collisions=[(self.keys[i],self.keys[j]) for i in range(len(self.keys)) for j in range(i) if np.array_equal(self.fingerprints[i],self.fingerprints[j])]
        systems=sorted(self.frame.system.unique());ordered=set()
        for system in systems:
            a,b=self.pairs[system];ordered.add((self.key_ids[a],self.key_ids[b]));ordered.add((self.key_ids[b],self.key_ids[a]))
        anchors=[(.2,.25),(.6,.5),(1.,.75)] if self.uses_x else [(0.,.5)]
        tq=np.quantile(self.frame.T_K.to_numpy(),[.25,.5,.75]);tmid=float(self.frame.T_K.mean())
        nodes=[]
        for a,b in sorted(ordered):
            for x,q in anchors:
                T=float(tq[{.25:0,.5:1,.75:2}[q]]) if self.uses_T else tmid
                nodes.append((a,b,x,T))
        self.inducing_pair_i=torch.as_tensor([v[0] for v in nodes],dtype=torch.long)
        self.inducing_pair_j=torch.as_tensor([v[1] for v in nodes],dtype=torch.long)
        self.inducing_x=torch.as_tensor([v[2] for v in nodes],dtype=DTYPE)
        self.inducing_T=torch.as_tensor([v[3] for v in nodes],dtype=DTYPE)
        self.n_inducing=len(nodes);self.mean_count=0 if self.is_direct else 1
        self.latent_count=self.mean_count+self.n_inducing
        K=self._kernel(self.inducing_x,self.inducing_T,self.inducing_pair_i,self.inducing_pair_j)
        self.kernel_jitter=1e-8
        L=torch.linalg.cholesky(K+self.kernel_jitter*torch.eye(self.n_inducing,dtype=DTYPE))
        self.inverse_cholesky_transpose=torch.linalg.solve_triangular(L,torch.eye(self.n_inducing,dtype=DTYPE),upper=False).T
        self.initial=np.zeros(self.latent_count);self.lower=np.full(self.latent_count,-5.);self.upper=np.full(self.latent_count,5.)
        if not self.is_direct:self.lower[0]=-10.;self.upper[0]=10.
        self.property_specs=[]
        for key in self.keys:
            p=self.pure_sources[key]
            for field,sdfield in [('Tm_K','Tm_std_K'),('Hfus_J_per_mol','Hfus_std_J_per_mol')]:
                value=float(p[field]);sd=p.get(sdfield);supported=sd is not None and np.isfinite(sd) and sd>0
                s=float(np.sqrt(np.log1p((float(sd)/value)**2))) if supported else 0.
                index=len(self.initial) if supported else None
                self.property_specs.append(dict(key=key,field=field,mean=value,sd=float(sd) if supported else None,
                    log_center=float(np.log(value)-.5*s*s),log_scale=s,index=index))
                if supported:
                    self.initial=np.r_[self.initial,0.];self.lower=np.r_[self.lower,-5.];self.upper=np.r_[self.upper,5.]
        self.x=torch.as_tensor(self.frame.x1.to_numpy(),dtype=DTYPE)
        self.T=torch.as_tensor(self.frame.T_K.to_numpy(),dtype=DTYPE)
        self.components=torch.as_tensor(self.frame.component_index.to_numpy(),dtype=torch.long)
        self.sigma=torch.as_tensor(self.frame.sigma_K.to_numpy(),dtype=DTYPE)
        pair_i=[self.key_ids[self.pairs[s][0]] for s in self.frame.system]
        pair_j=[self.key_ids[self.pairs[s][1]] for s in self.frame.system]
        self.pair_i=torch.as_tensor(pair_i,dtype=torch.long);self.pair_j=torch.as_tensor(pair_j,dtype=torch.long)
        self.solid_ids=torch.where(self.components==0,self.pair_i,self.pair_j)
        hsrc=torch.as_tensor([self.pure_sources[k]['Hfus_J_per_mol'] for k in self.keys],dtype=DTYPE)
        self.scale_K=(R*self.T*self.T/hsrc[self.solid_ids]).detach()
        self.map=None;self.covariance=None;self.record={};self.data_jacobian=None

    def _kernel(self,x,T,i,j):
        chemical=self.chemical_similarity[i[...,None],self.inducing_pair_i]*self.chemical_similarity[j[...,None],self.inducing_pair_j]
        value=chemical
        if self.uses_x:value=value*torch.exp(-.5*((x[...,None]-self.inducing_x)/self.length_x)**2)
        if self.uses_T:value=value*torch.exp(-.5*((T[...,None]-self.inducing_T)/self.length_K)**2)
        return value

    def _features(self,x,T,i,j):return self._kernel(x,T,i,j)@self.inverse_cholesky_transpose

    def _ordered(self,z,x,T,i,j):
        features=self._features(x,T,i,j)
        value=torch.einsum('nqm,nm->nq',features,z[:,self.mean_count:self.latent_count])
        if self.is_direct:return self.direct_gp_sd*(1-x)*value
        return self.energy_sd*z[:,0,None]+self.gp_sd*value

    def _pure_tensor(self,z):
        tm=[];hh=[];n=len(z)
        for field,out in [('Tm_K',tm),('Hfus_J_per_mol',hh)]:
            for key in self.keys:
                p=next(p for p in self.property_specs if p['key']==key and p['field']==field)
                value=torch.full((n,),p['mean'],dtype=DTYPE) if p['index'] is None else torch.exp(p['log_center']+p['log_scale']*z[:,p['index']])
                out.append(value)
        return torch.stack(tm,dim=1),torch.stack(hh,dim=1)

    def _predict_tensor(self,z,x,T,i,j):
        n=len(z)
        if x.ndim==0:x=x[None]
        if T.ndim==0:T=T[None]
        if x.ndim==1:x=x[None,:].expand(n,-1)
        if T.ndim==1:T=T[None,:].expand(n,-1)
        x,T=torch.broadcast_tensors(x,T)
        if i.ndim==0:i=i.expand(x.shape[-1])
        if j.ndim==0:j=j.expand(x.shape[-1])
        if i.ndim==1:i=i[None,:].expand(n,-1)
        if j.ndim==1:j=j[None,:].expand(n,-1)
        # x is a query coordinate, not an inferred nuisance variable. Its gradient
        # must remain enabled even during prediction to include the GP chain rule.
        interior=x.clamp(1e-10,1-1e-10)
        if not interior.requires_grad:interior=interior.clone().requires_grad_(True)
        forward=self._ordered(z,interior,T,i,j);reverse=self._ordered(z,1-interior,T,j,i)
        if self.is_direct:
            energy=None;logs=torch.stack((forward,reverse),dim=-1)
        else:
            energy=torch.stack((forward,reverse),dim=-1)
            tau=energy/(R*T[...,None])
            h=nrtl_dimensionless_ge(interior,tau[...,0],tau[...,1],.3)
            derivative=torch.autograd.grad(h.sum(),interior,create_graph=True)[0]
            logs=torch.stack((h+(1-interior)*derivative,h-interior*derivative),dim=-1)
        identical=i==j
        logs=torch.where(identical[...,None],torch.zeros_like(logs),logs)
        logs=torch.stack((torch.where(x==1,torch.zeros_like(x),logs[...,0]),torch.where(x==0,torch.zeros_like(x),logs[...,1])),dim=-1)
        if energy is not None:energy=torch.where(identical[...,None],torch.zeros_like(energy),energy)
        return energy,logs

    def _data_residual(self,z):
        zz=z[None,:];tm,hh=self._pure_tensor(zz)
        _,logs=self._predict_tensor(zz,self.x,self.T,self.pair_i,self.pair_j)
        own=torch.where(self.components==0,self.x,1-self.x).clamp_min(1e-12)
        index=torch.arange(len(self.frame))
        F=torch.log(own)+logs[0,index,self.components]+hh[0,self.solid_ids]/R*(1/self.T-1/tm[0,self.solid_ids])
        own_residual=F*self.scale_K/self.sigma
        if not getattr(self,'phase_factor',False):return own_residual
        other_component=1-self.components
        other_ids=torch.where(self.components==0,self.pair_j,self.pair_i)
        other_x=1-own
        foreign=torch.log(other_x.clamp_min(1e-12))+logs[0,index,other_component]+hh[0,other_ids]/R*(1/self.T-1/tm[0,other_ids])
        hsrc=torch.as_tensor([self.pure_sources[k]['Hfus_J_per_mol'] for k in self.keys],dtype=DTYPE)
        fixed_other_scale=R*self.T*self.T/hsrc[other_ids]
        phase=torch.sqrt((-2*torch.special.log_ndtr(-foreign*fixed_other_scale/self.sigma)).clamp_min(1e-14))
        return torch.cat((own_residual,phase))

    def _residual(self,z):return torch.cat((self._data_residual(z),z))

    def fit(self,max_nfev=200):
        cache={}
        def evaluate(v):
            if 'x' not in cache or not np.array_equal(v,cache['x']):
                z=torch.tensor(v,dtype=DTYPE,requires_grad=True)
                r=self._residual(z)
                jac=torch.autograd.functional.jacobian(self._residual,z,vectorize=True)
                cache.update(x=v.copy(),r=r.detach().numpy(),jac=jac.detach().numpy())
            return cache
        clock=time.perf_counter()
        result=least_squares(lambda v:evaluate(v)['r'],self.initial.copy(),jac=lambda v:evaluate(v)['jac'],bounds=(self.lower,self.upper),
            method='trf',x_scale='jac',max_nfev=int(max_nfev),ftol=1e-7,xtol=1e-7,gtol=1e-6)
        self.map=result.x.copy();J=evaluate(self.map)['jac']
        z=torch.tensor(self.map,dtype=DTYPE,requires_grad=True)
        Jdata=torch.autograd.functional.jacobian(self._data_residual,z,vectorize=True).detach().numpy();self.data_jacobian=Jdata
        info=J.T@J;ev,vec=np.linalg.eigh((info+info.T)*.5);floor=1e-9
        self.covariance=(vec/np.maximum(ev,floor))@vec.T
        singular=np.linalg.svd(Jdata,compute_uv=False);tol=singular.max()*1e-6 if len(singular) else 0.
        self.record=dict(method=self.method,success=bool(result.success),message=str(result.message),status=int(result.status),nfev=int(result.nfev),
            objective=float(result.cost),optimality=float(result.optimality),runtime_seconds=time.perf_counter()-clock,
            n_observations=len(self.frame),n_phase_identity_factors=len(self.frame) if getattr(self,'phase_factor',False) else 0,phase_factor=getattr(self,'phase_factor',False),n_training_systems=int(self.frame.system.nunique()),n_parameters=len(self.map),n_latent_parameters=self.latent_count,
            n_inducing=self.n_inducing,inducing_rule='Training ordered pairs times x [.2,.6,1]; T version pairs these with global training T quartiles, not a full x-T product. Energy-only uses one point per ordered pair.',
            inducing_points=[dict(key_i=self.keys[int(a)],key_j=self.keys[int(b)],own_x=float(x),T_K=float(t)) for a,b,x,t in zip(self.inducing_pair_i,self.inducing_pair_j,self.inducing_x,self.inducing_T)],
            data_jacobian_scope='SLE proxy residuals plus branch-identity probit factors when phase_factor=True; inequality information is not an additional independent temperature observation',
            data_jacobian_rank=int((singular>tol).sum()),data_jacobian_singular_values=singular.tolist(),data_rank_relative_tolerance=1e-6,
            data_effective_degrees_of_freedom=float(np.trace(self.covariance@(Jdata.T@Jdata))),
            information_minimum_eigenvalue=float(ev.min()),information_floored_eigenvalues=int((ev<floor).sum()),
            at_parameter_bound=bool(np.any(np.isclose(self.map,self.lower,atol=1e-5,rtol=0)) or np.any(np.isclose(self.map,self.upper,atol=1e-5,rtol=0))),
            fingerprint='L2-normalized Morgan count fingerprint, radius2, 1024 bins, chirality, full salt fragments; one ordered universal GP.',
            fingerprint_collision_pairs=self.fingerprint_collisions,
            energy_mean_prior_SD_J_mol=self.energy_sd,energy_GP_prior_SD_J_mol=None if self.is_direct else self.gp_sd,
            direct_GP_prior_SD_ln_gamma=self.direct_gp_sd if self.is_direct else None,length_x=self.length_x,length_K=self.length_K,length_chem=self.length_chem,
            kernel_jitter=self.kernel_jitter,alpha_fixed=.3,
            thermodynamic_construction='GE-derived total composition derivative, including both ordered GP energy derivatives' if not self.is_direct else 'Direct ordered ln-gamma GP; pure limit exact, Gibbs-Duhem not guaranteed',
            likelihood='Same fixed-source-Jacobian Kelvin SLE proxy as stage1: F*R*Tobs^2/Hsource, sigma_K supplied; ignores dln(gamma)/dT and is not exact solved-temperature likelihood. Optional other-solid undersaturation probit uses the same sigma_K as label softening, not extra physical variance.',
            pure_uncertainty='One source-lognormal latent per supported pure property and canonical compound, shared across training mixtures and queries; no-SD values fixed. Supplied heldout pure values/spreads allowed; no heldout mixture SLE data used.',
            prior='One Gaussian global constant-energy mean N(0,10000 J/mol)^2 plus zero-mean whitened GP; direct activity has zero mean. Supported pure property z priors standard normal.',
            uncertainty='Local one-mode Gauss-Newton Gaussian with fixed hyperparameters; finite-rank prior Q, no k-Q residual, no MCMC/VI; conditional approximation can understate uncertainty at unseen inputs.',
            model_scope='Exploratory global shared chemical-pair model; composition and temperature effects can remain confounded in SLE data.')
        return self

    def sample(self,n=64,seed=None):
        if self.map is None:raise ValueError('Fit first')
        rng=np.random.default_rng(self.seed if seed is None else seed);ev,vec=np.linalg.eigh(self.covariance)
        draws=self.map+rng.normal(size=(int(n),len(self.map)))@(vec*np.sqrt(np.maximum(ev,0.))).T
        clipped=(draws<self.lower)|(draws>self.upper)
        self.record['sample_parameter_clipping_fraction']=float(clipped.mean());self.record['sample_rows_with_clipping_fraction']=float(clipped.any(axis=1).mean())
        return np.clip(draws,self.lower,self.upper)

    def view(self,system):
        if system not in self.pairs:raise KeyError('Unknown chemical pair '+str(system))
        return _BinaryView(self,system)

class _BinaryView:
    def __init__(self,model,system):self.model=model;self.system=system
    @property
    def map(self):return self.model.map
    @property
    def covariance(self):return self.model.covariance
    @property
    def record(self):return self.model.record
    @property
    def method(self):return self.model.method
    def sample(self,n=64,seed=None):return self.model.sample(n,seed)
    def predict(self,x1,T,draws=None):
        model=self.model;raw=model.map if draws is None else np.asarray(draws,float)
        if raw is None:raise ValueError('Fit first or supply global latent parameters')
        single=np.asarray(raw).ndim==1
        z=torch.as_tensor(np.atleast_2d(raw),dtype=DTYPE)
        x=torch.as_tensor(np.asarray(x1,float),dtype=DTYPE);t=torch.as_tensor(np.asarray(T,float),dtype=DTYPE)
        a,b=model.pairs[self.system]
        with torch.enable_grad():
            energy,logs=model._predict_tensor(z,x,t,torch.tensor(model.key_ids[a]),torch.tensor(model.key_ids[b]))
        ll=logs.detach().numpy();ee=np.full_like(ll,np.nan) if energy is None else energy.detach().numpy()
        with np.errstate(over='ignore',under='ignore'):gg=np.exp(ll)
        result=dict(energies=ee,ln_gamma=ll,gamma=gg)
        return {k:v[0] for k,v in result.items()} if single else result
    def pure_values(self,draws=None):
        model=self.model;raw=model.map if draws is None else np.asarray(draws,float)
        if raw is None:raise ValueError('Fit first or supply global latent parameters')
        single=np.asarray(raw).ndim==1
        with torch.no_grad():tm,hh=model._pure_tensor(torch.as_tensor(np.atleast_2d(raw),dtype=DTYPE))
        ids=[model.key_ids[k] for k in model.pairs[self.system]]
        result=dict(Tm_K=tm.numpy()[:,ids],Hfus_J_per_mol=hh.numpy()[:,ids])
        return {k:v[0] for k,v in result.items()} if single else result
