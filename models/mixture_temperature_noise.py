"""Explicit reported and assumed mixture-T noise for existing compound experts."""
import numpy as np
import torch
from models.thermodynamic_mean_experts import ThermodynamicMeanExpert
from models.component_liquidus_experts import ExpertCollection,DTYPE,SCALE_K,solve_factor

class MixtureTemperatureExpert(ThermodynamicMeanExpert):
    def __init__(self,frame,properties,descriptor_mode,mean_kind,pairs,noise_rows,assumed_sd_K):
        super().__init__(frame,properties,descriptor_mode,mean_kind,pairs)
        self.assumed_sd_K=float(assumed_sd_K)
        self.mixture_noise_rows=[]
        n=len(self.y);reported=np.zeros(n);assumed=np.zeros(n)
        for i,r in enumerate(self.observation_rows):
            if r['role']!='assigned_branch_temperature':
                continue
            source=noise_rows[(r['system'],r['source_row'])]
            reported[i]=(source['reported_model_sd_K'] or 0.)**2/SCALE_K**2
            assumed[i]=assumed_sd_K**2/SCALE_K**2
            self.mixture_noise_rows.append(dict(observation_index=i,**source,
                assumed_extra_SD_K=assumed_sd_K,assumed_extra_variance_K2=assumed_sd_K**2))
        self.noise_parts['mixture_reported']=np.diag(reported)
        self.noise_parts['mixture_assumed']=np.diag(assumed)
        self.noise=sum(self.noise_parts.values())
        self.tnoise=torch.tensor(self.noise,dtype=DTYPE);self.cache=None

    def predict_packed(self,q,full_cov=False,budget=False):
        mean,cov,_=super().predict_packed(q,full_cov,False)
        if not budget:
            return mean,cov,None
        _,factor,scale,_,_=self.condition()
        m,a,cross=self.joint_query(q)
        solution=solve_factor(factor,scale,cross.T).T
        response=m+solution@a
        parts=dict(Tm_prior=response[:,0]**2,Hfus_prior=response[:,1]**2,
            slope_weakness=np.zeros(len(q)))
        for name in ('regularization','mixture_reported','mixture_assumed'):
            parts[name]=np.einsum('ij,jk,ik->i',solution,self.noise_parts[name],solution)
        total=np.diag(cov) if full_cov else cov
        parts['process']=total-sum(parts.values())
        return mean,cov,parts

    def record(self):
        r=super().record()
        r.update(mixture_temperature_noise=dict(assumed_extra_SD_K=self.assumed_sd_K,
            assumed_extra_variance_K2=self.assumed_sd_K**2,
            reported_bound_policy='u(T)<1 K mapped conservatively to a Gaussian 1 K scale; an upper-bound approximation, not measured exact SD',
            missing_reported_uncertainty='Remains unassigned; no reported variance contribution in conditional fit',
            independence='Independent point errors assumed; source-level calibration covariance unavailable',
            data_policy='Observed T central values unchanged; no random jitter; pure endpoints unchanged'))
        return r

class MixtureTemperatureCollection(ExpertCollection):
    def predict(self,requests,full_cov=True,budget=False):
        n=len(requests);mean=np.full(n,np.nan)
        covariance=np.zeros((n,n)) if full_cov else np.zeros(n)
        keys=('regularization','Tm_prior','Hfus_prior','slope_weakness','mixture_reported','mixture_assumed','process')
        parts={k:np.zeros(n) for k in keys} if budget else None
        for key in sorted({r['primary_key'] for r in requests}):
            indices,q=self.packed(requests,key)
            mu,cov,components=self.experts[key].predict_packed(q,full_cov,budget)
            mean[indices]=mu
            if full_cov:
                covariance[np.ix_(indices,indices)]=cov
            else:
                covariance[indices]=cov
            if budget:
                for name in keys:
                    parts[name][indices]=components[name]
        return mean,covariance,parts
