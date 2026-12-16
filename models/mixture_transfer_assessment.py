"""Leakage-controlled component GPs and local NRTL teachers for transfer studies."""
import json
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize,least_squares
from scipy.linalg import cho_factor,cho_solve
from scipy.special import log_ndtr
from models.uncertain_nrtl_sle import roots,log_gamma_own,R,TMIN,TMAX,TREF
DTYPE=torch.float64

def ideal(x,tm,h):
    x=np.maximum(np.asarray(x),1e-8)
    return 1/(1/tm-R/h*np.log(x))

def target_mean(x,p,kind):
    if kind=='temperature_constant':return np.full_like(np.asarray(x),p['Tm_K'],dtype=float)
    if kind.startswith('temperature'):return ideal(x,p['Tm_K'],p['Hfus_J_per_mol'])
    return np.zeros_like(np.asarray(x),dtype=float)

def envelope(x,kind):
    return np.maximum(1-np.asarray(x),0.)**(2 if kind=='activity' else 1)

class TransferExpert:
    def __init__(self,frame,p,kind,descriptor,pooled,desc_scaling,smooth=.25,covariance=None):
        self.frame=frame;self.property=p;self.kind=kind;self.descriptor=descriptor;self.pooled=pooled
        self.name=p['component_name'];self.primary_key=str(frame.primary_key.iloc[0])
        self.tasks=sorted(frame.partner_key.unique());self.task_ids={k:i for i,k in enumerate(self.tasks)}
        self.mu,self.scale=desc_scaling;self.smooth=smooth
        self.obs_x=self.pack_rows([dict(x=r.x_i,partner_key=r.partner_key,descriptor=r.partner_descriptor) for r in frame.itertuples(index=False)])
        w=envelope(frame.x_i.to_numpy(),kind);self.output_scale=1. if kind=='activity' else 100.
        target=frame.target.to_numpy()
        self.y=(target-target_mean(frame.x_i.to_numpy(),p,kind))/(self.output_scale*w)
        noise=covariance if covariance is not None else np.diag(frame.sigma_K.to_numpy()**2)
        denom=self.output_scale*w
        self.noise=noise/denom[:,None]/denom[None,:]+np.eye(len(frame))*1e-8
        self.x=torch.tensor(self.obs_x,dtype=DTYPE);self.ty=torch.tensor(self.y,dtype=DTYPE)
        self.tnoise=torch.tensor(self.noise,dtype=DTYPE);self.cache=None

    def pack_rows(self,rows):
        values=[]
        for r in rows:
            key=r['partner_key']
            if key not in self.task_ids:self.task_ids[key]=len(self.task_ids)
            values.append([r['x'],self.task_ids[key],(np.log(max(r['descriptor'],1e-8))-self.mu)/self.scale,0])
        return np.array(values,dtype=float).reshape(-1,4)

    def pack_query(self,x,partner,descriptor,op=0):
        if op:raise ValueError('This model uses value queries; derivative diagnostics use saved curves')
        return self.pack_rows([dict(x=float(v),partner_key=partner,descriptor=descriptor) for v in x])

    def kernel(self,a,b,z):
        variance,ell,desc_ell=z[:3].exp()
        rho=z[3]
        distance=(a[:,0,None]-b[None,:,0]).abs()/ell
        v=np.sqrt(5.)*distance
        composition=(1+v+v*v/3)*torch.exp(-v)
        shared=torch.exp(-.5*((a[:,2,None]-b[None,:,2])/desc_ell)**2) if self.descriptor else torch.ones_like(composition)
        task=(a[:,1,None]==b[None,:,1])
        return variance*composition*(rho*shared+(1-rho)*task)

    def fit(self):
        bounds=[(-10,8),(np.log(.05),np.log(2.)),(np.log(.25),np.log(4.)) if self.descriptor else (0.,0.),
            (1.,1.) if self.pooled else (.05,.95)]
        best=[np.inf,None];attempts=[]
        def objective(v):
            z=torch.tensor(v,dtype=DTYPE,requires_grad=True)
            try:
                c=self.kernel(self.x,self.x,z)+self.tnoise
                l=torch.linalg.cholesky(c+torch.eye(len(self.y),dtype=DTYPE)*1e-10)
                w=torch.cholesky_solve(self.ty[:,None],l).squeeze()
                nll=.5*(self.ty@w)+l.diag().log().sum()+.5*len(self.y)*np.log(2*np.pi)
                prior=.5*(z[0]/3)**2+.5*((z[1]-np.log(self.smooth))/.65)**2+.5*(z[2]/1.)**2
                if not self.pooled:prior=prior+.5*((z[3]-.5)/.25)**2
                loss=nll+prior;loss.backward()
                val=float(loss.detach());grad=z.grad.numpy()
                if np.isfinite(val) and val<best[0]:best[:]=[val,v.copy()]
                return val,grad
            except RuntimeError:return 1e30,np.zeros(4)
        for rho,ell in [(.25,self.smooth),(.8,.5)]:
            start=np.array([np.log(max(.05,float(np.var(self.y)))),np.log(ell),0.,1. if self.pooled else rho])
            result=minimize(objective,start,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=150,ftol=1e-9,maxls=30))
            attempts.append(dict(success=bool(result.success),message=str(result.message),objective=float(result.fun)))
        if best[1] is None:raise RuntimeError('No finite transfer GP')
        self.theta=best[1];self.fit_record=dict(objective=best[0],attempts=attempts,parameters=self.theta.tolist())
        return self

    def prior(self,a,b):
        with torch.no_grad():
            return self.kernel(torch.tensor(a,dtype=DTYPE),torch.tensor(b,dtype=DTYPE),torch.tensor(self.theta,dtype=DTYPE)).numpy()

    def condition(self):
        if self.cache is None:
            c=self.prior(self.obs_x,self.obs_x)+self.noise+np.eye(len(self.y))*1e-10
            factor=cho_factor(c,lower=True);self.cache=factor,cho_solve(factor,self.y)
        return self.cache

    def predict_packed(self,q,full_cov=False,budget=False):
        f,a=self.condition();cross=self.prior(q,self.obs_x);w=cho_solve(f,cross.T).T
        e=self.output_scale*envelope(q[:,0],self.kind)
        mu=target_mean(q[:,0],self.property,self.kind)+e*(cross@a)
        latent=self.prior(q,q)-w@cross.T
        cov=latent*e[:,None]*e[None,:]
        return mu,(cov+cov.T)/2 if full_cov else np.diag(cov),None

    def set_property(self,p):
        self.property=p
        w=envelope(self.frame.x_i.to_numpy(),self.kind)
        self.y=(self.frame.target.to_numpy()-target_mean(self.frame.x_i.to_numpy(),p,self.kind))/(self.output_scale*w)
        if self.cache is not None:
            factor=self.cache[0];self.cache=factor,cho_solve(factor,self.y)

    def posterior_cross(self,a,b):
        f,_=self.condition()
        c=self.prior(a,b)-self.prior(a,self.obs_x)@cho_solve(f,self.prior(self.obs_x,b))
        return c*(self.output_scale*envelope(a[:,0],self.kind))[:,None]*(self.output_scale*envelope(b[:,0],self.kind))[None,:]

class TransferCollection:
    def __init__(self,experts,props,kind):
        self.experts=experts;self.props=props;self.kind=kind

    def rows(self,requests,key):
        idx=[i for i,r in enumerate(requests) if r['primary_key']==key]
        rows=[dict(x=requests[i]['x_i'],partner_key=requests[i]['partner_key'],descriptor=requests[i]['partner_descriptor']) for i in idx]
        return idx,rows

    def predict(self,requests,full_cov=True,budget=False):
        n=len(requests);mean=np.zeros(n);cov=np.zeros((n,n))
        for key in sorted({r['primary_key'] for r in requests}):
            ids,rows=self.rows(requests,key);x=np.array([r['x'] for r in rows])
            if key in self.experts:
                e=self.experts[key];q=e.pack_rows(rows);mu,cc,_=e.predict_packed(q,True)
            else:
                mu=target_mean(x,self.props[key],self.kind)
                w=envelope(x,self.kind)*(2. if self.kind=='activity' else 80.)
                cc=np.outer(w,w)*np.exp(-.5*((x[:,None]-x[None,:])/.4)**2)
                cc*=np.array([[a['partner_key']==b['partner_key'] for b in rows] for a in rows])
            mean[ids]=mu;cov[np.ix_(ids,ids)]=cc
        return mean,cov if full_cov else np.diag(cov),None

    def cross(self,a,b):
        result=np.zeros((len(a),len(b)))
        for key in sorted({r['primary_key'] for r in a}&{r['primary_key'] for r in b}):
            ia,ra=self.rows(a,key);ib,rb=self.rows(b,key)
            if key in self.experts:
                e=self.experts[key];c=e.posterior_cross(e.pack_rows(ra),e.pack_rows(rb))
            else:
                xa=np.array([r['x'] for r in ra]);xb=np.array([r['x'] for r in rb])
                w=2. if self.kind=='activity' else 80.
                c=w*w*envelope(xa,self.kind)[:,None]*envelope(xb,self.kind)[None,:]*np.exp(-.5*((xa[:,None]-xb[None,:])/.4)**2)
                c*=np.array([[r['partner_key']==s['partner_key'] for s in rb] for r in ra])
            result[np.ix_(ia,ib)]=c
        return result

def fit_teacher(system,raw,assigned,props,metadata,noise,law,warm=None):
    properties=[props[metadata[(system,c)]['primary_key']] for c in [0,1]]
    own={int(r.source_row):int(r.component_index) for r in assigned.itertuples(index=False)}
    x1=raw.x1.to_numpy();y=raw.T_K.to_numpy()
    sig=np.array([np.sqrt((noise[(system,int(r))]['reported_model_sd_K'] or 0.)**2+4.+.01) for r in raw['Source Row']])
    def temperatures(par):
        result=[];closure=[]
        for c,p in enumerate(properties):
            t,f=roots(np.maximum(x1 if c==0 else 1-x1,1e-8),p['Tm_K'],p['Hfus_J_per_mol'],par[c],par[1-c],.3,law)
            result.append(t);closure.append(f)
        return np.array(result),np.array(closure)
    def selected_temperatures(par):
        t=np.full((2,len(raw)),np.nan);f=np.full_like(t,np.nan)
        for c,p in enumerate(properties):
            ids=np.array([k for k,row in enumerate(raw['Source Row']) if own.get(int(row)) in (None,c)])
            xx=np.maximum(x1[ids] if c==0 else 1-x1[ids],1e-8)
            tt,ff=roots(xx,p['Tm_K'],p['Hfus_J_per_mol'],par[c],par[1-c],.3,law)
            t[c,ids]=tt;f[c,ids]=ff
        return t,f
    def residual(par):
        t,f=selected_temperatures(par);errors=[];phase=[];guard=[]
        for k,r in enumerate(raw['Source Row']):
            c=own.get(int(r))
            if c is not None:
                errors.append((t[c,k]-y[k])/sig[k]);guard.append(100*f[c,k])
                other=1-c;p=properties[other];xx=x1[k] if other==0 else 1-x1[k]
                ff=np.log(max(xx,1e-8))+log_gamma_own(max(xx,1e-8),t[c,k],par[other],par[c],.3,law)+p['Hfus_J_per_mol']/R*(1/t[c,k]-1/p['Tm_K'])
                phase.append(np.sqrt(max(1e-14,-2*log_ndtr(-ff*R*t[c,k]**2/p['Hfus_J_per_mol']))))
            else:
                c=int(t[1,k]>t[0,k]);errors.append((t[c,k]-y[k])/sig[k]);guard.append(100*f[c,k])
        return np.r_[errors,phase,par/5.,guard]
    attempts=[];best=None
    for start in ([warm] if warm is not None else [[0,0],[-2,-2],[-4,1],[1,-4],[2,2]]):
        fit=least_squares(residual,start,bounds=(-10,10),max_nfev=60 if warm is not None else 160,ftol=1e-9,xtol=1e-9,gtol=1e-7)
        attempts.append(dict(parameters=fit.x.tolist(),cost=float(fit.cost),success=bool(fit.success),message=str(fit.message)))
        if best is None or fit.cost<best.cost:best=fit
    t,f=temperatures(best.x);stable=t.max(axis=0)
    information=best.jac.T@best.jac;cov=np.linalg.pinv(information)
    return dict(system=system,law=law,parameters=best.x.tolist(),covariance=cov.tolist(),
        stable_RMSE_K=float(np.sqrt(np.mean((stable-y)**2))),max_abs_error_K=float(np.max(np.abs(stable-y))),
        root_failures=int((np.abs(f)>1e-7).sum()),attempts=attempts,selected_success=bool(best.success),
        given_pure_properties=True)

def activity_targets(frame,teachers,props,metadata):
    parts=[];blocks=[]
    for system,g in frame.groupby('system',sort=True):
        teacher=teachers[system];par=np.array(teacher['parameters']);law=teacher['law']
        values=[];jac=[];sigma=[]
        for r in g.itertuples(index=False):
            p=props[r.primary_key];x=max(r.x_i,1e-8);c=r.component_index
            def infer(v):
                t=float(r.T_K)
                return float(log_gamma_own(x,t,v[c],v[1-c],.3,law)),t
            lg,t=infer(par);values.append(lg)
            row=[]
            for j in [0,1]:
                delta=np.zeros(2);delta[j]=1e-4
                row.append((infer(par+delta)[0]-infer(par-delta)[0])/(2e-4))
            jac.append(row)
            sigma.append(max(.03,teacher['stable_RMSE_K']*p['Hfus_J_per_mol']/(R*t*t)))
        gg=g.copy();gg['target']=values;gg['teacher_model_discrepancy_SD_ln_gamma']=sigma
        parts.append(gg)
        j=np.array(jac);cov=j@np.array(teacher['covariance'])@j.T+np.diag(np.array(sigma)**2)
        blocks.append((g.index.to_numpy(),cov))
    # Return covariance aligned with concatenated frame, including coupled component errors.
    result=pd.concat(parts)
    from scipy.linalg import block_diag
    return result,block_diag(*[v for i,v in blocks])

class JointActivityCollection(TransferCollection):
    """Joint Gaussian conditioning preserves NRTL teacher covariance across components."""
    def __init__(self,experts,props,frame,covariance):
        super().__init__(experts,props,'activity')
        self.frame=frame.reset_index(drop=True);self.targets=frame.target.to_numpy().copy()
        self.train_requests=[dict(primary_key=r.primary_key,partner_key=r.partner_key,
            partner_descriptor=r.partner_descriptor,x_i=r.x_i) for r in self.frame.itertuples(index=False)]
        latent=self.prior_requests(self.train_requests,self.train_requests)
        self.factor=cho_factor(latent+covariance+np.eye(len(frame))*1e-8,lower=True)
        self.weights=cho_solve(self.factor,self.targets)

    def prior_requests(self,a,b):
        out=np.zeros((len(a),len(b)))
        for key in sorted({r['primary_key'] for r in a}&{r['primary_key'] for r in b}):
            ia,ra=self.rows(a,key);ib,rb=self.rows(b,key)
            xa=np.array([r['x'] for r in ra]);xb=np.array([r['x'] for r in rb])
            if key in self.experts:
                e=self.experts[key];k=e.prior(e.pack_rows(ra),e.pack_rows(rb))
            else:
                k=4*np.exp(-.5*((xa[:,None]-xb[None,:])/.4)**2)
                k*=np.array([[r['partner_key']==s['partner_key'] for s in rb] for r in ra])
            out[np.ix_(ia,ib)]=k*envelope(xa,'activity')[:,None]*envelope(xb,'activity')[None,:]
        return out

    def update_targets(self,values,props):
        self.props=props;self.weights=cho_solve(self.factor,np.asarray(values))

    def predict(self,requests,full_cov=True,budget=False):
        cross=self.prior_requests(requests,self.train_requests)
        mean=cross@self.weights
        cov=self.prior_requests(requests,requests)-cross@cho_solve(self.factor,cross.T)
        cov=(cov+cov.T)/2
        return mean,cov if full_cov else np.diag(cov),None

    def cross(self,a,b):
        ca=self.prior_requests(a,self.train_requests);cb=self.prior_requests(self.train_requests,b)
        return self.prior_requests(a,b)-ca@cho_solve(self.factor,cb)
