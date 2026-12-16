"""Binary NRTL fitted directly to SLE T with shared uncertain pure properties."""
import json
import numpy as np
import torch
from scipy.optimize import least_squares
DTYPE=torch.float64
R=8.31446261815324
TREF=400.
TMIN=1.
TMAX=5000.

def log_gamma_own(x,t,c12,c21,alpha=.3,law='constant_tau'):
    u=1. if law=='constant_tau' else TREF/t
    a=c12*u;b=c21*u
    with np.errstate(divide='ignore',invalid='ignore'):
        lx=np.log(x);ly=np.log1p(-x)
        g12=-alpha*a;g21=-alpha*b
        def add(v,w):
            m=np.maximum(np.real(v),np.real(w))
            return m+np.log(np.exp(v-m)+np.exp(w-m))
        d21=add(lx,ly+g21);d12=add(ly,lx+g12)
        return b*np.exp(2*(ly+g21-d21))+a*np.exp(2*ly+g12-2*d12)

def roots(x,tm,h,a,b,alpha,law):
    x,tm,h,a,b=np.broadcast_arrays(x,tm,h,a,b)
    x=np.maximum(x,1e-8)
    if law=='constant_tau':
        denominator=1/tm-R/h*(np.log(x)+log_gamma_own(x,tm,a,b,alpha,law))
        t=np.clip(1/np.maximum(denominator,1e-12),TMIN,TMAX)
    else:
        u=np.clip(TREF*(1/tm-R/h*np.log(x)),TREF/TMAX,TREF/TMIN)
        best=u.copy();best_error=np.full(u.shape,np.inf)
        for _ in range(40):
            f=np.log(x)+log_gamma_own(x,TREF/u,a,b,alpha,law)+h/R*(u/TREF-1/tm)
            error=np.abs(f);update=error<best_error
            best=np.where(update,u,best);best_error=np.minimum(error,best_error)
            if error.max()<1e-10:break
            eps=1e-20
            df=h/(R*TREF)+np.imag(log_gamma_own(x,TREF/(u+eps*1j),a,b,alpha,law))/eps
            safe=np.where(np.abs(df)<1e-8,np.where(df>=0,1e-8,-1e-8),df)
            step=np.clip(f/safe,-.5*(1+u),.5*(1+u))
            candidate=np.clip(u-step,TREF/TMAX,TREF/TMIN)
            for _ in range(6):
                ff=np.log(x)+log_gamma_own(x,TREF/candidate,a,b,alpha,law)+h/R*(candidate/TREF-1/tm)
                bad=np.abs(ff)>error
                if not bad.any():break
                candidate=np.where(bad,.5*(candidate+u),candidate)
            u=candidate
        t=TREF/best
        # Bracket fallback for unresolved roots. Chunking bounds posterior-draw memory.
        failed=np.flatnonzero(best_error.reshape(-1)>1e-7)
        flat=[v.reshape(-1) for v in [x,tm,h,a,b]]
        tf=t.reshape(-1).copy();grid=np.geomspace(TMIN,TMAX,81)
        for start in range(0,len(failed),2048):
            ids=failed[start:start+2048];xx,mm,hh,aa,bb=[v[ids] for v in flat]
            def ftemp(v):
                return np.log(xx)+log_gamma_own(xx,v,aa,bb,alpha,law)+hh/R*(1/v-1/mm)
            fg=np.log(xx[:,None])+log_gamma_own(xx[:,None],grid[None,:],aa[:,None],bb[:,None],alpha,law)+hh[:,None]/R*(1/grid[None,:]-1/mm[:,None])
            changes=fg[:,:-1]*fg[:,1:]<=0
            found=changes.any(axis=1)
            last=np.where(changes,np.arange(len(grid)-1)[None,:],-1).max(axis=1)
            low=grid[np.maximum(last,0)];high=grid[np.maximum(last,0)+1]
            flo=ftemp(low)
            for _ in range(40):
                mid=.5*(low+high);fm=ftemp(mid)
                same=flo*fm>0
                low=np.where(same,mid,low);flo=np.where(same,fm,flo);high=np.where(same,high,mid)
            candidate=.5*(low+high)
            absent=(~found)&(fg.max(axis=1)<0)
            above=(~found)&(fg.min(axis=1)>0)
            tf[ids]=np.where(found,candidate,np.where(absent,TMIN,np.where(above,TMAX,tf[ids])))
        t=tf.reshape(x.shape)
    f=np.log(x)+log_gamma_own(x,t,a,b,alpha,law)+h/R*(1/t-1/tm)
    return t,f

class ImplicitSLE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,tm,h,a,b,alpha,law):
        arrays=[z.detach().numpy() for z in [x,tm,h,a,b]]
        t,f=roots(*arrays,alpha,law);xv,tmv,hv,av,bv=arrays
        eps=1e-20
        # F=ln(x gamma)+H/R*(1/T-1/Tm), dT/dp=-F_p/F_T.
        ft=np.imag(log_gamma_own(xv,t+eps*1j,av,bv,alpha,law))/eps-hv/(R*t*t)
        fa=np.imag(log_gamma_own(xv,t,av+eps*1j,bv,alpha,law))/eps
        fb=np.imag(log_gamma_own(xv,t,av,bv+eps*1j,alpha,law))/eps
        ftm=hv/(R*tmv*tmv);fh=(1/t-1/tmv)/R
        valid=(np.abs(f)<1e-7)&(np.abs(ft)>1e-10)&(t>TMIN+1e-7)&(t<TMAX-1e-7)
        derivatives=[np.where(valid,-v/np.where(np.abs(ft)>1e-10,ft,1.),0.) for v in [ftm,fh,fa,fb]]
        ctx.save_for_backward(*[torch.tensor(v,dtype=DTYPE) for v in derivatives])
        return torch.tensor(t,dtype=DTYPE)
    @staticmethod
    def backward(ctx,gradient):
        d=ctx.saved_tensors
        return None,*[gradient*v for v in d],None,None

def torch_log_gamma(x,t,a,b,alpha,law):
    u=1. if law=='constant_tau' else TREF/t
    a=a*u;b=b*u;g12=-alpha*a;g21=-alpha*b
    lx=torch.log(x);ly=torch.log1p(-x)
    d21=torch.logaddexp(lx,ly+g21);d12=torch.logaddexp(ly,lx+g12)
    return b*torch.exp(2*(ly+g21-d21))+a*torch.exp(2*ly+g12-2*d12)

class UncertainNRTL:
    def __init__(self,training,assignments,properties,metadata,noise,holdout,law,alpha=.3,extra_mixture_sd_K=2.,pure_policy='legacy'):
        self.training=training;self.properties=properties;self.metadata=metadata
        self.law=law;self.alpha=float(alpha)
        if pure_policy not in ['legacy','source_only']:raise ValueError('Unknown pure-property policy')
        self.pure_policy=pure_policy;self.extra_mixture_sd_K=float(extra_mixture_sd_K)
        self.systems=sorted(training.system.unique());self.system_ids={s:i for i,s in enumerate(self.systems)}
        self.keys=sorted(training.primary_key.unique());self.key_ids={k:i for i,k in enumerate(self.keys)}
        self.bounds=[(-10.,10.)]*(2*len(self.systems));initial=[0.]*(2*len(self.systems))
        self.property_specs={};self.source_indices=[]
        for key in self.keys:
            p=properties[key];spec={}
            for name,field,sdfield in [('Tm','Tm_K','Tm_std_K'),('Hfus','Hfus_J_per_mol','Hfus_std_J_per_mol')]:
                value=p[field];sd=p[sdfield]
                item=dict(value=value,index=None,log_center=np.log(value),log_scale=0.,
                    policy='fixed conditional; source SD unassigned')
                if pure_policy=='legacy' and name=='Tm' and p['Tm_source_type']!='literature':
                    item.update(index=len(initial),log_scale=1.,policy='SLE-derived reference, no independent pure observation; inferred logTm within numerical bounds')
                    initial.append(0.);self.bounds.append((np.log(100/value),np.log(2000/value)))
                elif pure_policy=='legacy' and name=='Hfus' and p['Hfus_contains_explicit_SLE_estimate']:
                    item.update(index=len(initial),log_scale=1.,policy='Compilation includes SLE-derived fusion estimate; no independent measurement prior; inferred within numerical bounds')
                    initial.append(0.);self.bounds.append((np.log(1000/value),np.log(100000/value)))
                elif sd is not None and sd>0:
                    s=float(np.sqrt(np.log1p((sd/value)**2)))
                    item.update(index=len(initial),log_center=np.log(value)-.5*s*s,log_scale=s,policy='supported source spread; positive lognormal prior')
                    self.source_indices.append(len(initial));initial.append(0.);self.bounds.append((-5.,5.))
                spec[name]=item
            self.property_specs[key]=spec
        self.initial=np.array(initial);self.fit_record={};self.draw_cache=None
        self.rows=[];self.requests=[]
        for r in training.itertuples(index=False):
            n=noise[(r.system,r.source_row)]['reported_model_sd_K'] or 0.
            self.rows.append(dict(system=r.system,source_row=r.source_row,T_K=r.T_K,component=r.component_index,
                sigma_K=np.sqrt(n*n+self.extra_mixture_sd_K**2+.01),reported_scale_K=n,assumed_extra_SD_K=self.extra_mixture_sd_K))
            self.requests.append((r.system,r.component_index,r.x_i))
        self.own=self.pack(self.requests)
        self.other=self.pack([(s,1-c,1-x) for s,c,x in self.requests])
        self.y=torch.tensor([r['T_K'] for r in self.rows],dtype=DTYPE)
        self.sd=torch.tensor([r['sigma_K'] for r in self.rows],dtype=DTYPE)
        unknown=assignments[assignments.branch_component_index.isna()&assignments.mixture.ne(holdout)]
        self.unknown_rows=[];u0=[];u1=[]
        for _,r in unknown.iterrows():
            n=noise[(r.mixture,int(r['Source Row']))]['reported_model_sd_K'] or 0.
            self.unknown_rows.append(dict(system=r.mixture,source_row=int(r['Source Row']),T_K=r.T_K,sigma_K=np.sqrt(n*n+self.extra_mixture_sd_K**2+.01)))
            u0.append((r.mixture,0,r.x1));u1.append((r.mixture,1,1-r.x1))
        self.u0=self.pack(u0);self.u1=self.pack(u1)
        self.uy=torch.tensor([r['T_K'] for r in self.unknown_rows],dtype=DTYPE)
        self.usd=torch.tensor([r['sigma_K'] for r in self.unknown_rows],dtype=DTYPE)

    def pack(self,requests):
        return (torch.tensor([self.system_ids[s] for s,c,x in requests],dtype=torch.long),
            torch.tensor([self.key_ids[self.metadata[(s,c)]['primary_key']] for s,c,x in requests],dtype=torch.long),
            torch.tensor([c for s,c,x in requests],dtype=torch.long),
            torch.tensor([max(float(x),1e-8) for s,c,x in requests],dtype=DTYPE))

    def pure(self,z):
        out=[]
        for name in ['Tm','Hfus']:
            current=[]
            for key in self.keys:
                p=self.property_specs[key][name]
                current.append(torch.tensor(p['value'],dtype=DTYPE) if p['index'] is None else torch.exp(p['log_center']+p['log_scale']*z[p['index']]))
            out.append(torch.stack(current))
        return out

    def evaluate(self,z,packed,closure=False):
        system,key,c,x=packed;tm,h=self.pure(z)
        params=z[:2*len(self.systems)].reshape(-1,2)[system]
        a=torch.where(c==0,params[:,0],params[:,1]);b=torch.where(c==0,params[:,1],params[:,0])
        t=ImplicitSLE.apply(x,tm[key],h[key],a,b,self.alpha,self.law)
        if not closure:return t
        f=torch.log(x)+torch_log_gamma(x,t,a,b,self.alpha,self.law)+h[key]/R*(1/t-1/tm[key])
        return t,f

    def residual(self,z):
        own,f0=self.evaluate(z,self.own,True)
        system,key,c,x=self.other;tm,h=self.pure(z)
        params=z[:2*len(self.systems)].reshape(-1,2)[system]
        ca=torch.where(c==0,params[:,0],params[:,1]);cb=torch.where(c==0,params[:,1],params[:,0])
        foreign_f=torch.log(x)+torch_log_gamma(x,own,ca,cb,self.alpha,self.law)+h[key]/R*(1/own-1/tm[key])
        label_scale=R*own**2/h[key]
        label=torch.sqrt((-2*torch.special.log_ndtr(-foreign_f*label_scale/1.)).clamp_min(1e-14))
        a,fa=self.evaluate(z,self.u0,True);b,fb=self.evaluate(z,self.u1,True)
        maximum=torch.maximum(a,b)
        selected_f=torch.where(a>=b,fa,fb)
        return torch.cat(((own-self.y)/self.sd,(maximum-self.uy)/self.usd,
            label,z[:2*len(self.systems)]/5.,z[self.source_indices],100*f0,100*selected_f))

    def fit(self,warm=None):
        best=[np.inf,None];attempts=[]
        bounds=np.array(self.bounds)
        starts=[]
        if warm is not None:starts.append(np.asarray(warm).copy())
        for a,b in [(0.,0.),(-2.,-2.),(-4.,1.),(1.,-4.),(2.,2.)]:
            z=self.initial.copy();z[:2*len(self.systems)].reshape(-1,2)[:]=[a,b];starts.append(z)
        for number,start in enumerate(starts):
            cache={}
            def evaluate(v):
                if 'x' not in cache or not np.array_equal(cache['x'],v):
                    t=torch.tensor(v,dtype=DTYPE,requires_grad=True)
                    r=self.residual(t)
                    jac=torch.autograd.functional.jacobian(self.residual,t,vectorize=True).detach().numpy()
                    cache.update(x=v.copy(),r=r.detach().numpy(),jac=jac)
                return cache
            fit=least_squares(lambda v:evaluate(v)['r'],np.clip(start,bounds[:,0]+1e-8,bounds[:,1]-1e-8),
                jac=lambda v:evaluate(v)['jac'],bounds=(bounds[:,0],bounds[:,1]),method='trf',tr_solver='lsmr',
                x_scale='jac',max_nfev=180,ftol=1e-8,xtol=1e-8,gtol=1e-6,
                tr_options=dict(regularize=True,maxiter=300))
            value=float(.5*np.sum(fit.fun**2))
            attempts.append(dict(start=number,success=bool(fit.success),message=str(fit.message),
                objective=value,evaluations=int(fit.nfev),optimality=float(fit.optimality),
                parameters=fit.x.tolist()))
            print('NRTL START',self.law,number,value,fit.success,flush=True)
            if value<best[0]:best[:]=[value,fit.x.copy()]
        self.map=best[1]
        z=torch.tensor(self.map,dtype=DTYPE,requires_grad=True)
        jac=torch.autograd.functional.jacobian(self.residual,z,vectorize=True).detach().numpy()
        info=jac.T@jac;v,q=np.linalg.eigh((info+info.T)/2);floor=1e-8
        self.covariance=(q/np.maximum(v,floor))@q.T
        self.fit_record=dict(law=self.law,alpha=self.alpha,reference_temperature_K=TREF,
            likelihood_version='stable_saturation_v2',objective=best[0],attempts=attempts,selected_optimizer_success=bool(min(attempts,key=lambda r:r['objective'])['success']),
            information_minimum_eigenvalue=float(v.min()),information_floored_eigenvalues=int((v<floor).sum()),
            uncertainty='Local Gauss-Newton Gaussian parameter approximation around selected MAP, not MCMC. Multiple modes may remain.')
        return self

    def sample(self,n=512):
        if self.draw_cache is not None:return self.draw_cache
        rng=np.random.default_rng(20261201+(self.law=='energy_over_RT'))
        ev,vec=np.linalg.eigh(self.covariance)
        z=self.map+rng.standard_normal((n,len(self.map)))@(vec*np.sqrt(np.maximum(ev,0))).T
        bounds=np.array(self.bounds);clipped=(z<bounds[:,0])|(z>bounds[:,1])
        z=np.clip(z,bounds[:,0],bounds[:,1])
        self.draw_cache=dict(parameters=z,clipping_fraction=float(clipped.mean()),
            samples_with_clipping=float(clipped.any(axis=1).mean()))
        return self.draw_cache

    def curves(self,system,x,n=512):
        if system not in self.system_ids:raise ValueError('NRTL mixture intentionally unfitted: '+system)
        z=self.sample(n)['parameters'];j=self.system_ids[system]
        results=[];closures=[]
        for c in [0,1]:
            key=self.metadata[(system,c)]['primary_key'];spec=self.property_specs[key]
            values=[]
            for name in ['Tm','Hfus']:
                p=spec[name]
                values.append(np.full(n,p['value']) if p['index'] is None else np.exp(p['log_center']+p['log_scale']*z[:,p['index']]))
            tm,h=values
            ownx=np.maximum(np.asarray(x) if c==0 else 1-np.asarray(x),1e-8)
            a=z[:,2*j+c];b=z[:,2*j+1-c]
            t,f=roots(ownx[:,None],tm[None,:],h[None,:],a[None,:],b[None,:],self.alpha,self.law)
            results.append(t);closures.append(f)
        return np.array(results),np.array(closures)

    def save(self,path):
        np.savez_compressed(path/'nrtl_posterior.npz',map=self.map,covariance=self.covariance,initial=self.initial)
        (path/'fit.json').write_text(json.dumps(self.fit_record,indent=2,allow_nan=False))
