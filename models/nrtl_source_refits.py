"""Matched raw-gamma least squares and source-perturbation NRTL refits.

No posterior inference: independently perturbed inputs are refitted with the same
bounded optimizer. These intervals are conditional source-sensitivity intervals.
"""
import numpy as np
from scipy.optimize import least_squares
R=8.31446
METHODS=['constant_tau','constant_energy','quadratic_energy_7p']

def bounds(method):
    return (np.array([-1e6]*6+[.1]),np.array([1e6]*6+[.6])) if method=='quadratic_energy_7p' else (np.full(2,-10.),np.full(2,10.))

def interactions(parameters,T,method):
    p=np.asarray(parameters)
    if method=='constant_tau':return p[...,0],p[...,1],np.asarray(.3)
    if method=='constant_energy':return p[...,0]*400./T,p[...,1]*400./T,np.asarray(.3)
    a,b,c,d,e,f,alpha=[p[...,i] for i in range(7)]
    return (a+1e-3*b*T+1e-5*c*T*T)/(R*T),(d+1e-3*e*T+1e-5*f*T*T)/(R*T),alpha

def log_gamma(parameters,x1,T,component,method):
    a,b,alpha=interactions(parameters,T,method)
    own=np.asarray(x1) if np.isscalar(component) and component==0 else 1-np.asarray(x1) if np.isscalar(component) else np.where(np.asarray(component)==0,x1,1-np.asarray(x1))
    aa=np.where(np.asarray(component)==0,a,b);bb=np.where(np.asarray(component)==0,b,a)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        lx=np.log(own);ly=np.log1p(-own)
        d21=np.logaddexp(lx,ly-alpha*bb);d12=np.logaddexp(ly,lx-alpha*aa)
        value=bb*np.exp(2*(ly-alpha*bb-d21))+aa*np.exp(2*ly-alpha*aa-2*d12)
    return np.where(own==1.,0.,value)

def gamma(parameters,x1,T,component,method):
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        return np.exp(log_gamma(parameters,x1,T,component,method))

def direct_gamma(x,T,tm,h):
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        return np.exp(-np.log(x)-h/R*(1/T-1/tm))

def fit(method,x,T,component,labels,starts,max_nfev=1000):
    lower,upper=bounds(method);attempts=[];best=None
    for start_id,start in enumerate(starts):
        def residual(p):
            g=gamma(p,x,T,component,method)
            # Numerical guard for rejected optimizer proposals only; stored predictions
            # and physical outputs are never capped this way.
            return np.nan_to_num(g-labels,nan=1e100,posinf=1e100,neginf=-1e100).clip(-1e100,1e100)
        initial=np.clip(start,lower+1e-10,upper-1e-10)
        try:
            result=least_squares(residual,initial,bounds=(lower,upper),
                method='trf',x_scale='jac',max_nfev=max_nfev,ftol=1e-6,xtol=1e-7,gtol=1e-6)
            parameters=result.x.copy()
            raw=gamma(parameters,x,T,component,method)-labels
            physical_finite=bool(np.isfinite(raw).all() and np.all(np.abs(raw)<1e100))
            record=dict(start_id=start_id,success=bool(result.success and physical_finite),status=int(result.status),
                message=str(result.message) if physical_finite else 'Nonfinite or numerically capped final raw residuals',
                nfev=int(result.nfev),cost=float(result.cost),optimality=float(result.optimality),
                bound_hit=bool(np.any(np.isclose(parameters,lower,rtol=0,atol=1e-5)) or np.any(np.isclose(parameters,upper,rtol=0,atol=1e-5))))
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as error:
            parameters=initial.copy()
            record=dict(start_id=start_id,success=False,status=-99,message=type(error).__name__+': '+str(error),
                nfev=0,cost=float(.5*np.sum(residual(initial)**2)),optimality=None,bound_hit=False)
        attempts.append(record)
        if best is None or result.cost<best[1]['cost']:best=(parameters.copy(),record)
    return best[0],dict(best[1],attempts=attempts)

def quantiles(values,valid=None,minimum_fraction=.9):
    a=np.asarray(values,float).copy()
    if valid is not None:
        mask=np.asarray(valid,bool)
        while mask.ndim<a.ndim:mask=mask[...,None]
        a=np.where(mask,a,np.nan)
    a=np.where(np.isfinite(a),a,np.nan)
    frac=np.isfinite(a).mean(axis=0)
    with __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore',RuntimeWarning)
        q=np.nanquantile(a,[.025,.5,.975],axis=0)
    q=np.where(frac[None,...]>=minimum_fraction,q,np.nan)
    return q,frac

def phase_ensemble(parameters,method,x,tm,h,observed_T,central_branches=None):
    """Enumerate SLE sign-changing roots; central path follows pure endpoints.

    Perturbed paths select roots nearest the central path, so uncertainty is
    conditional on that branch-selection mode. No missing roots become zero.
    """
    parameters=np.atleast_2d(parameters);tm=np.atleast_2d(tm);h=np.atleast_2d(h)
    n=len(parameters);nx=len(x)
    branch=np.full((n,2,nx),np.nan);counts=np.zeros((n,2,nx),dtype=np.int16);absent=np.zeros((n,2,nx),bool)
    slopes=np.full_like(branch,np.nan)
    for c in [0,1]:
        own=x if c==0 else 1-x
        if method=='constant_tau':
            lg=log_gamma(parameters[:,None,:],x[None,:],tm[:,c,None],c,method)
            den=1/tm[:,c,None]-R/h[:,c,None]*(np.log(np.maximum(own,1e-300))[None,:]+lg)
            roots=1/np.where(den!=0,den,np.nan)
            good=(roots>=1)&(roots<=5000)&(own[None,:]>0)
            branch[:,c,:]=np.where(good,roots,np.nan);counts[:,c,:]=good.astype(int)
            absent[:,c,:]=(~good)&(den>1.)&(own[None,:]>0)
            slopes[:,c,:]=np.where(good,-h[:,c,None]/(R*roots*roots),np.nan)
            continue
        low=max(1.,float(min(observed_T.min(),tm.min()))-100)
        high=min(5000.,float(max(observed_T.max(),tm.max()))+150)
        grid=np.unique(np.r_[np.geomspace(1.,5000.,161),np.linspace(low,high,241),tm[:,c]])
        for start in range(0,n,8):
            end=min(n,start+8);pp=parameters[start:end,None,None,:];mm=tm[start:end,c,None,None];hh=h[start:end,c,None,None]
            def f(T):
                return np.log(np.maximum(own,1e-300))[None,:,None]+log_gamma(pp,x[None,:,None],T,c,method)+hh/R*(1/T-1/mm)
            fg=f(grid[None,None,:])
            change=np.isfinite(fg[:,:,:-1])&np.isfinite(fg[:,:,1:])&(np.signbit(fg[:,:,:-1])!=np.signbit(fg[:,:,1:]))
            cnt=change.sum(axis=2);counts[start:end,c,:]=cnt
            absent[start:end,c,:]=(cnt==0)&np.all(fg<0,axis=2)
            if central_branches is None:
                chosen=np.zeros((end-start,nx),int)
                for di in range(end-start):
                    previous=tm[start+di,c]
                    order=range(nx-1,-1,-1) if c==0 else range(nx)
                    for j in order:
                        ids=np.flatnonzero(change[di,j])
                        if len(ids):
                            k=ids[np.argmin(abs((grid[ids]+grid[ids+1])*.5-previous))];chosen[di,j]=k
                            previous=(grid[k]+grid[k+1])*.5
            else:
                reference=np.asarray(central_branches[c]).copy();good=np.isfinite(reference)
                reference=np.interp(x,x[good],reference[good]) if good.any() else np.full(nx,float(tm[:,c].mean()))
                distance=abs((grid[:-1]+grid[1:])[None,None,:]*.5-reference[None,:,None])
                chosen=np.where(change,distance,np.inf).argmin(axis=2)
            ll=grid[chosen];uu=grid[chosen+1]
            def fv(T):
                return np.log(np.maximum(own,1e-300))[None,:]+log_gamma(parameters[start:end,None,:],x[None,:],T,c,method)+h[start:end,c,None]/R*(1/T-1/tm[start:end,c,None])
            fl=fv(ll)
            for _ in range(36):
                mid=(ll+uu)*.5;fm=fv(mid);same=np.signbit(fl)==np.signbit(fm)
                ll=np.where(same,mid,ll);fl=np.where(same,fm,fl);uu=np.where(same,uu,mid)
            value=(ll+uu)*.5;value=np.where(cnt>0,value,np.nan)
            branch[start:end,c,:]=value
            step=np.maximum(1e-5,1e-6*value)
            slopes[start:end,c,:]=(fv(value+step)-fv(value-step))/(2*step)
        pure=own==1;zero=own==0
        branch[:,c,pure]=tm[:,c,None];branch[:,c,zero]=np.nan
        counts[:,c,pure]=1;counts[:,c,zero]=0;absent[:,c,zero]=True
    for c in [0,1]:
        own=x if c==0 else 1-x
        branch[:,c,own==1]=tm[:,c,None];branch[:,c,own==0]=np.nan;absent[:,c,own==0]=True
    candidate=np.where(absent,-np.inf,branch);stable=np.max(candidate,axis=1);stable=np.where(np.isfinite(stable),stable,np.nan)
    displayed=np.where(np.isfinite(branch)&(branch>=stable[:,None,:]-1e-6),branch,np.nan)
    return dict(branch=branch,displayed=displayed,stable=stable,root_count=counts,absent=absent,slopes=slopes)
