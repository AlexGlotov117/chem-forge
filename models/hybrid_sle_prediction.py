"""Liquidus prediction for nonlinear hybrid activity models.

Temperature grids use only supplied pure properties and training temperatures.
No observed temperature at a held-out composition is a prediction input.
Sampled roots follow the central root mode; unresolved roots are NaN, never zero.
"""
import sys
import numpy as np

TMIN=1.
TMAX=5000.
CLOSURE_TOLERANCE=1e-7


def _gas_constant(model):
    if hasattr(model,'R'):return float(model.R)
    module=sys.modules.get(type(model).__module__)
    return float(getattr(module,'R',8.31446261815324))


def _temperature_grid(training_T,tm):
    train=np.asarray(training_T,float).reshape(-1)
    train=train[np.isfinite(train)&(train>0)]
    melting=np.asarray(tm,float).reshape(-1)
    melting=melting[np.isfinite(melting)&(melting>0)]
    if not len(train) or not len(melting):raise ValueError('Finite training temperatures and pure melting properties are required')
    lower=max(TMIN,float(min(train.min(),melting.min()))-100.)
    upper=min(TMAX,float(max(train.max(),melting.max()))+150.)
    near=np.linspace(lower,upper,241) if upper>lower else np.array([lower])
    return np.unique(np.r_[np.geomspace(TMIN,TMAX,181),near,melting[(melting>=TMIN)&(melting<=TMAX)]])


def _central_roots(model,x,z,tm,h,grid,R):
    nx=len(x);ng=len(grid)
    query_x=np.repeat(x,ng);query_T=np.tile(grid,nx)
    logs=np.asarray(model.predict(query_x,query_T,draws=z)['ln_gamma'],float).reshape(nx,ng,2)
    branch=np.full((2,nx),np.nan);counts=np.zeros((2,nx),dtype=int);absent=np.zeros((2,nx),bool)
    closures=np.full_like(branch,np.nan)
    for c in [0,1]:
        own=x if c==0 else 1-x
        with np.errstate(divide='ignore',invalid='ignore'):
            fg=np.log(own[:,None])+logs[:,:,c]+h[c]/R*(1/grid[None,:]-1/tm[c])
        change=np.isfinite(fg[:,:-1])&np.isfinite(fg[:,1:])&(np.signbit(fg[:,:-1])!=np.signbit(fg[:,1:]))
        qi,ki=np.nonzero(change);lower=grid[ki].copy();upper=grid[ki+1].copy();fl=fg[qi,ki].copy()
        if len(qi):
            for _ in range(40):
                middle=(lower+upper)*.5
                lg=np.asarray(model.predict(x[qi],middle,draws=z)['ln_gamma'])[:,c]
                fm=np.log(own[qi])+lg+h[c]/R*(1/middle-1/tm[c])
                same=np.signbit(fl)==np.signbit(fm)
                lower=np.where(same,middle,lower);fl=np.where(same,fm,fl);upper=np.where(same,upper,middle)
            rr=(lower+upper)*.5
            lg=np.asarray(model.predict(x[qi],rr,draws=z)['ln_gamma'])[:,c]
            residual=np.log(own[qi])+lg+h[c]/R*(1/rr-1/tm[c])
            good=np.isfinite(residual)&(np.abs(residual)<=CLOSURE_TOLERANCE)
        else:rr=np.array([]);good=np.array([],bool)
        roots=[[] for _ in x]
        for index,value,valid in zip(qi,rr,good):
            if valid:roots[index].append(float(value))
        # Exact grid roots can occur at an endpoint or at an independently supplied
        # pure melting temperature. Tangencies between nodes can still be missed.
        exact_i,exact_k=np.nonzero(np.isfinite(fg)&(np.abs(fg)<1e-11))
        for index,k in zip(exact_i,exact_k):roots[index].append(float(grid[k]))
        previous=float(tm[c]);order=np.argsort(-x if c==0 else x)
        for i in order:
            if own[i]==0:
                absent[c,i]=True;continue
            if own[i]==1:
                branch[c,i]=tm[c];closures[c,i]=0.;counts[c,i]=1;continue
            candidates=sorted(roots[i]);unique=[]
            for value in candidates:
                if not unique or abs(value-unique[-1])>1e-6:unique.append(value)
            counts[c,i]=len(unique)
            if unique:
                value=min(unique,key=lambda t:abs(t-previous));branch[c,i]=value;previous=value
            else:absent[c,i]=bool(np.isfinite(fg[i]).all() and (fg[i]<0).all())
        valid=np.isfinite(branch[c])&(own>0)
        if valid.any():
            lg=np.asarray(model.predict(x[valid],branch[c,valid],draws=z)['ln_gamma'])[:,c]
            closures[c,valid]=np.log(own[valid])+lg+h[c]/R*(1/branch[c,valid]-1/tm[c])
    return branch,counts,absent,closures


def _reference_path(x,central,tm):
    reference=np.asarray(central,float).copy()
    for c in [0,1]:
        good=np.isfinite(reference[c]);order=np.argsort(x)
        if good.any():
            ids=order[good[order]]
            reference[c]=np.interp(x,x[ids],reference[c,ids])
        else:reference[c]=float(tm[c])
    return reference


def _sample_roots(model,x,draws,tm,h,central,grid,R):
    n=len(draws);nx=len(x);query_x=np.r_[x,x]
    component=np.r_[np.zeros(nx,dtype=int),np.ones(nx,dtype=int)]
    own=np.r_[x,1-x];own_log=np.log(np.maximum(own,1e-300))
    mm=np.concatenate((np.repeat(tm[:,0,None],nx,axis=1),np.repeat(tm[:,1,None],nx,axis=1)),axis=1)
    hh=np.concatenate((np.repeat(h[:,0,None],nx,axis=1),np.repeat(h[:,1,None],nx,axis=1)),axis=1)
    reference=_reference_path(x,central,np.median(tm,axis=0)).reshape(-1)
    temperature=np.clip(np.broadcast_to(reference,(n,2*nx)).copy(),TMIN,TMAX)
    interior=own>0
    def evaluate(T):
        logs=np.asarray(model.predict(query_x,T,draws=draws)['ln_gamma'],float)
        selected=np.take_along_axis(logs,component[None,:,None],axis=-1)[...,0]
        with np.errstate(divide='ignore',invalid='ignore'):
            return own_log[None,:]+selected+hh/R*(1/T-1/mm)
    f=evaluate(temperature)
    for _ in range(26):
        pending=(~np.isfinite(f)|(np.abs(f)>CLOSURE_TOLERANCE))&interior[None,:]
        if not pending.any():break
        step=np.maximum(1e-4,1e-5*temperature)
        plus=np.minimum(temperature+step,TMAX);minus=np.maximum(temperature-step,TMIN)
        fp=evaluate(plus);fm=evaluate(minus)
        derivative=(fp-fm)/np.maximum(plus-minus,1e-12)
        safe=np.where(np.isfinite(derivative)&(np.abs(derivative)>1e-12),derivative,np.nan)
        with np.errstate(divide='ignore',invalid='ignore'):
            delta=f/safe
        delta=np.clip(np.nan_to_num(delta,nan=0.,posinf=TMAX,neginf=-TMAX),-.35*np.maximum(temperature,10.),.35*np.maximum(temperature,10.))
        trial=np.clip(temperature-delta,TMIN,TMAX);trial=np.where(pending,trial,temperature)
        ft=evaluate(trial)
        for _ in range(4):
            worse=pending&(~np.isfinite(ft)|(np.abs(ft)>np.abs(f)))
            if not worse.any():break
            trial=np.where(worse,.5*(trial+temperature),trial);ft=evaluate(trial)
        improve=pending&np.isfinite(ft)&((np.abs(ft)<np.abs(f))|~np.isfinite(f))
        temperature=np.where(improve,trial,temperature);f=np.where(improve,ft,f)
    good=np.isfinite(f)&(np.abs(f)<=CLOSURE_TOLERANCE)&interior[None,:]
    branches=np.where(good,temperature,np.nan)
    absent=np.zeros_like(good);counts=np.full(good.shape,-1,dtype=int)
    # -1 explicitly means the converged local root was not globally enumerated.
    # Only unresolved states require a full grid scan; no zero multi-root claims
    # are made for locally converged posterior predictions.
    failure_i,failure_j=np.nonzero((~good)&interior[None,:])
    for start in range(0,len(failure_i),64):
        ids=failure_i[start:start+64];js=failure_j[start:start+64]
        z=draws[ids];cx=query_x[js];cc=component[js];m=mm[ids,js];enthalpy=hh[ids,js];lx=own_log[js]
        xx=np.broadcast_to(cx[:,None],(len(ids),len(grid)))
        logs=np.asarray(model.predict(xx,grid[None,:],draws=z)['ln_gamma'],float)
        selected=logs[np.arange(len(ids))[:,None],np.arange(len(grid))[None,:],cc[:,None]]
        fg=lx[:,None]+selected+enthalpy[:,None]/R*(1/grid[None,:]-1/m[:,None])
        changes=np.isfinite(fg[:,:-1])&np.isfinite(fg[:,1:])&(np.signbit(fg[:,:-1])!=np.signbit(fg[:,1:]))
        count=changes.sum(axis=1);counts[ids,js]=count
        absent[ids,js]=(count==0)&np.isfinite(fg).all(axis=1)&(fg<0).all(axis=1)
        distance=abs(.5*(grid[:-1]+grid[1:])[None,:]-reference[js,None])
        chosen=np.where(changes,distance,np.inf).argmin(axis=1)
        lower=grid[chosen].copy();upper=grid[chosen+1].copy();fl=fg[np.arange(len(ids)),chosen]
        def pointwise(T):
            values=np.asarray(model.predict(cx[:,None],T[:,None],draws=z)['ln_gamma'],float)[:,0,:]
            lg=values[np.arange(len(ids)),cc]
            return lx+lg+enthalpy/R*(1/T-1/m)
        for _ in range(40):
            middle=.5*(lower+upper);fm=pointwise(middle)
            same=np.signbit(fl)==np.signbit(fm)
            lower=np.where(same,middle,lower);fl=np.where(same,fm,fl);upper=np.where(same,upper,middle)
        value=.5*(lower+upper);residual=pointwise(value)
        valid=(count>0)&np.isfinite(residual)&(abs(residual)<=CLOSURE_TOLERANCE)
        branches[ids,js]=np.where(valid,value,np.nan)
    for c in [0,1]:
        active=(component==c);pure=active&(own==1);zero=active&(own==0)
        branches[:,pure]=tm[:,c,None];counts[:,pure]=1;absent[:,pure]=False
        branches[:,zero]=np.nan;counts[:,zero]=0;absent[:,zero]=True
    return branches.reshape(n,2,nx),counts.reshape(n,2,nx),absent.reshape(n,2,nx)


def _stable(branch,absent):
    candidate=np.where(absent,-np.inf,branch)
    values=np.max(candidate,axis=-2)
    return np.where(np.isfinite(values),values,np.nan)


def solve_liquidus(model,x1,draws,training_T):
    """Predict central and sampled liquidus branches without held-out T inputs.

    Parameters
    ----------
    model : fitted HybridNRTL-like object
        Supplies map, predict(x1,T,draws=...) and pure_values(draws=...).
    x1 : 1-D array
        Stored component-1 mole fractions in [0,1], in any order.
    draws : array, shape (B,P)
        Joint local parameter samples. These are not MCMC samples.
    training_T : 1-D array
        Training temperatures only; used solely to refine the bracketing grid.

    Returns NaN for unresolved stable roots and never creates zero-temperature
    placeholders. valid_fraction is finite-root coverage, not a calibrated
    posterior coverage probability. Sampled all-root counts are -1 where only
    a local central-mode root was solved; fallback scans enumerate sign changes.
    """
    x=np.asarray(x1,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or ((x<0)|(x>1)).any():raise ValueError('x1 must be a finite nonempty vector in [0,1]')
    z=np.asarray(model.map,float)
    samples=np.asarray(draws,float)
    if samples.ndim==1:samples=samples[None,:]
    if samples.ndim!=2 or not len(samples):raise ValueError('Supply a nonempty (draw,parameter) matrix')
    central=model.pure_values(draws=z);pure=model.pure_values(draws=samples)
    tm=np.asarray(central['Tm_K'],float);h=np.asarray(central['Hfus_J_per_mol'],float)
    tms=np.asarray(pure['Tm_K'],float);hs=np.asarray(pure['Hfus_J_per_mol'],float)
    if tm.shape!=(2,) or h.shape!=(2,) or tms.shape!=(len(samples),2) or hs.shape!=(len(samples),2):raise ValueError('Pure properties must have two ordered component entries per draw')
    if not all(np.isfinite(v).all() and (v>0).all() for v in [tm,h,tms,hs]):raise ValueError('Pure properties must be finite and positive')
    R=_gas_constant(model);grid=_temperature_grid(training_T,np.r_[tm,tms.reshape(-1)])
    branch,count,absent,closure=_central_roots(model,x,z,tm,h,grid,R)
    sample_branch,sample_count,sample_absent=_sample_roots(model,x,samples,tms,hs,branch,grid,R)
    central_stable=_stable(branch,absent);sample_stable=_stable(sample_branch,sample_absent)
    enumerated=sample_count>=0
    scanned=enumerated.all(axis=1)
    multiple=(sample_count>1).any(axis=1)
    fraction=np.divide(multiple.sum(axis=0),scanned.sum(axis=0),out=np.full(len(x),np.nan),where=scanned.sum(axis=0)>0)
    return dict(central_branch=branch,central_stable=central_stable,sample_branch=sample_branch,sample_stable=sample_stable,
        central_root_count=count,central_absent=absent,central_root_closure=closure,sample_absent=sample_absent,
        sample_root_count=sample_count,valid_fraction=np.isfinite(sample_stable).mean(axis=0),
        samples_multi_root_fraction_among_enumerated=fraction,sample_root_enumerated_fraction=scanned.mean(axis=0),
        central_multi_root_fraction=float((count>1).any(axis=0).mean()),
        temperature_grid_K=grid,root_domain_K=np.array([TMIN,TMAX]),gas_constant_J_mol_K=R,
        root_mode='Central pure-endpoint continuation; sampled damped Newton near central mode with nearest-reference bracket fallback',
        sample_root_count_interpretation='-1: local root solved without global enumeration; nonnegative: fallback sign-change scan, or pure/absent-component endpoint')


def thermodynamic_diagnostics(model,Tlevels=None):
    """Fixed-temperature Gibbs--Duhem and liquid-mixing-curvature diagnostics.

    Derivatives hold T fixed. Negative dimensionless gmix curvature indicates a
    local liquid-stability concern; this diagnostic is not a global phase split.
    """
    if Tlevels is None:
        values=np.asarray(model.frame['T_K'],float)
        Tlevels=[np.min(values),np.mean(values),np.max(values)]
    x=np.linspace(.02,.98,97);dx=1e-4;result=[]
    for T in Tlevels:
        T=float(T)
        if not np.isfinite(T) or T<=0:raise ValueError('Diagnostic temperatures must be finite and positive')
        predictions=[model.predict(v,np.full(len(v),T),draws=model.map) for v in [x-dx,x,x+dx]]
        logs=[np.asarray(p['ln_gamma'],float) for p in predictions]
        dlog=(logs[2]-logs[0])/(2*dx)
        gd=x*dlog[:,0]+(1-x)*dlog[:,1]
        energies=[]
        for xx,ll in zip([x-dx,x,x+dx],logs):
            excess=xx*ll[:,0]+(1-xx)*ll[:,1]
            energies.append(xx*np.log(xx)+(1-xx)*np.log1p(-xx)+excess)
        curvature=(energies[2]-2*energies[1]+energies[0])/(dx*dx)
        valid_gd=np.isfinite(gd);valid_curvature=np.isfinite(curvature)
        gg=np.asarray(predictions[1]['gamma'],float)
        pure=np.asarray(model.predict(np.array([0.,1.]),np.full(2,T),draws=model.map)['gamma'],float)
        own_pure=np.array([pure[0,1],pure[1,0]])
        result.append(dict(T_K=T,max_abs_Gibbs_Duhem_residual=float(np.max(np.abs(gd[valid_gd]))) if valid_gd.any() else None,
            mean_abs_Gibbs_Duhem_residual=float(np.mean(np.abs(gd[valid_gd]))) if valid_gd.any() else None,
            min_gmix_curvature=float(np.min(curvature[valid_curvature])) if valid_curvature.any() else None,
            negative_gmix_curvature_fraction=float(np.mean(curvature[valid_curvature]<0)) if valid_curvature.any() else None,
            finite_gamma_fraction=float((np.isfinite(gg)&(gg>0)).mean()),
            finite_ln_gamma_fraction=float(np.isfinite(logs[1]).mean()),
            maximum_pure_limit_gamma_error=float(np.max(abs(own_pure-1))) if np.isfinite(own_pure).all() else None,
            composition_derivative_step=dx,composition_grid_points=len(x),
            curvature_units='Dimensionless gmix/(RT), second derivative per mole-fraction squared'))
    return result
