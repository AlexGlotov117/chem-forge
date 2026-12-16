"""Direct-temperature compound experts with optional thermodynamic means.

Source-property spread uses a first-order shared random effect. No mixture
temperature measurement uncertainty is assigned. van Laar parameters are
training-only point estimates, conditional in the reported posterior.
"""
import numpy as np
import torch
from scipy.optimize import least_squares
from models.pure_endpoint_training_expert import PureEndpointTrainingExpert
from models.component_liquidus_experts import SCALE_K,DTYPE,R_GAS,solve_factor

def van_laar_log_gamma(x,a,b,first=True):
    # A12=a*exp(b), A21=a*exp(-b): same-sign pair avoids denominator poles.
    # Cancellation of a gives a continuous ideal limit at a=0.
    u,v=np.exp(b),np.exp(-b)
    if first:
        return a*u*(v*(1-x)/(u*x+v*(1-x)))**2
    return a*v*(u*(1-x)/(v*x+u*(1-x)))**2

def baseline(x,tm,h,a=0.,b=0.,first=True):
    x=np.maximum(np.asarray(x,dtype=float),1e-8)
    lg=van_laar_log_gamma(x,a,b,first)
    return 1/(1/tm-R_GAS/h*(np.log(x)+lg))

def fit_van_laar(training,properties):
    results={}
    for system,g in training.groupby('system'):
        keys=sorted(g.primary_key.unique())
        if len(keys)!=2:
            raise ValueError('Need two component experts: '+system)
        def residual(theta):
            errors=[]
            for row in g.itertuples(index=False):
                p=properties[row.primary_key]
                predicted=baseline(row.x_i,p['Tm_K'],p['Hfus_J_per_mol'],
                    *theta,first=row.primary_key==keys[0])
                errors.append((predicted-row.T_K)/10.)
            # Training-only regularization; baseline is not allowed to explain arbitrary noise.
            return np.r_[errors,theta[0]/5.,theta[1]/1.]
        attempts=[]
        for a in (-2.,0.,2.):
            fit=least_squares(residual,[a,0.],bounds=([-8.,-2.],[8.,2.]),max_nfev=400)
            attempts.append(fit)
        best=min(attempts,key=lambda z:np.sum(z.fun**2))
        a,b=map(float,best.x)
        safe=True
        for key in keys:
            p=properties[key]
            curve=baseline(np.linspace(.001,1,1001),p['Tm_K'],p['Hfus_J_per_mol'],a,b,key==keys[0])
            safe &= bool(np.isfinite(curve).all() and (curve>0).all() and (curve<5000).all())
        results[system]=dict(system=system,first_key=keys[0],second_key=keys[1],
            a=a if safe else 0.,b=b if safe else 0.,raw_a=a,raw_b=b,
            A12=a*np.exp(b) if safe else 0.,A21=a*np.exp(-b) if safe else 0.,
            optimizer_success=bool(best.success),optimizer_message=str(best.message),
            objective=float(np.sum(best.fun**2)),physical_mean_guard_passed=safe,
            fallback='none' if safe else 'ideal mean; invalid van Laar mean on predeclared domain',
            fitted_rows=len(g),parameter_uncertainty='Not included; conditional point-estimate comparison')
    return results

class ThermodynamicMeanExpert(PureEndpointTrainingExpert):
    def __init__(self,frame,property_record,descriptor_mode,mean_kind,pair_fits):
        super().__init__(frame,property_record,descriptor_mode)
        self.mean_kind=mean_kind;self.pair_fits=pair_fits
        self.task_means={}
        for row in frame.itertuples(index=False):
            pair=pair_fits.get(row.system,{})
            self.task_means[row.partner_key]=(pair.get('a',0.),pair.get('b',0.),
                self.primary_key==pair.get('first_key',self.primary_key))
        self.property_sd=np.array([property_record['Tm_std_K'] or 0.,
            property_record['Hfus_std_J_per_mol'] or 0.])
        if mean_kind=='constant':
            self.property_sd[1]=0.
        # Target minus mean source Jacobian. Repeated endpoints share one Tm error.
        self.source_residual_jac=-self.mean_jacobian(self.obs_x)
        for i,row in enumerate(self.observation_rows):
            if row['role']=='pure_melting_training_observation':
                self.source_residual_jac[i,0]+=1.
        for j,name in enumerate(('Tm_prior','Hfus_prior')):
            v=self.source_residual_jac[:,j]*self.property_sd[j]/SCALE_K
            self.noise_parts[name]=np.outer(v,v)
        self.noise=sum(self.noise_parts.values())
        self.y=np.array([r['target'] for r in self.observation_rows])/SCALE_K-self.mean_values(self.obs_x)/SCALE_K
        self.ty=torch.tensor(self.y,dtype=DTYPE);self.tnoise=torch.tensor(self.noise,dtype=DTYPE)
        self.cache=None

    def mean_values(self,q,tm=None,h=None):
        if self.mean_kind=='constant':
            return np.where(q[:,3]==0,self.base_K,0.)
        tm=self.property['Tm_K'] if tm is None else tm
        h=self.property['Hfus_J_per_mol'] if h is None else h
        reverse={v:k for k,v in self.task_ids.items()}
        out=[]
        for x,task,descriptor,op in q:
            a,b,first=self.task_means.get(reverse[int(task)],(0.,0.,True))
            if self.mean_kind=='ideal':
                a=b=0.
            if op==0:
                value=baseline(x,tm,h,a,b,first)
            else:
                step=1e-5
                # Centered derivative of the smooth mean; x=1 is evaluated analytically across its extension.
                value=(baseline(x+step,tm,h,a,b,first)-baseline(x-step,tm,h,a,b,first))/(2*step)
            out.append(float(value))
        return np.array(out)

    def mean_jacobian(self,q):
        if self.mean_kind=='constant':
            return np.zeros((len(q),2))
        tm,h=self.property['Tm_K'],self.property['Hfus_J_per_mol']
        dt,dh=tm*1e-5,h*1e-5
        return np.column_stack(((self.mean_values(q,tm+dt,h)-self.mean_values(q,tm-dt,h))/(2*dt),
            (self.mean_values(q,tm,h+dh)-self.mean_values(q,tm,h-dh))/(2*dh)))

    def joint_query(self,q):
        # y_scaled = f_scaled - A delta + regularization.
        # T_query = mean + 100 f_query + M delta; delta ~ N(0,I).
        # Both cross-covariance and conditional mean must include the same delta.
        m=self.mean_jacobian(q)*self.property_sd
        a=self.source_residual_jac*self.property_sd/SCALE_K
        cross=SCALE_K*self.cross(q,self.obs_x)-m@a.T
        return m,a,cross

    def predict_packed(self,q,full_cov=False,budget=False):
        if self.mean_kind=="constant":
            return super().predict_packed(q,full_cov,budget)
        _,factor,scale,_,weights=self.condition()
        m,a,cross=self.joint_query(q)
        solution=solve_factor(factor,scale,cross.T).T
        mean=self.mean_values(q)+cross@weights
        if full_cov:
            covariance=self.cross(q,q)*SCALE_K**2+m@m.T-solution@cross.T
            covariance=(covariance+covariance.T)/2
        else:
            with torch.no_grad():
                prior=self.kernel(torch.tensor(q,dtype=DTYPE),diag=True).numpy()*SCALE_K**2
            covariance=prior+np.sum(m*m,axis=1)-np.sum(solution*cross,axis=1)
        parts=None
        if budget:
            response=m+solution@a
            parts=dict(Tm_prior=response[:,0]**2,Hfus_prior=response[:,1]**2,
                regularization=np.einsum('ij,jk,ik->i',solution,self.noise_parts['regularization'],solution),
                slope_weakness=np.zeros(len(q)))
            variance=np.diag(covariance) if full_cov else covariance
            parts['process']=variance-sum(parts.values())
        return mean,covariance,parts

    def posterior_cross(self,a,b):
        if self.mean_kind=="constant":
            return super().posterior_cross(a,b)
        _,factor,scale,_,_=self.condition()
        ma,_,ca=self.joint_query(a);mb,_,cb=self.joint_query(b)
        return self.cross(a,b)*SCALE_K**2+ma@mb.T-ca@solve_factor(factor,scale,cb.T)

    def record(self):
        r=super().record()
        r.update(model='Symmetric direct-temperature residual component expert',
            mean_kind=self.mean_kind,conditioning_version='joint_property_latent_v2',thermodynamic_priors='Pure endpoint observations; optional ideal/van Laar mean; soft derivatives and phase factors applied by collection',
            mean_task_parameters={str(k):list(v) for k,v in self.task_means.items()},
            uncertainty='First-order Tm/Hfus source spread shared within each compound across partners, including residual-target and mean cross-covariance. Missing source SD remains unassigned. van Laar parameters and optimized kernel parameters are conditional point estimates.',
            mean_fallback='Unseen binary pair uses ideal mean; no held-out SLE values used')
        return r
