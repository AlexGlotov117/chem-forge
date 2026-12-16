"""Symmetric compound experts with Gaussian thermodynamic functional priors."""
import json
import numpy as np
import pandas as pd
import torch
import gpytorch
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.special import log_ndtr,logsumexp

DTYPE=torch.float64
SCALE_K=100.
REGULARIZATION_K=.1
R_GAS=8.31446261815324


def matern_functional(x,z,ell,opx,opz):
    d=x[:,None]-z[None,:];r=d.abs();a=np.sqrt(5.)/ell
    e=torch.exp(-a*r)
    value=(1+a*r+a.square()*r.square()/3)*e
    first=-a.square()/3*d*(1+a*r)*e
    mixed=a.square()/3*(1+a*r-a.square()*r.square())*e
    return torch.where((opx[:,None]==0)&(opz[None,:]==0),value,
        torch.where((opx[:,None]==1)&(opz[None,:]==0),first,
        torch.where((opx[:,None]==0)&(opz[None,:]==1),-first,mixed)))


class ExpertKernel(gpytorch.kernels.Kernel):
    """Private partner curves plus shared composition trend; derivative inputs."""
    def __init__(self,n_tasks,descriptor_mode):
        super().__init__()
        self.descriptor_mode=descriptor_mode
        self.log_variance=torch.nn.Parameter(torch.zeros(n_tasks,dtype=DTYPE))
        self.log_length=torch.nn.Parameter(torch.full((n_tasks,),np.log(.25),dtype=DTYPE))
        self.log_shared_length=torch.nn.Parameter(torch.tensor(np.log(.25),dtype=DTYPE))
        self.rho=torch.nn.Parameter(torch.tensor(.05,dtype=DTYPE))
        self.log_descriptor_length=torch.nn.Parameter(torch.tensor(0.,dtype=DTYPE))
        self.register_buffer('unseen_log_variance',torch.empty(0,dtype=DTYPE))
        self.register_buffer('unseen_log_length',torch.empty(0,dtype=DTYPE))

    def logs(self):
        return torch.cat((self.log_variance,self.unseen_log_variance)),torch.cat((self.log_length,self.unseen_log_length))

    def forward(self,x1,x2,diag=False,**kwargs):
        lv,ll=self.logs()
        i,j=x1[:,1].long(),x2[:,1].long()
        if diag:
            v=lv[i].exp()
            derivative=v*((1-self.rho)*5/(3*ll[i].exp().square())+
                self.rho*5/(3*self.log_shared_length.exp().square()))
            return torch.where(x1[:,3]==0,v,derivative)
        private=matern_functional(x1[:,0],x2[:,0],ll[i].exp()[:,None],x1[:,3],x2[:,3])
        shared=matern_functional(x1[:,0],x2[:,0],self.log_shared_length.exp(),x1[:,3],x2[:,3])
        if self.descriptor_mode:
            distance=(x1[:,2,None]-x2[:,2][None,:])/self.log_descriptor_length.exp()
            shared=shared*torch.exp(-.5*distance.square())
        amplitude=torch.exp(.5*(lv[i,None]+lv[j][None,:]))
        return amplitude*((1-self.rho)*(i[:,None]==j[None,:])*private+self.rho*shared)


def factor_covariance(covariance):
    """Diagonal whitening and explicit numerical rescue jitter."""
    scale=np.sqrt(np.maximum(np.diag(covariance),1e-30))
    normalized=covariance/scale[:,None]/scale[None,:]
    for jitter in (0.,1e-12,1e-10,1e-8,1e-6):
        try:
            factor=cho_factor(normalized+jitter*np.eye(len(scale)),lower=True,check_finite=False)
            return factor,scale,jitter
        except np.linalg.LinAlgError:
            pass
    raise np.linalg.LinAlgError('Gaussian conditioning failed after recorded rescue jitter')


def solve_factor(factor,scale,values):
    values=np.asarray(values)
    return cho_solve(factor,values/scale[:,None] if values.ndim==2 else values/scale,check_finite=False)/(scale[:,None] if values.ndim==2 else scale)


class ComponentExpert:
    """One compound expert; partner information changes its branch curvature."""
    def __init__(self,frame,property_record,stage,descriptor_mode):
        self.frame=frame.copy();self.property=property_record;self.stage=stage
        self.descriptor_mode=descriptor_mode
        self.name=str(frame.solid_name.iloc[0]);self.primary_key=str(frame.primary_key.iloc[0])
        self.tasks=sorted(frame.partner_key.unique());self.task_ids={key:i for i,key in enumerate(self.tasks)}
        self.descriptors=frame.groupby('partner_key').partner_descriptor.first().to_dict()
        self.descriptor_min=float(frame.partner_descriptor.min())
        self.descriptor_span=float(frame.partner_descriptor.max()-self.descriptor_min)
        self.base_K=float(frame.T_K.mean())
        self.kernel=ExpertKernel(len(self.tasks),descriptor_mode)
        self.observation_rows=[];self.cache=None;self.fit_record={}
        for row in frame.itertuples(index=False):
            self.observation_rows.append(dict(x=float(row.x_i),partner_key=row.partner_key,
                descriptor=float(row.partner_descriptor),op=0,target=float(row.T_K),
                role='assigned_branch_temperature',system=row.system,source_row=int(row.source_row)))
        if stage>=2 and property_record['Tm_prior_eligible']:
            for task in self.tasks:
                self.observation_rows.append(dict(x=1.,partner_key=task,descriptor=float(self.descriptors[task]),
                    op=0,target=float(property_record['Tm_K']),role='pure_Tm_prior',system='',source_row=None))
        if stage>=3 and property_record['slope_prior_eligible']:
            for task in self.tasks:
                self.observation_rows.append(dict(x=1.,partner_key=task,descriptor=float(self.descriptors[task]),
                    op=1,target=float(property_record['slope_K']),role='near_pure_slope_prior',system='',source_row=None))
        self.obs_x=self.pack_rows(self.observation_rows)
        self.y=np.array([(row['target']-(self.base_K if row['op']==0 else 0.))/SCALE_K for row in self.observation_rows])
        n=len(self.y)
        self.noise_parts={'regularization':np.eye(n)*(REGULARIZATION_K/SCALE_K)**2,
                          'Tm_prior':np.zeros((n,n)),'Hfus_prior':np.zeros((n,n)),
                          'slope_weakness':np.zeros((n,n))}
        jt=np.zeros(n);jh=np.zeros(n)
        for index,row in enumerate(self.observation_rows):
            if row['role']=='pure_Tm_prior':
                jt[index]=1.
            elif row['role']=='near_pure_slope_prior':
                jt[index]=property_record['slope_dTm']
                jh[index]=property_record['slope_dHfus']
                self.noise_parts['slope_weakness'][index,index]=(0.5*property_record['slope_K']/SCALE_K)**2
        if property_record['Tm_prior_eligible']:
            self.noise_parts['Tm_prior']=np.outer(jt,jt)*(property_record['Tm_std_K']/SCALE_K)**2
        if property_record['slope_prior_eligible']:
            self.noise_parts['Hfus_prior']=np.outer(jh,jh)*(property_record['Hfus_std_J_per_mol']/SCALE_K)**2
        self.noise=sum(self.noise_parts.values())
        self.x=torch.tensor(self.obs_x,dtype=DTYPE)
        self.ty=torch.tensor(self.y,dtype=DTYPE);self.tnoise=torch.tensor(self.noise,dtype=DTYPE)

    def task(self,key,descriptor):
        if key not in self.task_ids:
            self.task_ids[key]=len(self.task_ids);self.descriptors[key]=float(descriptor)
            self.kernel.unseen_log_variance=torch.cat((self.kernel.unseen_log_variance,self.kernel.log_variance.detach().median().reshape(1)))
            self.kernel.unseen_log_length=torch.cat((self.kernel.unseen_log_length,self.kernel.log_length.detach().median().reshape(1)))
        return self.task_ids[key]

    def pack_rows(self,rows):
        return np.array([[r['x'],self.task(r['partner_key'],r['descriptor']),
            (r['descriptor']-self.descriptor_min)/(self.descriptor_span or 1.),r.get('op',0)] for r in rows],dtype=float).reshape(-1,4)

    def pack_query(self,x,partner_key,descriptor,op=0):
        return self.pack_rows([dict(x=float(v),partner_key=partner_key,descriptor=float(descriptor),op=op) for v in np.asarray(x).reshape(-1)])

    def parameters(self):
        return [self.kernel.log_variance,self.kernel.log_length,self.kernel.log_shared_length,self.kernel.rho,self.kernel.log_descriptor_length]

    def vector(self):
        return np.concatenate([p.detach().numpy().reshape(-1) for p in self.parameters()])

    def set_vector(self,values):
        offset=0
        with torch.no_grad():
            for p in self.parameters():
                n=p.numel();p.copy_(torch.tensor(values[offset:offset+n],dtype=DTYPE).reshape(p.shape));offset+=n
        self.cache=None

    def fit(self,warm=None):
        n=len(self.tasks)
        bounds=[(-12.,12.)]*n+[(np.log(.005),np.log(2.))]*n+[(np.log(.005),np.log(2.)),(0.,.5) if n>1 else (0.,0.),
            (np.log(.1),np.log(4.)) if self.descriptor_mode and self.descriptor_span>0 and n>1 else (0.,0.)]
        initial=self.vector()
        variance=max(.05,float(np.var(self.y[:len(self.frame)])))
        initial[:n]=np.log(variance)
        if warm is not None:
            initial=np.asarray(warm).copy()
        best={'value':np.inf};attempts=[]
        def objective(values):
            self.set_vector(values);self.kernel.zero_grad()
            try:
                cov=self.kernel(self.x,self.x).to_dense()+self.tnoise
                scale=cov.diag().sqrt();normalized=cov/scale[:,None]/scale[None,:]
                factor=torch.linalg.cholesky(normalized+1e-12*torch.eye(len(self.y),dtype=DTYPE))
                y=self.ty/scale;weights=torch.cholesky_solve(y[:,None],factor).squeeze(-1)
                nll=.5*(y@weights)+factor.diag().log().sum()+scale.log().sum()+.5*len(y)*np.log(2*np.pi)
                penalty=.5*(self.kernel.log_variance/3).square().sum()
                penalty=penalty+.5*((self.kernel.log_length-np.log(.25))/1.5).square().sum()
                penalty=penalty+.5*((self.kernel.log_shared_length-np.log(.25))/1.5).square()+.5*(self.kernel.rho/.15).square()
                if self.descriptor_mode:
                    penalty=penalty+.5*self.kernel.log_descriptor_length.square()
                loss=nll+penalty;loss.backward()
                gradient=np.concatenate([(p.grad.numpy() if p.grad is not None else np.zeros(tuple(p.shape))).reshape(-1) for p in self.parameters()])
                value=float(loss.detach())
                if not np.isfinite(value) or not np.isfinite(gradient).all():
                    return np.inf,np.zeros_like(values)
                if value<best['value']:
                    best.update(value=value,vector=np.array(values).copy(),nll=float(nll.detach()),penalty=float(penalty.detach()))
                return value,gradient
            except (RuntimeError,ValueError):
                return np.inf,np.zeros_like(values)
        starts=[initial]
        if warm is None:
            for length in (.08,.5):
                v=initial.copy();v[n:2*n]=np.log(length);v[2*n]=np.log(length);starts.append(v)
        else:
            v=initial.copy();v[2*n+1]=min(.05,v[2*n+1]);starts.append(v)
        for start in starts:
            result=minimize(objective,start,jac=True,method='L-BFGS-B',bounds=bounds,
                options=dict(maxiter=160,ftol=1e-10,gtol=1e-5,maxls=30))
            attempts.append(dict(success=bool(result.success),message=str(result.message),iterations=int(result.nit),
                objective=float(result.fun) if np.isfinite(result.fun) else None))
        if 'vector' not in best:
            raise RuntimeError('No finite expert fit: '+self.name)
        self.set_vector(best['vector'])
        for p in self.kernel.parameters():
            p.requires_grad_(False)
        self.fit_record=dict(objective=best['value'],negative_log_marginal_likelihood=best['nll'],
            regularization_penalty=best['penalty'],any_optimizer_success=any(a['success'] for a in attempts),
            attempts=attempts,rho=float(self.kernel.rho),descriptor_lengthscale=float(self.kernel.log_descriptor_length.exp()))
        return self

    def condition(self):
        if self.cache is None:
            with torch.no_grad():
                latent=self.kernel(self.x,self.x).to_dense().numpy()
            factor,scale,jitter=factor_covariance(latent+self.noise)
            weights=solve_factor(factor,scale,self.y)
            self.cache=latent,factor,scale,jitter,weights
        return self.cache

    def cross(self,a,b):
        with torch.no_grad():
            return self.kernel(torch.tensor(a,dtype=DTYPE),torch.tensor(b,dtype=DTYPE)).to_dense().numpy()

    def predict_packed(self,q,full_cov=False,budget=False):
        latent,factor,scale,jitter,weights=self.condition()
        cross=self.cross(q,self.obs_x);solution=solve_factor(factor,scale,cross.T).T
        mean=(np.where(q[:,3]==0,self.base_K,0.)+SCALE_K*(cross@weights))
        if full_cov:
            covariance=(self.cross(q,q)-solution@cross.T)*SCALE_K**2
            covariance=(covariance+covariance.T)/2
        else:
            with torch.no_grad():
                prior=self.kernel(torch.tensor(q,dtype=DTYPE),diag=True).numpy()
            covariance=(prior-np.sum(solution*cross,axis=1))*SCALE_K**2
        components=None
        if budget:
            components={name:np.einsum('ij,jk,ik->i',solution,part,solution)*SCALE_K**2 for name,part in self.noise_parts.items()}
            total=np.diag(covariance) if full_cov else covariance
            components['process']=total-sum(components.values())
        return mean,covariance,components

    def posterior_cross(self,a,b):
        _,factor,scale,_,_=self.condition()
        ca=self.cross(a,self.obs_x);cb=self.cross(self.obs_x,b)
        return (self.cross(a,b)-ca@solve_factor(factor,scale,cb))*SCALE_K**2

    def record(self):
        return dict(model='Symmetric component-specific direct liquidus branch GP',compound=self.name,stage=self.stage,
            training_rows=len(self.frame),training_partners=len(self.tasks),base_mean_K=self.base_K,temperature_scale_K=SCALE_K,
            covariance='Matérn 5/2 private partner branches + partially shared composition trend; optional existing partner molar-refractivity RBF',
            inputs='own-compound mole fraction, other-compound identity/descriptor; no temperature feature',
            own_endpoint='Only x_i=1; partner pure point belongs to the other expert',
            property_prior=self.property,fit=self.fit_record,conditioning_jitter=self.condition()[3],
            uncertainty='Gaussian functional-prior posterior; source-property prior covariance shared across partners; statistical regularization is not assigned experimental SLE-T uncertainty')

    def save(self,path):
        torch.save(dict(kernel_state=self.kernel.state_dict(),train_x=self.x,train_y=self.ty,parameter_vector=torch.tensor(self.vector())),path.with_suffix('.pt'))
        path.with_suffix('.json').write_text(json.dumps(self.record(),indent=2,allow_nan=False))


class ExpertCollection:
    def __init__(self,experts):
        self.experts=experts

    def packed(self,requests,key):
        selected=[i for i,r in enumerate(requests) if r['primary_key']==key]
        rows=[dict(x=requests[i]['x_i'],partner_key=requests[i]['partner_key'],
            descriptor=requests[i]['partner_descriptor'],op=requests[i].get('op',0)) for i in selected]
        return selected,self.experts[key].pack_rows(rows)

    def predict(self,requests,full_cov=True,budget=False):
        n=len(requests);mean=np.full(n,np.nan)
        covariance=np.zeros((n,n)) if full_cov else np.zeros(n)
        components={k:np.zeros(n) for k in ('regularization','Tm_prior','Hfus_prior','slope_weakness','process')} if budget else None
        for key in sorted({r['primary_key'] for r in requests}):
            indices,q=self.packed(requests,key)
            mu,cov,parts=self.experts[key].predict_packed(q,full_cov,budget)
            mean[indices]=mu
            if full_cov:
                covariance[np.ix_(indices,indices)]=cov
            else:
                covariance[indices]=cov
            if budget:
                for name in components:
                    components[name][indices]=parts[name]
        return mean,covariance,components

    def cross(self,a,b):
        result=np.zeros((len(a),len(b)))
        common={r['primary_key'] for r in a}&{r['primary_key'] for r in b}
        for key in sorted(common):
            ia,qa=self.packed(a,key);ib,qb=self.packed(b,key)
            result[np.ix_(ia,ib)]=self.experts[key].posterior_cross(qa,qb)
        return result


def log_normal_density(y,mean,variance):
    return -.5*((y-mean)**2/variance+np.log(2*np.pi*variance))


def max_observation_moments(mean,covariance,observed,regularization_K):
    """Exact two-Gaussian max-likelihood moments, with uncertain solid identity.

    Each component conditions y=f_active+epsilon and truncates f_active>=f_other.
    No experimental solid label is assigned or stored by this calculation.
    """
    log_evidence=[];means=[];covs=[]
    for active in (0,1):
        s=max(float(covariance[active,active]+regularization_K**2),1e-14)
        gain=covariance[:,active]/s
        mu=mean+gain*(observed-mean[active])
        cov=covariance-np.outer(covariance[:,active],covariance[active,:])/s
        d=np.array([1.,-1.]) if active==0 else np.array([-1.,1.])
        v=max(float(d@cov@d),1e-14);z=float(d@mu)/np.sqrt(v)
        logp=float(log_ndtr(z));ratio=float(np.exp(-.5*z*z-.5*np.log(2*np.pi)-logp))
        a=cov@d/np.sqrt(v)
        means.append(mu+a*ratio)
        covs.append(cov-np.outer(a,a)*ratio*(ratio+z))
        log_evidence.append(log_normal_density(observed,mean[active],s)+logp)
    probability=np.exp(np.array(log_evidence)-logsumexp(log_evidence))
    mu=sum(p*m for p,m in zip(probability,means))
    cov=sum(p*(v+np.outer(m-mu,m-mu)) for p,m,v in zip(probability,means,covs))
    cov=(cov+cov.T)/2
    values,vectors=np.linalg.eigh(cov)
    cov=(vectors*np.maximum(values,1e-12))@vectors.T
    return mu,cov,probability


class CoordinatedExperts:
    """Gaussian moment approximation to physical phase-coordination factors."""
    def __init__(self,base,candidate_requests,factors):
        self.base=base;self.requests=candidate_requests;self.factors=factors
        mean,cov,_=base.predict(candidate_requests,full_cov=True)
        cov=(cov+cov.T)/2
        eigenvalues,eigenvectors=np.linalg.eigh(cov)
        floor=max(1e-10,1e-12*max(1.,float(np.diag(cov).max())))
        self.numerical_covariance_floor_K2=floor
        self.minimum_base_eigenvalue_K2=float(eigenvalues.min())
        initial=(eigenvectors*np.maximum(eigenvalues,floor))@eigenvectors.T
        self.initial_mean=mean.copy();self.initial_covariance=initial
        updated_mean=mean.copy();updated=initial.copy();self.factor_records=[]
        for factor in factors:
            kind=factor['kind'];record={k:v for k,v in factor.items() if k!='indices'}
            indices=factor['indices']
            if kind=='intersection':
                a,b=indices;cross=updated[:,a]-updated[:,b]
                difference=updated_mean[a]-updated_mean[b]
                variance=max(float(updated[a,a]+updated[b,b]-2*updated[a,b]+factor['softness_K']**2),1e-12)
                record['difference_before_K']=float(difference)
                updated_mean-=cross*difference/variance
                updated-=np.outer(cross,cross)/variance
                record['difference_after_K']=float(updated_mean[a]-updated_mean[b])
            elif kind in ('upper_bound','lower_bound'):
                i=indices[0];cross=updated[:,i].copy()
                variance=max(float(updated[i,i]+factor['softness_K']**2),1e-12)
                sign=1. if kind=='upper_bound' else -1.
                limit=factor['upper_K'] if sign==1 else factor['lower_K']
                z=sign*(limit-updated_mean[i])/np.sqrt(variance)
                logp=float(log_ndtr(z));ratio=float(np.exp(-.5*z*z-.5*np.log(2*np.pi)-logp))
                record['mean_before_K']=float(updated_mean[i]);record['log_probability_before']=logp
                updated_mean-=sign*cross*ratio/np.sqrt(variance)
                updated-=np.outer(cross,cross)*ratio*(ratio+z)/variance
                record['mean_after_K']=float(updated_mean[i])
            elif kind=='unassigned_liquidus':
                ids=np.array(indices);mu=updated_mean[ids].copy()
                v=updated[np.ix_(ids,ids)].copy()
                mt,vt,prob=max_observation_moments(mu,v,factor['observed_K'],factor.get('observation_sd_K',REGULARIZATION_K))
                gain=np.linalg.solve(v+1e-10*np.eye(2),updated[ids,:]).T
                updated_mean+=gain@(mt-mu)
                updated+=gain@(vt-v)@gain.T
                record['probability_component_0_solid']=float(prob[0])
                record['probability_component_1_solid']=float(prob[1])
                record['interpretation']='Latent phase probability for this factor; original minimum_unassigned label unchanged'
            else:
                raise ValueError('Unknown phase factor '+kind)
            updated=(updated+updated.T)/2
            self.factor_records.append(record)
        self.single_pass_mean=updated_mean.copy()
        self.single_pass_covariance=updated.copy()
        self.single_pass_factor_records=list(self.factor_records)
        updated_mean,updated=self.refine_sites(initial,self.initial_mean,factors)
        self.updated_mean=updated_mean;self.updated_covariance=updated
        # Stable posterior transfer from the finite candidate set to any expert query.
        self.cholesky=np.linalg.cholesky(initial)
        self.white_mean=solve_triangular(self.cholesky,updated_mean-self.initial_mean,lower=True,check_finite=False)
        left=solve_triangular(self.cholesky,updated,lower=True,check_finite=False)
        self.white_covariance=solve_triangular(self.cholesky,left.T,lower=True,check_finite=False).T
        self.white_covariance=(self.white_covariance+self.white_covariance.T)/2

    def refine_sites(self,initial,initial_mean,factors,max_sweeps=80,damping=.35):
        """Damped EP: remove each old Gaussian site before revisiting its likelihood."""
        mean=initial_mean.copy();cov=initial.copy()
        sites=[(np.zeros((len(f['indices']),len(f['indices']))),np.zeros(len(f['indices']))) for f in factors]
        self.iteration_records=[];records=[{k:v for k,v in f.items() if k!='indices'} for f in factors]
        # Gaussian intersection factors are known exactly; absorb them once.
        # Their EP cavities need not be proper in a non-log-concave factor graph.
        for number,factor in enumerate(factors):
            if factor['kind']!='intersection':
                continue
            a,b=factor['indices'];cross=cov[:,a]-cov[:,b]
            variance=max(float(cov[a,a]+cov[b,b]-2*cov[a,b]+factor['softness_K']**2),1e-12)
            mean-=cross*(mean[a]-mean[b])/variance
            cov-=np.outer(cross,cross)/variance
            d=np.array([1.,-1.])
            sites[number]=(np.outer(d,d)/factor['softness_K']**2,np.zeros(2))
            records[number]['Gaussian_factor_assimilated_exactly']=True
        def inverse(matrix):
            matrix=(matrix+matrix.T)/2
            values,vectors=np.linalg.eigh(matrix)
            if values.min()<=0:
                raise np.linalg.LinAlgError('Nonpositive EP marginal precision')
            return (vectors/values)@vectors.T
        for sweep in range(max_sweeps):
            before_mean=mean.copy();before_diag=np.diag(cov).copy()
            skipped=0;backtracks=0;largest_site_change=0.
            for number,factor in enumerate(factors):
                if factor['kind']=='intersection':
                    continue
                ids=np.array(factor['indices']);old_precision,old_natural=sites[number]
                marginal_mean=mean[ids].copy();marginal_cov=cov[np.ix_(ids,ids)].copy()
                marginal_precision=inverse(marginal_cov)
                kind=factor['kind']
                powers=(1.,.5,.25,.125,.0625,.03125) if kind=='unassigned_liquidus' else (1.,)
                for power in powers:
                    try:
                        cavity_precision=marginal_precision-power*old_precision
                        cavity_cov=inverse(cavity_precision)
                        cavity_mean=cavity_cov@(marginal_precision@marginal_mean-power*old_natural)
                        break
                    except np.linalg.LinAlgError:
                        continue
                else:
                    skipped+=1
                    records[number]['cavity_skip_count']=records[number].get('cavity_skip_count',0)+1
                    records[number]['last_cavity_skip_sweep']=sweep+1
                    continue
                records[number]['fractional_EP_power']=power
                if kind=='intersection':
                    d=np.array([1.,-1.])
                    target_precision=np.outer(d,d)/factor['softness_K']**2
                    target_natural=np.zeros(2)
                elif kind in ('upper_bound','lower_bound'):
                    v=float(cavity_cov[0,0]);total=v+factor['softness_K']**2
                    sign=1. if kind=='upper_bound' else -1.
                    limit=factor['upper_K'] if sign==1 else factor['lower_K']
                    z=sign*(limit-cavity_mean[0])/np.sqrt(total)
                    logp=float(log_ndtr(z));ratio=float(np.exp(-.5*z*z-.5*np.log(2*np.pi)-logp))
                    tilted_mean=cavity_mean[0]-sign*v*ratio/np.sqrt(total)
                    tilted_variance=max(v-v*v/total*ratio*(ratio+z),1e-12)
                    target_precision=np.array([[1/tilted_variance-1/v]])
                    target_natural=np.array([tilted_mean/tilted_variance-cavity_mean[0]/v])
                    records[number].update(mean_before_K=float(cavity_mean[0]),mean_after_K=float(tilted_mean),
                        log_probability_before=logp)
                else:
                    mt,vt,prob=max_observation_moments(cavity_mean,cavity_cov,factor['observed_K'],factor.get('observation_sd_K',REGULARIZATION_K)/np.sqrt(power))
                    target_precision=(inverse(vt)-cavity_precision)/power
                    target_natural=(inverse(vt)@mt-cavity_precision@cavity_mean)/power
                    records[number].update(probability_component_0_solid=float(prob[0]),
                        probability_component_1_solid=float(prob[1]),
                        interpretation='EP factor-local latent phase probability; original solid identity remains unassigned')
                fraction=damping
                for attempt in range(12):
                    new_precision=old_precision+fraction*(target_precision-old_precision)
                    new_natural=old_natural+fraction*(target_natural-old_natural)
                    delta_precision=new_precision-old_precision;delta_natural=new_natural-old_natural
                    try:
                        new_marginal_cov=inverse(marginal_precision+delta_precision)
                        break
                    except np.linalg.LinAlgError:
                        fraction*=.5;backtracks+=1
                else:
                    skipped+=1;continue
                new_marginal_mean=new_marginal_cov@(marginal_precision@marginal_mean+delta_natural)
                gain=cov[:,ids]@marginal_precision
                mean+=gain@(new_marginal_mean-marginal_mean)
                cov+=gain@(new_marginal_cov-marginal_cov)@gain.T
                cov=(cov+cov.T)/2
                sites[number]=(new_precision,new_natural)
                largest_site_change=max(largest_site_change,float(np.max(np.abs(delta_precision)/(1+np.abs(old_precision)))))
            mean_change=float(np.max(np.abs(mean-before_mean)))
            variance_change=float(np.max(np.abs(np.diag(cov)-before_diag)/(1+np.abs(before_diag))))
            self.iteration_records.append(dict(sweep=sweep+1,max_mean_change_K=mean_change,
                max_relative_variance_change=variance_change,max_relative_site_change=largest_site_change,
                skipped_sites=skipped,damping_backtracks=backtracks))
            if sweep>=3 and mean_change<.001 and variance_change<.001 and largest_site_change<.001 and skipped==0:
                break
        self.ep_converged=bool(mean_change<.001 and variance_change<.001 and largest_site_change<.001 and skipped==0)
        self.ep_site_precisions=[a for a,b in sites];self.ep_site_naturals=[b for a,b in sites]
        for record,factor in zip(records,factors):
            if factor['kind']=='upper_bound':
                record['final_mean_K']=float(mean[factor['indices'][0]])
                record['final_mean_violation_K']=max(0.,record['final_mean_K']-factor['upper_K'])
            elif factor['kind']=='intersection':
                a,b=factor['indices'];record['final_difference_K']=float(mean[a]-mean[b])
        self.factor_records=records
        return mean,cov

    def predict(self,requests,full_cov=True,budget=False):
        mean,cov,parts=self.base.predict(requests,full_cov,budget)
        cross=self.base.cross(requests,self.requests)
        white=solve_triangular(self.cholesky,cross.T,lower=True,check_finite=False)
        mean=mean+white.T@self.white_mean
        delta=self.white_covariance-np.eye(len(self.requests))
        if full_cov:
            cov=cov+white.T@delta@white
            cov=(cov+cov.T)/2
        else:
            cov=cov+np.sum(white*(delta@white),axis=0)
        # Budget fields describe the pre-coordination Gaussian model only.
        return mean,cov,parts

    @classmethod
    def from_saved(cls,base,directory):
        """Restore frozen joint moments for reporting; no likelihood is refitted."""
        self=cls.__new__(cls);self.base=base
        frame=pd.read_csv(directory/'phase_candidate_requests.csv')
        if 'op' in frame:
            frame['op']=frame.op.fillna(0)
        self.requests=frame.to_dict('records')
        saved=np.load(directory/'coordination_posterior.npz')
        for key in ('initial_mean','initial_covariance','updated_mean','updated_covariance','white_mean','white_covariance'):
            setattr(self,key,saved[key])
        self.cholesky=np.linalg.cholesky(self.initial_covariance)
        numerical=json.loads((directory/'coordination_numerics.json').read_text())
        self.ep_converged=bool(numerical['ep_converged'])
        self.iteration_records=pd.read_csv(directory/'coordination_iterations.csv').to_dict('records')
        return self

    def save(self,directory):
        pd.DataFrame(self.factor_records).to_csv(directory/'phase_factor_diagnostics.csv',index=False)
        numerical=dict(candidate_function_values=len(self.requests),physical_factor_count=len(self.factors),
            covariance_eigenvalue_floor_K2=self.numerical_covariance_floor_K2,
            minimum_initial_eigenvalue_after_floor_K2=float(np.linalg.eigvalsh(self.initial_covariance).min()),
            minimum_updated_eigenvalue_K2=float(np.linalg.eigvalsh(self.updated_covariance).min()),
            approximation='Damped expectation propagation; each old site is removed before updating its likelihood',
            ep_converged=self.ep_converged,ep_sweeps=len(self.iteration_records),
            fractional_max_sites=sum(r.get('fractional_EP_power',1.)<1. for r in self.factor_records),
            minimum_fractional_power=min(r.get('fractional_EP_power',1.) for r in self.factor_records))
        (directory/'coordination_numerics.json').write_text(json.dumps(numerical,indent=2))
        pd.DataFrame(self.single_pass_factor_records).to_csv(directory/'single_pass_factor_diagnostics.csv',index=False)
        pd.DataFrame(self.iteration_records).to_csv(directory/'coordination_iterations.csv',index=False)
        site_parameters=[dict(factor_number=i,kind=factor['kind'],precision=precision.tolist(),natural=natural.tolist())
            for i,(factor,precision,natural) in enumerate(zip(self.factors,self.ep_site_precisions,self.ep_site_naturals))]
        (directory/'phase_site_parameters.json').write_text(json.dumps(site_parameters,indent=2))
        pd.DataFrame(self.requests).to_csv(directory/'phase_candidate_requests.csv',index=False)
        np.savez_compressed(directory/'coordination_posterior.npz',initial_mean=self.initial_mean,
            initial_covariance=self.initial_covariance,updated_mean=self.updated_mean,
            updated_covariance=self.updated_covariance,cholesky=self.cholesky,
            white_mean=self.white_mean,white_covariance=self.white_covariance,
            single_pass_mean=self.single_pass_mean,single_pass_covariance=self.single_pass_covariance)
