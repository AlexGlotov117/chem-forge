"""Hard-monotone quartic branch experts with Gaussian partner coefficient priors."""
import json
import hashlib
import numpy as np
import torch
from scipy.special import betainc,comb,expit
from scipy.optimize import least_squares,minimize
from models.thermodynamic_mean_experts import baseline
DTYPE=torch.float64
R=8.31446261815324

def bases(x):
    x=np.asarray(x,dtype=float)
    integral=np.column_stack([1-betainc(k+1,4-k,x) for k in range(4)])
    slope=np.column_stack([4*comb(3,k)*x**k*(1-x)**(3-k) for k in range(4)])
    return integral,slope

def projection(tm,h,pair):
    x=np.linspace(.1,1,19);i,_=bases(x)
    target=baseline(x,tm,h,*pair)
    def residual(z):
        w=np.exp(np.r_[z[1:],0.]-max(0.,float(np.max(z[1:]))));w/=w.sum()
        return (tm-(tm-1)*expit(z[0])*(i@w)-target)/30.
    result=least_squares(residual,[-.3,0.,0.,0.],bounds=(-8,8),max_nfev=150)
    return result.x

class MonotoneBernsteinExperts:
    """One expert per compound; four latent shape parameters per training partner.

    T=Tm-D sum_k w_k I_k(x); I_k=integral_x^1 4 B_(k,3).
    0<D<Tm-1, w=softmax(logits)>0. Slope is positive cubic,
    curvature is quadratic: at most two inflections over [0,1].
    """
    def __init__(self,training,properties,metadata,pairs,mean_kind,mode):
        self.training=training;self.properties=properties;self.metadata=metadata
        self.pairs=pairs;self.mean_kind=mean_kind;self.mode=mode
        self.keys=sorted(training.primary_key.unique());self.specs={};self.task_map={}
        centers=[];precision=[];task_primary=[];offset=0
        for primary,frame in training.groupby('primary_key',sort=True):
            p=properties[primary];partners=sorted(frame.partner_key.unique())
            desc=frame.groupby('partner_key').partner_descriptor.first().to_dict()
            low=min(desc.values());span=max(desc.values())-low
            d=np.array([(desc[k]-low)/(span or 1.) for k in partners])
            shared=np.exp(-.5*(d[:,None]-d[None,:])**2) if mode=='descriptor' else np.ones((len(d),len(d)))
            kernel=.8*np.eye(len(d))+.2*shared
            center=[]
            for partner in partners:
                row=frame[frame.partner_key.eq(partner)].iloc[0]
                pair=pairs.get(row.system,{})
                ab=(float(pair.get('a',0.)),float(pair.get('b',0.)),primary==pair.get('first_key',primary))
                if mean_kind=='ideal':
                    ab=(0.,0.,True)
                center.append(projection(p['Tm_K'],p['Hfus_J_per_mol'],ab))
                self.task_map[(primary,partner)]=offset
                offset+=1;task_primary.append(self.keys.index(primary))
            spec=dict(primary=primary,name=p['component_name'],partners=partners,descriptors=desc,
                descriptor_min=low,descriptor_span=span,scaled_descriptors=d,
                start=offset-len(partners),stop=offset,center=np.array(center),kernel=kernel,inverse=np.linalg.inv(kernel),
                property=p)
            self.specs[primary]=spec;centers.extend(center)
            precision.append(np.kron(np.linalg.inv(kernel)/1.5**2,np.eye(4)))
        from scipy.linalg import block_diag
        self.n_tasks=offset;self.center=np.array(centers).reshape(-1)
        self.prior_precision=torch.tensor(block_diag(*precision),dtype=DTYPE)
        self.task_primary=torch.tensor(task_primary,dtype=torch.long)
        self.source_parameters=[];initial=list(self.center);self.bounds=[(-10.,10.)]*len(initial)
        for primary in self.keys:
            spec=self.specs[primary];p=spec['property']
            for kind,field,sdfield in [('Tm','Tm_K','Tm_std_K'),('Hfus','Hfus_J_per_mol','Hfus_std_J_per_mol')]:
                value=float(p[field]);sd=p[sdfield]
                info=dict(value=value,index=None,log_scale=0.,log_center=np.log(value),prior='fixed conditional; source SD unassigned')
                if kind=='Tm' and p['Tm_source_type']!='literature':
                    info.update(index=len(initial),log_scale=1.,prior='unanchored SLE-derived reference; no independent pure-property likelihood')
                    initial.append(0.);self.bounds.append((np.log(100/value),np.log(2000/value)))
                elif sd is not None and sd>0:
                    scale=float(np.sqrt(np.log1p((sd/value)**2)))
                    info.update(index=len(initial),log_scale=scale,log_center=np.log(value)-.5*scale**2,
                        prior='supported source spread; positive lognormal prior')
                    self.source_parameters.append(len(initial));initial.append(0.);self.bounds.append((-5.,5.))
                spec[kind]=info
        self.initial=np.array(initial);self.center_t=torch.tensor(self.center,dtype=DTYPE)
        self.fit_record={};self.draw_cache=None

    def request(self,system,c,x):
        m=self.metadata[(system,c)]
        return dict(primary_key=m['primary_key'],partner_key=m['partner_key'],partner_descriptor=float(m['partner_descriptor']),x_i=float(x))

    def pack(self,requests):
        ids=[self.task_map[(r['primary_key'],r['partner_key'])] for r in requests]
        i,b=bases([r['x_i'] for r in requests])
        return torch.tensor(ids,dtype=torch.long),torch.tensor(i,dtype=DTYPE),torch.tensor(b,dtype=DTYPE)

    def pure(self,z):
        vals=[]
        for kind in ['Tm','Hfus']:
            current=[]
            for key in self.keys:
                p=self.specs[key][kind]
                current.append(torch.tensor(p['value'],dtype=DTYPE) if p['index'] is None else
                    torch.exp(p['log_center']+p['log_scale']*z[p['index']]))
            vals.append(torch.stack(current))
        return vals

    def evaluate(self,z,packed,derivative=False):
        task,i,b=packed
        tm,_=self.pure(z)
        coefficients=z[:len(self.center)].reshape(-1,4)[task]
        weight=torch.softmax(torch.cat((coefficients[:,1:],torch.zeros((len(task),1),dtype=DTYPE)),dim=1),dim=1)
        t=tm[self.task_primary[task]]
        depth=(t-1.)*torch.sigmoid(coefficients[:,0])
        return depth*torch.sum(weight*b,dim=1) if derivative else t-depth*torch.sum(weight*i,dim=1)

    def configure(self,assignments,noise_rows,holdout):
        own=[];other=[];observed=[];sd=[];bound_sd=[]
        for r in self.training.itertuples(index=False):
            own.append(self.request(r.system,r.component_index,r.x_i))
            c=1-r.component_index
            other.append(self.request(r.system,c,r.x1 if c==0 else 1-r.x1))
            n=noise_rows[(r.system,r.source_row)]['reported_model_sd_K'] or 0.
            observed.append(r.T_K);sd.append(np.sqrt(n*n+4.+.01));bound_sd.append(np.sqrt(n*n+4.+1.))
        self.own=self.pack(own);self.other=self.pack(other)
        self.y=torch.tensor(observed,dtype=DTYPE);self.sd=torch.tensor(sd,dtype=DTYPE)
        self.bound_sd=torch.tensor(bound_sd,dtype=DTYPE)
        u=assignments[assignments.branch_component_index.isna()&assignments.mixture.ne(holdout)]
        req0=[];req1=[];uy=[];us=[]
        for _,r in u.iterrows():
            req0.append(self.request(r.mixture,0,r.x1));req1.append(self.request(r.mixture,1,1-r.x1))
            n=noise_rows[(r.mixture,int(r['Source Row']))]['reported_model_sd_K'] or 0.
            uy.append(r.T_K);us.append(np.sqrt(n*n+4.+.01))
        self.unknown0=self.pack(req0);self.unknown1=self.pack(req1)
        self.uy=torch.tensor(uy,dtype=DTYPE);self.us=torch.tensor(us,dtype=DTYPE)
        self.brackets=[];bl=[];br=[]
        for system,g in self.training.groupby('system'):
            lo=float(g[g.component_index.eq(1)].x1.max());hi=float(g[g.component_index.eq(0)].x1.min())
            if lo>=hi:
                continue
            self.brackets.append(dict(system=system,lower_x1=lo,upper_x1=hi))
            for x in [lo,hi]:
                bl.append(self.request(system,0,x));br.append(self.request(system,1,1-x))
        self.bracket0=self.pack(bl);self.bracket1=self.pack(br)
        req=[];a=[];b=[];first=[];primary=[];endpoints=[]
        for key,spec in self.specs.items():
            for partner in spec['partners']:
                row=self.training[self.training.primary_key.eq(key)&self.training.partner_key.eq(partner)].iloc[0]
                pair=self.pairs.get(row.system,{})
                aa=float(pair.get('a',0.)) if self.mean_kind=='van_laar' else 0.
                bb=float(pair.get('b',0.)) if self.mean_kind=='van_laar' else 0.
                for x in np.linspace(.1,.9,9):
                    req.append(self.request(row.system,int(row.component_index),x))
                    a.append(aa);b.append(bb);first.append(key==pair.get('first_key',key));primary.append(self.keys.index(key))
                endpoints.append(self.request(row.system,int(row.component_index),1.))
        self.thermo=self.pack(req);self.endpoints=self.pack(endpoints)
        x=np.array([r['x_i'] for r in req]);a=np.array(a);b=np.array(b);first=np.array(first)
        u=np.exp(b);v=np.exp(-b)
        lg=np.where(first,a*u*(v*(1-x)/(u*x+v*(1-x)))**2,a*v*(u*(1-x)/(v*x+u*(1-x)))**2)
        self.log_activity=torch.tensor(np.log(x)+lg,dtype=DTYPE)
        self.thermo_primary=torch.tensor(primary,dtype=torch.long)

    def loss(self,z,parts=False):
        own=self.evaluate(z,self.own);foreign=self.evaluate(z,self.other)
        assigned=.5*torch.sum(((own-self.y)/self.sd)**2)
        stability=-torch.special.log_ndtr((self.y-foreign)/self.bound_sd).sum()
        unknown=torch.maximum(self.evaluate(z,self.unknown0),self.evaluate(z,self.unknown1))
        minima=.5*torch.sum(((unknown-self.uy)/self.us)**2)
        difference=self.evaluate(z,self.bracket0)-self.evaluate(z,self.bracket1)
        signs=torch.tensor([-1.,1.]*len(self.brackets),dtype=DTYPE)
        brackets=-torch.special.log_ndtr(signs*difference).sum()
        residual=z[:len(self.center)]-self.center_t
        sharing=.5*residual@self.prior_precision@residual
        source=.5*sum(z[i]**2 for i in self.source_parameters)
        tm,h=self.pure(z)
        t=tm[self.thermo_primary];hh=h[self.thermo_primary]
        denominator=1/t-R/hh*self.log_activity
        target=1/denominator.clamp_min(1/5000.)
        thermo=.5*torch.sum(((self.evaluate(z,self.thermo)-target)/30.)**2)
        slope=self.evaluate(z,self.endpoints,True)
        target_slope=R*tm[self.task_primary]**2/h[self.task_primary]
        boundary=.5*torch.sum((torch.log(slope/target_slope)/.5)**2)
        terms=dict(assigned=assigned,other_branch_stability=stability,unassigned_minima=minima,
            intersection_brackets=brackets,partner_gaussian_prior=sharing,source_property_prior=source,
            thermodynamic_curve_prior=thermo,near_pure_slope_prior=boundary)
        return terms if parts else sum(terms.values())

    def fit(self):
        best=[np.inf,None];attempts=[]
        def objective(values):
            z=torch.tensor(values,dtype=DTYPE,requires_grad=True)
            value=self.loss(z);value.backward()
            loss=float(value.detach());gradient=z.grad.detach().numpy()
            if np.isfinite(loss) and loss<best[0]:
                best[:]=[loss,values.copy()]
            return loss,gradient
        starts=[self.initial.copy()]
        alt=self.initial.copy();alt[:len(self.center)].reshape(-1,4)[:,1:]*=.4;starts.append(alt)
        for start in starts:
            result=minimize(objective,start,jac=True,method='L-BFGS-B',bounds=self.bounds,
                options=dict(maxiter=1200,ftol=1e-11,gtol=1e-5,maxls=40))
            attempts.append(dict(success=bool(result.success),message=str(result.message),iterations=int(result.nit),objective=float(result.fun)))
        if best[1] is None:
            raise RuntimeError('No finite structural fit')
        self.map=best[1]
        z=torch.tensor(self.map,dtype=DTYPE,requires_grad=True)
        hessian=torch.autograd.functional.hessian(self.loss,z,vectorize=True).detach().numpy()
        hessian=(hessian+hessian.T)/2
        eigen,vectors=np.linalg.eigh(hessian);floor=1e-6
        self.covariance=(vectors/np.maximum(eigen,floor))@vectors.T
        terms=self.loss(z,True)
        self.fit_record=dict(objective=best[0],attempts=attempts,
            any_optimizer_success=any(r['success'] for r in attempts),
            loss_terms={k:float(v.detach()) for k,v in terms.items()},
            laplace_minimum_hessian_eigenvalue=float(eigen.min()),laplace_eigenvalue_floor=floor,
            laplace_floored_eigenvalues=int((eigen<floor).sum()),
            uncertainty='Joint parameter Laplace approximation; nonlinear samples preserve branch shape. Kernel hyperparameters fixed; source-property and shape correlations included.')
        self.refresh_covariance()
        return self

    def residual_vector(self,z):
        own=self.evaluate(z,self.own);foreign=self.evaluate(z,self.other)
        unknown=torch.maximum(self.evaluate(z,self.unknown0),self.evaluate(z,self.unknown1))
        difference=self.evaluate(z,self.bracket0)-self.evaluate(z,self.bracket1)
        signs=torch.tensor([-1.,1.]*len(self.brackets),dtype=DTYPE)
        residual=z[:len(self.center)]-self.center_t
        chol=torch.linalg.cholesky(self.prior_precision)
        tm,h=self.pure(z)
        t=tm[self.thermo_primary];hh=h[self.thermo_primary]
        denominator=1/t-R/hh*self.log_activity
        target=1/denominator.clamp_min(1/5000.)
        slope=self.evaluate(z,self.endpoints,True)
        target_slope=R*tm[self.task_primary]**2/h[self.task_primary]
        probit=lambda value:torch.sqrt((-2*torch.special.log_ndtr(value)).clamp_min(1e-14))
        terms=[(own-self.y)/self.sd,probit((self.y-foreign)/self.bound_sd),
            (unknown-self.uy)/self.us,probit(signs*difference),chol.T@residual,
            z[self.source_parameters],(self.evaluate(z,self.thermo)-target)/30.,
            torch.log(slope/target_slope)/.5]
        return torch.cat(terms)

    def refresh_covariance(self):
        """Positive local residual Gauss-Newton metric; not a full Bayesian posterior."""
        z=torch.tensor(self.map,dtype=DTYPE,requires_grad=True)
        jac=torch.autograd.functional.jacobian(self.residual_vector,z,vectorize=True).detach().numpy()
        information=jac.T@jac
        eigen,vectors=np.linalg.eigh((information+information.T)/2)
        floor=1e-8
        self.covariance=(vectors/np.maximum(eigen,floor))@vectors.T
        self.draw_cache=None
        self.fit_record.update(covariance_approximation='residual_Gauss_Newton_v1',
            gauss_newton_minimum_eigenvalue=float(eigen.min()),
            gauss_newton_floored_eigenvalues=int((eigen<floor).sum()),
            uncertainty='Local residual Gauss-Newton Gaussian approximation around joint MAP; nonlinear bounded samples preserve shape. Full observed-Hessian negative curvature is retained as a diagnostic. Not MCMC.')
        return self

    def refine_map(self):
        """Solve the same residual objective with a scaled trust-region method."""
        cache={}
        def evaluate(values):
            if 'x' not in cache or not np.array_equal(values,cache['x']):
                z=torch.tensor(values,dtype=DTYPE,requires_grad=True)
                r=self.residual_vector(z).detach().numpy()
                jac=torch.autograd.functional.jacobian(self.residual_vector,z,vectorize=True).detach().numpy()
                cache.update(x=values.copy(),residual=r,jacobian=jac)
            return cache
        bounds=np.array(self.bounds)
        start=np.clip(self.map,bounds[:,0]+1e-9,bounds[:,1]-1e-9)
        fit=least_squares(lambda x:evaluate(x)['residual'],start,
            jac=lambda x:evaluate(x)['jacobian'],bounds=(bounds[:,0],bounds[:,1]),
            method='trf',tr_solver='lsmr',x_scale='jac',max_nfev=250,
            ftol=1e-9,xtol=1e-9,gtol=1e-7,tr_options=dict(regularize=True,maxiter=500))
        old_value=float(self.loss(torch.tensor(self.map,dtype=DTYPE)))
        new_value=float(self.loss(torch.tensor(fit.x,dtype=DTYPE)))
        accepted=new_value<=old_value+1e-8
        if accepted:
            self.map=fit.x
        self.fit_record.update(map_solver='residual_trust_region_v2',
            pre_refinement_objective=old_value,objective=min(old_value,new_value),
            trust_region_refinement=dict(success=bool(fit.success),message=str(fit.message),
                evaluations=int(fit.nfev),optimality=float(fit.optimality),accepted=accepted,
                objective=new_value),final_optimizer_success=bool(fit.success and accepted))
        self.fit_record['any_optimizer_success']=bool(self.fit_record.get('any_optimizer_success',False) or (fit.success and accepted))
        terms=self.loss(torch.tensor(self.map,dtype=DTYPE),True)
        self.fit_record['loss_terms']={k:float(v.detach()) for k,v in terms.items()}
        self.refresh_covariance()
        return self

    def sample(self,n=512):
        if self.draw_cache is not None and self.draw_cache['n']==n:
            return self.draw_cache
        seed=int(hashlib.sha256((self.mean_kind+self.mode).encode()).hexdigest()[:8],16)^20261201
        rng=np.random.default_rng(seed);e,v=np.linalg.eigh(self.covariance)
        z=self.map[None,:]+rng.standard_normal((n,len(self.map)))@(v*np.sqrt(np.maximum(e,0))).T
        bounds=np.array(self.bounds)
        clipped=(z<bounds[:,0])|(z>bounds[:,1])
        z=np.clip(z,bounds[:,0],bounds[:,1])
        coeff=z[:,:len(self.center)].reshape(n,self.n_tasks,4)
        tm=np.zeros((n,len(self.keys)));h=tm.copy()
        for j,key in enumerate(self.keys):
            for kind,output in [('Tm',tm),('Hfus',h)]:
                p=self.specs[key][kind]
                output[:,j]=p['value'] if p['index'] is None else np.exp(p['log_center']+p['log_scale']*z[:,p['index']])
        all_coeff={}
        for key,spec in self.specs.items():
            for k,partner in enumerate(spec['partners']):
                all_coeff[(key,partner)]=coeff[:,spec['start']+k,:]
            known=set(spec['partners'])
            unseen={m['partner_key']:float(m['partner_descriptor']) for (s,c),m in self.metadata.items()
                if m['primary_key']==key and m['partner_key'] not in known}
            if unseen:
                partners=sorted(unseen)
                dx=np.array([(unseen[k]-spec['descriptor_min'])/(spec['descriptor_span'] or 1.) for k in partners])
                cross=.2*(np.exp(-.5*(dx[:,None]-spec['scaled_descriptors'][None,:])**2) if self.mode=='descriptor' else np.ones((len(dx),len(known))))
                kernel=.8*np.eye(len(dx))+.2*(np.exp(-.5*(dx[:,None]-dx[None,:])**2) if self.mode=='descriptor' else np.ones((len(dx),len(dx))))
                gain=cross@spec['inverse'];cov=kernel-gain@cross.T
                ev,vec=np.linalg.eigh(cov)
                innovation=np.einsum('ab,nbc->nac',vec*np.sqrt(np.maximum(ev,0)),rng.standard_normal((n,len(dx),4)))*1.5
                trained=coeff[:,spec['start']:spec['stop'],:]-spec['center'][None,:,:]
                transferred=np.einsum('ab,nbc->nac',gain,trained)+innovation
                p=spec['property'];center=projection(p['Tm_K'],p['Hfus_J_per_mol'],(0.,0.,True))
                for k,partner in enumerate(partners):
                    all_coeff[(key,partner)]=np.clip(center+transferred[:,k,:],-10,10)
        self.draw_cache=dict(n=n,coefficient=all_coeff,Tm=tm,Hfus=h,parameter_draws=z,
            bounded_laplace_clipping_fraction=float(clipped.mean()),samples_with_any_clipping=float(clipped.any(axis=1).mean()))
        return self.draw_cache

    def draws(self,requests,n=512):
        sample=self.sample(n);out=[]
        for r in requests:
            j=self.keys.index(r['primary_key']);tm=sample['Tm'][:,j]
            z=sample['coefficient'][(r['primary_key'],r['partner_key'])]
            logits=np.column_stack((z[:,1:],np.zeros(n)));logits-=logits.max(axis=1)[:,None]
            w=np.exp(logits);w/=w.sum(axis=1)[:,None]
            depth=(tm-1)*expit(z[:,0])
            i,b=bases([r['x_i']])
            out.append(depth*(w@b[0]) if r.get('op',0)==1 else tm-depth*(w@i[0]))
        return np.array(out)

    def predict(self,requests,full_cov=True,budget=False):
        values=self.draws(requests)
        covariance=np.cov(values) if full_cov else values.var(axis=1,ddof=1)
        if full_cov:
            covariance=np.atleast_2d(covariance)
        return values.mean(axis=1),covariance,None

    def save(self,folder):
        np.savez_compressed(folder/'structural_posterior.npz',map=self.map,covariance=self.covariance,
            initial=self.initial,center=self.center,bounds=np.array(self.bounds))
        (folder/'fit.json').write_text(json.dumps(self.fit_record,indent=2))
