"""Option1: correlated two-task pure-property GP + conditional activity GP.

New implementation; legacy property/mixture models remain untouched. Log-space
pure posterior is used once as a correlated prior for SLE feedback. No Hformation.
"""
import numpy as np,torch
from scipy.optimize import minimize
from models.composition_pair_activity_gp import molecular_fingerprints
from models.hybrid_descriptor_nrtl import GlobalHybridNRTL
D=torch.float64
class PureFusionMTGP:
    def __init__(self,records):
        self.records=records.copy();self.keys=sorted(records.primary_key.unique());self.ids={k:i for i,k in enumerate(self.keys)}
        self.features=molecular_fingerprints(self.keys);self.task=records.task.to_numpy(int);self.row=np.array([self.ids[k] for k in records.primary_key])
        logy=np.log(records.value.to_numpy(float));self.mean=np.array([logy[self.task==t].mean() for t in [0,1]]);self.scale=np.array([max(.1,logy[self.task==t].std()) for t in [0,1]])
        self.y=(logy-self.mean[self.task])/self.scale[self.task]
        sd=records.source_sd.to_numpy(float);self.source_var=np.log1p((np.nan_to_num(sd)/records.value.to_numpy())**2)/self.scale[self.task]**2
    def kernel(self,fa,ta,fb,tb,z):
        dist=((fa[:,None,:]-fb[None,:,:])**2).sum(-1)
        rho=.95*torch.tanh(z[3]);v=torch.exp(z[1:3]);B=torch.stack([torch.stack([v[0]**2,rho*v[0]*v[1]]),torch.stack([rho*v[0]*v[1],v[1]**2])])
        return torch.exp(-.5*dist/torch.exp(2*z[0]))*B[ta[:,None],tb[None,:]]
    def fit(self):
        torch.set_num_threads(1);f=torch.tensor(self.features[self.row],dtype=D);t=torch.tensor(self.task);y=torch.tensor(self.y,dtype=D)
        def objective(q):
            z=torch.tensor(q,dtype=D,requires_grad=True)
            K=self.kernel(f,t,f,t,z)+torch.diag(torch.tensor(self.source_var,dtype=D)+torch.exp(2*z[4:6])[t]+1e-8)
            L=torch.linalg.cholesky(K);a=torch.cholesky_solve(y[:,None],L)[:,0]
            loss=.5*y@a+L.diag().log().sum()+len(y)/2*np.log(2*np.pi)+.5*(z[:4]**2).sum()+.5*((z[4:6]+2.)**2).sum()
            loss.backward();return float(loss.detach()),z.grad.numpy()
        fit=minimize(objective,np.array([0.,0.,0.,0.,-2.,-2.]),jac=True,method='L-BFGS-B',bounds=[(-2.3,1.6),(-3,3),(-3,3),(-3,3),(-6,0),(-6,0)],options=dict(maxiter=300,ftol=1e-10))
        self.theta=fit.x;self.record=dict(success=bool(fit.success),message=str(fit.message),n_observations=len(self.y),n_compounds=len(self.keys),objective=float(fit.fun),theta=fit.x.tolist(),tasks=['log Tm [K]','log Hfus [J/mol]'],source_uncertainty='Reported/source spread log-space delta approximation; missing physical SD unassigned',statistical_task_residual_SD=np.exp(fit.x[4:6]).tolist(),noise_note='Learned task residual is model/statistical noise, not a fabricated reported source SD',encoder='Normalized Morgan count1024 radius2; no target-selected features',mean_log=self.mean.tolist(),scale_log=self.scale.tolist())
        return self
    def posterior(self,keys):
        ff=molecular_fingerprints(keys);fq=torch.tensor(np.repeat(ff,2,axis=0),dtype=D);tq=torch.tensor(np.tile([0,1],len(keys)))
        f=torch.tensor(self.features[self.row],dtype=D);t=torch.tensor(self.task);z=torch.tensor(self.theta,dtype=D)
        with torch.no_grad():
            K=self.kernel(f,t,f,t,z)+torch.diag(torch.tensor(self.source_var,dtype=D)+torch.exp(2*z[4:6])[t]+1e-8)
            L=torch.linalg.cholesky(K);cross=self.kernel(fq,tq,f,t,z);mu=cross@torch.cholesky_solve(torch.tensor(self.y,dtype=D)[:,None],L)[:,0]
            C=self.kernel(fq,tq,fq,tq,z)-cross@torch.cholesky_solve(cross.T,L)
        scales=np.tile(self.scale,len(keys));mu=mu.numpy()*scales+np.tile(self.mean,len(keys));C=C.numpy()*scales[:,None]*scales[None,:];C=(C+C.T)/2
        return mu,C+np.eye(len(mu))*1e-9

def condition_log_property(mean,cov,index,value,source_sd,numerical_sd):
    """One NEW independent measurement; not a pseudo-label from mixture fitting."""
    scale=np.sqrt(np.log1p(((source_sd if source_sd is not None and np.isfinite(source_sd) else numerical_sd)/value)**2))
    gain=cov[:,index]/(cov[index,index]+scale*scale)
    m=mean+gain*(np.log(value)-mean[index]);C=cov-np.outer(gain,cov[index]);return m,(C+C.T)/2+np.eye(len(m))*1e-10

class JointPureActivityGP(GlobalHybridNRTL):
    def __init__(self,frame,keys,mean_log,cov_log,pairs,feedback=True,method='direct_activity_descriptor'):
        self.property_keys=sorted(keys)
        if list(keys)!=self.property_keys:raise ValueError('Pure prior keys must be sorted, interleaved Tm,Hfus')
        self.pure_log_mean=np.asarray(mean_log);self.pure_log_cov=np.asarray(cov_log);self.pure_L=np.linalg.cholesky(self.pure_log_cov)
        means=np.exp(self.pure_log_mean+.5*np.diag(self.pure_log_cov)).reshape(-1,2)
        pure={k:dict(Tm_K=means[i,0],Hfus_J_per_mol=means[i,1],Tm_std_K=None,Hfus_std_J_per_mol=None) for i,k in enumerate(keys)}
        super().__init__(frame,pure,pairs,method=method,phase_factor=True)
        self.feedback=bool(feedback);self.initial=np.r_[self.initial,np.zeros(len(mean_log))];self.lower=np.full(len(self.initial),-np.inf);self.upper=np.full(len(self.initial),np.inf)
    def _ordered(self,z,x,T,i,j):
        value=super()._ordered(z,x,T,i,j)
        return value*(1-x) if self.is_direct else value
    def _pure_tensor(self,z):
        logs=torch.tensor(self.pure_log_mean,dtype=D)[None,:]+z[:,self.latent_count:]@torch.tensor(self.pure_L,dtype=D).T
        vals=torch.exp(logs).reshape(len(z),len(self.keys),2);return vals[:,:,0],vals[:,:,1]
    def fit(self,max_nfev=300):
        if self.feedback:
            super().fit(max_nfev=max_nfev)
        else:
            from scipy.optimize import least_squares
            def full(v):return torch.cat((v,torch.zeros(len(self.pure_log_mean),dtype=D)))
            cache={}
            def evaluate(v):
                if 'x' not in cache or not np.array_equal(v,cache['x']):
                    z=torch.tensor(v,dtype=D,requires_grad=True);r=self._residual(full(z));J=torch.autograd.functional.jacobian(lambda q:self._residual(full(q)),z,vectorize=True);cache.update(x=v.copy(),r=r.detach().numpy(),J=J.detach().numpy())
                return cache
            fit=least_squares(lambda v:evaluate(v)['r'],self.initial[:self.latent_count],jac=lambda v:evaluate(v)['J'],max_nfev=max_nfev,x_scale='jac',ftol=1e-7,xtol=1e-7,gtol=1e-6)
            self.map=np.r_[fit.x,np.zeros(len(self.pure_log_mean))];z=torch.tensor(self.map,dtype=D,requires_grad=True)
            J=torch.autograd.functional.jacobian(self._data_residual,z,vectorize=True).detach().numpy();A=J[:,:self.latent_count];B=J[:,self.latent_count:]
            C=np.linalg.inv(A.T@A+np.eye(self.latent_count));sensitivity=-C@A.T@B
            self.covariance=np.block([[C+sensitivity@sensitivity.T,sensitivity],[sensitivity.T,np.eye(len(B.T))]])
            self.data_jacobian=J;self.record=dict(success=bool(fit.success),message=str(fit.message),nfev=int(fit.nfev),objective=float(fit.cost),n_parameters=len(self.map),data_jacobian_rank=int(np.linalg.matrix_rank(J)),uncertainty='Linear-response cut Gaussian: pure marginal remains its joint MTGPR prior; conditional activity response and covariance propagated')
        self.record.update(option='B_joint_feedback' if self.feedback else 'A_no_feedback_control',pure_prior='Correlated log Tm/log Hfus MTGPR posterior, used once; no independent per-property priors appended',uncertainty_method='GaussNewton/Laplace' if self.feedback else 'Linear-response cut Gaussian',sampling='Unclipped Gaussian latent draws; positive pure properties by exp transform; root failures retained',scope='One shared compound property vector across all pairs; no formation-enthalpy task; pure and mixture covariance preserved')
        return self
    def sample(self,n=32,seed=20261216):
        ev,V=np.linalg.eigh(self.covariance);return self.map+np.random.default_rng(seed).normal(size=(n,len(self.map)))@(V*np.sqrt(np.maximum(ev,0))).T
    def property_draws(self,z):
        q=np.atleast_2d(z);return np.exp(self.pure_log_mean+q[:,self.latent_count:]@self.pure_L.T).reshape(len(q),len(self.keys),2)
