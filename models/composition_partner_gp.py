"""GPyTorch composition/partner GPs: temperature never enters a kernel."""
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
import gpytorch
from scipy.optimize import minimize
from models.partner_sharing_gp import PartnerKernel, PartnerExactGP, PartnerSharingGP, DTYPE


def collapse_anchors(frame):
    """Equivalent Gaussian compression of coincident x=1, gamma=1 constraints.

    Once T is removed, all 100 virtual rows of a branch have identical inputs.
    Their precision is preserved by dividing fixed noise variance by the count.
    Selected experimental rows are never pooled or reselected.
    """
    observed=frame[frame.data_role.ne('virtual_pure_endpoint')].copy()
    observed['replicate_count']=1
    anchors=[]
    for _,group in frame[frame.data_role.eq('virtual_pure_endpoint')].groupby(['system','component_index']):
        if not np.allclose(group.x_i,1) or not np.allclose(group.gamma,1):
            raise ValueError('Virtual boundary rows differ from x=1, gamma=1')
        row=group.iloc[0].copy()
        row['replicate_count']=int(group.replicate_count.sum()) if 'replicate_count' in group else len(group)
        anchors.append(row)
    return pd.concat([observed,pd.DataFrame(anchors)],ignore_index=True)


def fit_private_x(frame):
    """Training-only penalized MLL of a one-dimensional RQ GP."""
    x=torch.tensor(2*frame.x_i.to_numpy(float)-1,dtype=DTYPE)
    y=torch.tensor(np.log(frame.gamma.to_numpy(float)),dtype=DTYPE)
    diagonal=torch.tensor(1.01e-6/frame.replicate_count.to_numpy(float),dtype=DTYPE)
    distance=(x[:,None]-x[None,:]).square()
    best={'value':np.inf}
    attempts=[]
    def objective(values):
        p=torch.tensor(values,dtype=DTYPE,requires_grad=True)
        variance,length,alpha=p.exp()
        covariance=variance*(1+distance/(2*alpha*length.square())).pow(-alpha)+torch.diag(diagonal)
        try:
            factor=torch.linalg.cholesky(covariance)
            weights=torch.cholesky_solve(y[:,None],factor).squeeze(-1)
            nll=.5*(y@weights)+factor.diag().log().sum()+.5*len(y)*np.log(2*np.pi)
            penalty=.5*((p/p.new_tensor([3.,1.5,1.5])).square().sum())
            loss=nll+penalty
            loss.backward()
            value=float(loss.detach());gradient=p.grad.numpy()
            if not np.isfinite(value) or not np.isfinite(gradient).all():
                return np.inf,np.zeros(3)
            if value<best['value']:
                best.update(value=value,parameters=np.array(values).copy(),nll=float(nll.detach()),penalty=float(penalty.detach()))
            return value,gradient
        except RuntimeError:
            return np.inf,np.zeros(3)
    for ell in (.1,.5,2.):
        initial=np.log([max(.1,float(np.var(y.numpy()))),ell,1.])
        result=minimize(objective,initial,jac=True,method='L-BFGS-B',
            bounds=[(-12,12),(-5,4),(-5,5)],options={'maxiter':120,'ftol':1e-11,'gtol':1e-6})
        attempts.append(dict(initial_lengthscale=ell,success=bool(result.success),
            message=str(result.message),iterations=int(result.nit)))
    if 'parameters' not in best:
        raise RuntimeError('No finite one-dimensional private-kernel fit')
    variance,length,alpha=np.exp(best['parameters'])
    return dict(variance=float(variance),lengthscale=float(length),alpha=float(alpha),
        white_variance=1e-8,likelihood_variance=1e-6,input_min=[0.,0.],input_max=[1.,1.],
        fit=dict(objective=best['value'],negative_log_marginal_likelihood=best['nll'],
            regularization_penalty=best['penalty'],attempts=attempts,
            any_optimizer_success=any(a['success'] for a in attempts),
            prior='log(variance), log(lengthscale), log(alpha) Normal(0, SD=[3,1.5,1.5]); training-only',
            fixed_noise='1e-6 likelihood variance + 1e-8 latent white variance; anchor precision multiplied by source virtual-row count'))


class CompositionPartnerKernel(PartnerKernel):
    def __init__(self,records,shared_scale,shared_alpha,descriptor_mode):
        super().__init__(records,[0.,0.],[1.,1.],[shared_scale,shared_scale],shared_alpha,descriptor_mode)
        self.shared=gpytorch.kernels.RQKernel(ard_num_dims=1).double()
        self.shared.lengthscale=torch.tensor(shared_scale,dtype=DTYPE)
        self.shared.alpha=torch.tensor(shared_alpha,dtype=DTYPE)
        for parameter in self.shared.parameters():
            parameter.requires_grad_(False)

    def local(self,values,task):
        return 2*values[:,:1]-1

    def forward(self,x1,x2,diag=False,**kwargs):
        if diag:
            return self.variances[x1[:,2].long()]
        ids1,ids2=x1[:,2].long(),x2[:,2].long()
        result=x1.new_zeros((len(x1),len(x2)))
        for task in torch.unique(ids1).tolist():
            a,b=torch.where(ids1==task)[0],torch.where(ids2==task)[0]
            if len(b):
                block=self.private[task](self.local(x1[a],task),self.local(x2[b],task)).to_dense()
                result[a[:,None],b[None,:]]=(1-self.rho)*block
        if float(self.rho.detach())!=0 or self.rho.requires_grad:
            block=self.shared(2*x1[:,:1]-1,2*x2[:,:1]-1).to_dense()
            if self.descriptor_mode:
                distance=(x1[:,3,None]-x2[:,3][None,:])/self.log_descriptor_scale.exp()
                block=block*torch.exp(-.5*distance.square())
            amplitudes=torch.sqrt(self.variances[ids1,None]*self.variances[ids2][None,:])
            result=result+self.rho*amplitudes*block
        return result


class CompositionExactGP(gpytorch.models.ExactGP):
    def __init__(self,x,y,kernel):
        with gpytorch.settings.min_fixed_noise(double_value=0.):
            likelihood=gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
                noise=kernel.noises[x[:,2].long()]/x[:,1]).double()
        super().__init__(x,y,likelihood)
        self.mean_module=gpytorch.means.ZeroMean()
        self.covar_module=kernel

    def forward(self,x):
        covariance=self.covar_module(x).to_dense()+torch.diag(self.covar_module.whites[x[:,2].long()]/x[:,1])
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x),covariance)


class CompositionPartnerGP(PartnerSharingGP):
    """One primary-compound GP, private partner tasks plus shared 1D component.

    Packed tensors contain [x_i, precision_count, task_id, scaled_descriptor].
    The precision count is training-noise metadata, never a kernel coordinate.
    No measured or predicted temperature is present in a GP input tensor.
    """
    def __init__(self,frame,branch_records,descriptor_mode=False):
        self.frame=frame.copy()
        self.descriptor_mode=descriptor_mode
        self.tasks=sorted(branch_records)
        self.task_ids={key:index for index,key in enumerate(self.tasks)}
        self.records=[deepcopy(branch_records[key]) for key in self.tasks]
        self.descriptor_min=float(frame.partner_descriptor.min())
        self.descriptor_span=float(frame.partner_descriptor.max()-self.descriptor_min)
        # Compatibility metadata for inherited unseen-task handling; not T bounds.
        self.common_min=np.array([0.,0.]);self.common_span=np.array([1.,1.])
        scale=float(np.exp(np.median(np.log([p['lengthscale'] for p in self.records]))))
        alpha=float(np.exp(np.median(np.log([p['alpha'] for p in self.records]))))
        self.shared_scales=np.array([scale]);self.shared_alpha=alpha
        self.x=torch.tensor(np.column_stack((frame.x_i.to_numpy(float),
            frame.replicate_count.to_numpy(float),frame.partner_key.map(self.task_ids).to_numpy(int),
            self.scale_descriptor(frame.partner_descriptor.to_numpy(float)))),dtype=DTYPE)
        self.y=torch.tensor(np.log(frame.gamma.to_numpy(float)),dtype=DTYPE)
        self.kernel=CompositionPartnerKernel(self.records,scale,alpha,descriptor_mode)
        self.model=CompositionExactGP(self.x,self.y,self.kernel).double()
        self.cache={};self.fit_record={}

    def factor(self,x):
        ids=x[:,2].long()
        covariance=self.kernel(x).to_dense()+torch.diag((self.kernel.whites[ids]+self.kernel.noises[ids])/x[:,1])
        scale=covariance.diag().sqrt()
        normalized=covariance/scale[:,None]/scale[None,:]
        for jitter in (0.,1e-12,1e-10,1e-8):
            factor,info=torch.linalg.cholesky_ex(normalized+jitter*torch.eye(len(x),dtype=DTYPE))
            if int(info.max())==0:
                return factor,scale,jitter
        raise RuntimeError('Composition covariance not positive definite after recorded jitter')

    def predict_x(self,x_i,partner_key,descriptor,variance=True,mode='full'):
        # Parent's second input slot is explicitly filled with metadata=1.
        values=np.column_stack((np.asarray(x_i,dtype=float).reshape(-1),np.ones(np.size(x_i))))
        return super().predict_ln(values,partner_key,descriptor,variance,mode)

    def predict_ln(self,values,partner_key,descriptor,variance=True,mode='full'):
        """Adapter for existing plot APIs; any supplied T column is discarded."""
        return self.predict_x(np.asarray(values,dtype=float)[:,0],partner_key,descriptor,variance,mode)

    def record(self):
        record=super().record()
        record.update(model='GPyTorch composition/partner GP; no temperature coordinate',
            kernel='(1-rho) delta(j,k) K_private_j(x,xprime) + rho sqrt(v_j*v_k) K_shared(x,xprime) K_partner',
            input_contract='predict_x(x_i, partner_key, descriptor); x_i is primary mole fraction',
            packed_tensor_columns=['x_i','virtual_constraint_precision_count (not a feature)','partner_task_id','scaled_partner_descriptor'],
            private_kernels='Training-only one-dimensional penalized-MLL fits; shared between identity and descriptor cases',
            shared_geometry='Geometric median of 1D training private lengthscales and alpha',
            virtual_constraints='Coincident x=1 gamma=1 constraints compressed with unchanged Gaussian precision; experimental rows unchanged',
            pure_property_uncertainty='Correlated Tm/Hfus source spread propagated conditionally after fitting; not independent target noise',
            thermodynamics='Observed T used to infer gamma labels, not as GP input. SLE temperature solved algebraically.')
        return record
