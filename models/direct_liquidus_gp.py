"""Direct liquidus temperature regression; no activity-coefficient transform."""
from copy import deepcopy
import numpy as np
import torch
from scipy.optimize import minimize
from models.composition_partner_gp import CompositionPartnerGP, CompositionPartnerKernel, CompositionExactGP
from models.partner_sharing_gp import DTYPE

TEMPERATURE_SCALE_K=100.


def fit_private_temperature(frame):
    """Training-only 1D RQ fit to scaled temperature residuals, not ln(gamma)."""
    x=torch.tensor(2*frame.x_i.to_numpy(float)-1,dtype=DTYPE)
    y=torch.tensor(frame.temperature_residual_scaled.to_numpy(float),dtype=DTYPE)
    distance=(x[:,None]-x[None,:]).square()
    diagonal=torch.full((len(frame),),1.01e-6,dtype=DTYPE)
    best={'value':np.inf};attempts=[]
    def objective(values):
        p=torch.tensor(values,dtype=DTYPE,requires_grad=True)
        variance,length,alpha=p.exp()
        covariance=variance*(1+distance/(2*alpha*length.square())).pow(-alpha)+torch.diag(diagonal)
        try:
            factor=torch.linalg.cholesky(covariance)
            weights=torch.cholesky_solve(y[:,None],factor).squeeze(-1)
            nll=.5*(y@weights)+factor.diag().log().sum()+.5*len(y)*np.log(2*np.pi)
            penalty=.5*(p/p.new_tensor([3.,1.5,1.5])).square().sum()
            loss=nll+penalty;loss.backward()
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
        attempts.append(dict(initial_lengthscale=ell,success=bool(result.success),message=str(result.message),iterations=int(result.nit)))
    if 'parameters' not in best:
        raise RuntimeError('No finite direct-temperature private fit')
    variance,length,alpha=np.exp(best['parameters'])
    return dict(variance=float(variance),lengthscale=float(length),alpha=float(alpha),
        white_variance=1e-8,likelihood_variance=1e-6,input_min=[0.,0.],input_max=[1.,1.],
        fit=dict(objective=best['value'],negative_log_marginal_likelihood=best['nll'],
            regularization_penalty=best['penalty'],attempts=attempts,
            any_optimizer_success=any(a['success'] for a in attempts),
            target='(observed liquidus T - linear pure-Tm endpoint mean)/100 K',
            prior='log(variance,lengthscale,alpha) Normal(0, SD=[3,1.5,1.5])',
            fixed_nugget='Scaled likelihood variance 1e-6 and latent white variance 1e-8; numerical/statistical regularization, not an assigned experimental SLE-temperature SD'))


class DirectLiquidusGP(CompositionPartnerGP):
    """One GP per stored component 1, sharing complete liquidus curves by partner.

    Only x_i=x1, partner identity and optional existing molar refractivity enter
    covariance. The mean is the linear connection of known pure melting points.
    """
    def __init__(self,frame,branch_records,descriptor_mode=False):
        self.frame=frame.copy();self.descriptor_mode=descriptor_mode
        self.tasks=sorted(branch_records);self.task_ids={k:i for i,k in enumerate(self.tasks)}
        self.records=[deepcopy(branch_records[k]) for k in self.tasks]
        self.descriptor_min=float(frame.partner_descriptor.min())
        self.descriptor_span=float(frame.partner_descriptor.max()-self.descriptor_min)
        self.common_min=np.array([0.,0.]);self.common_span=np.array([1.,1.])
        scale=float(np.exp(np.median(np.log([p['lengthscale'] for p in self.records]))))
        alpha=float(np.exp(np.median(np.log([p['alpha'] for p in self.records]))))
        self.shared_scales=np.array([scale]);self.shared_alpha=alpha
        self.x=torch.tensor(np.column_stack((frame.x_i.to_numpy(float),np.ones(len(frame)),
            frame.partner_key.map(self.task_ids).to_numpy(int),
            self.scale_descriptor(frame.partner_descriptor.to_numpy(float)))),dtype=DTYPE)
        self.y=torch.tensor(frame.temperature_residual_scaled.to_numpy(float),dtype=DTYPE)
        self.kernel=CompositionPartnerKernel(self.records,scale,alpha,descriptor_mode)
        self.model=CompositionExactGP(self.x,self.y,self.kernel).double()
        self.cache={};self.fit_record={}

    def predict_temperature(self,x_i,partner_key,descriptor,primary_Tm_K,partner_Tm_K,variance=True):
        x=np.asarray(x_i,dtype=float).reshape(-1)
        residual,sd=super().predict_x(x,partner_key,descriptor,variance=variance)
        baseline=x*primary_Tm_K+(1-x)*partner_Tm_K
        return baseline+TEMPERATURE_SCALE_K*residual, None if sd is None else TEMPERATURE_SCALE_K*sd

    def predict_ln(self,*args,**kwargs):
        raise TypeError('DirectLiquidusGP predicts temperature; use predict_temperature')

    def predict_x(self,*args,**kwargs):
        raise TypeError('Use predict_temperature with the known pure-Tm endpoint metadata')

    def record(self):
        record=super().record()
        record.update(model='Direct liquidus-temperature GP with composition and partner covariance',
            target='Observed SLE temperature in K; linear pure-Tm mean subtracted and fixed 100 K scale used for conditioning',
            input_contract='predict_temperature(x1, partner identity/descriptor, known pure-Tm endpoint metadata)',
            primary_grouping='Stored component 1 is primary; one full-curve GP per primary compound, shared across its partners',
            training='Same selected experimental temperatures from both solid branches; no gamma or Hfus is used',
            virtual_constraints='No gamma=1 anchors; one direct pure-temperature endpoint per end of each training curve',
            endpoints='One selected-source pure-Tm constraint at x1=0 and x1=1 per training mixture; gamma=1 virtual rows are inapplicable and excluded',
            mean_function='x1*Tm_primary + (1-x1)*Tm_partner; no ideal-SLE or fusion-enthalpy calculation',
            temperature_scale_K=TEMPERATURE_SCALE_K,
            private_kernels='Independent 1D direct-temperature residual fits, frozen for partner-sharing fit',
            pure_property_uncertainty='Only eligible pure-Tm source spread enters; Hfus has no role in this direct model',
            thermodynamics='Predicts full observed liquidus directly; no gamma inference, SLE inversion, or max of solid branches')
        return record


class DirectTmResponse:
    """Exact fixed-kernel response to shared uncertain pure melting points."""
    def __init__(self,gp,eligible_names):
        self.gp=gp;self.names=list(eligible_names)
        weights=np.zeros((len(gp.frame),len(self.names)))
        for i,row in enumerate(gp.frame.itertuples(index=False)):
            if row.data_role!='training_observation':
                continue  # Endpoint targets and mean shift together: residual stays zero.
            for j,name in enumerate(self.names):
                weights[i,j]=(row.x_i if row.primary_name==name else 0.)+((1-row.x_i) if row.partner_name==name else 0.)
        self.training_weights=torch.tensor(weights,dtype=DTYPE);self.weights=None

    def predict(self,x_i,partner_key,descriptor,primary_name,partner_name):
        gp=self.gp;x=np.asarray(x_i,dtype=float).reshape(-1)
        task=gp.add_unseen_task(partner_key,descriptor)
        query=torch.tensor(np.column_stack((x,np.ones(len(x)),np.full(len(x),task),
            np.full(len(x),gp.scale_descriptor(descriptor)))),dtype=DTYPE)
        with torch.no_grad():
            train,factor,scale,_,_=gp.conditioning('full')
            if self.weights is None:
                self.weights=torch.cholesky_solve(self.training_weights/scale[:,None],factor)/scale[:,None]
            pieces=[]
            for chunk in query.split(4096):
                pieces.append((gp.kernel(chunk,train).to_dense()@self.weights).numpy())
        result=-np.concatenate(pieces)
        for j,name in enumerate(self.names):
            if name==primary_name:
                result[:,j]+=x
            if name==partner_name:
                result[:,j]+=1-x
        return result
