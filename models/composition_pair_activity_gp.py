"""Exact ln(activity) GPs: local composition fits and one global ordered-pair model."""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
DTYPE=torch.float64
def molecular_fingerprints(smiles):
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024,includeChirality=True)
    rows=[]
    for key in smiles:
        molecule=Chem.MolFromSmiles(key)
        if molecule is None:raise ValueError('Invalid chemical identity: '+key)
        fp=generator.GetCountFingerprint(molecule);v=np.zeros(1024,dtype=float)
        DataStructs.ConvertToNumpyArray(fp,v)
        norm=np.linalg.norm(v)
        if norm==0:raise ValueError('Empty molecular fingerprint: '+key)
        rows.append(v/norm)
    return np.asarray(rows)
class ActivityCompositionGP:
    def __init__(self,x,y,noise,features,global_pair=False):
        self.x=np.asarray(x,dtype=float);self.y=np.asarray(y,dtype=float);self.noise=np.asarray(noise,dtype=float)
        self.features=np.asarray(features);self.global_pair=bool(global_pair);self.jitter=1e-8
        self.distances=self.distance(self.x,self.x)
    def distance(self,a,b):
        dx=np.abs(a[:,0,None]-b[None,:,0])
        if not self.global_pair:return (dx,)
        result=[dx]
        for column in [1,2]:
            u=self.features[a[:,column].astype(int)];v=self.features[b[:,column].astype(int)]
            result.append(np.maximum(np.sum(u*u,axis=1)[:,None]+np.sum(v*v,axis=1)[None,:]-2*u@v.T,0.))
        return tuple(result)
    @staticmethod
    def torch_kernel(distances,z):
        variance=z[0].exp();ell=z[1].exp()
        d=distances[0]/ell;t=np.sqrt(5.)*d
        k=variance*(1+t+t*t/3)*torch.exp(-t)
        for j,dist in enumerate(distances[1:]):k=k*torch.exp(-.5*dist/torch.exp(2*z[j+2]))
        return k
    def kernel(self,a,b):
        with torch.no_grad():
            return self.torch_kernel([torch.as_tensor(d,dtype=DTYPE) for d in self.distance(a,b)],torch.tensor(self.theta,dtype=DTYPE)).numpy()
    def fit(self):
        distances=[torch.tensor(d,dtype=DTYPE) for d in self.distances]
        y=torch.tensor(self.y,dtype=DTYPE);noise=torch.tensor(self.noise+np.eye(len(y))*self.jitter,dtype=DTYPE)
        bounds=[(-12.,12.),(np.log(.03),np.log(2.))]
        if self.global_pair:bounds += [(np.log(.1),np.log(5.))]*2
        best=[np.inf,None];attempts=[]
        def objective(v):
            z=torch.tensor(v,dtype=DTYPE,requires_grad=True)
            try:
                k=self.torch_kernel(distances,z)+noise;l=torch.linalg.cholesky(k)
                alpha=torch.cholesky_solve(y[:,None],l).squeeze(-1)
                nll=.5*(y@alpha)+l.diag().log().sum()+len(y)/2*np.log(2*np.pi)
                prior=.5*(z[0]/3)**2+.5*((z[1]-np.log(.25))/.75)**2
                if self.global_pair:prior=prior+.5*torch.sum((z[2:]/1.)**2)
                loss=nll+prior;loss.backward();value=float(loss.detach())
                if value<best[0]:best[:]=[value,np.asarray(v).copy()]
                return value,z.grad.numpy()
            except RuntimeError:return 1e30,np.zeros_like(v)
        for ell,chem in [(.2,.5),(.6,1.5)]:
            initial=[np.clip(np.log(max(.05,float(np.mean(self.y**2)))),-10,10),np.log(ell)]
            if self.global_pair:initial += [np.log(chem)]*2
            result=minimize(objective,np.asarray(initial),method='L-BFGS-B',jac=True,bounds=bounds,
                options=dict(maxiter=250 if self.global_pair else 120,ftol=1e-10,maxls=40))
            attempts.append(dict(success=bool(result.success),message=str(result.message),objective=float(result.fun),iterations=int(result.nit)))
        if best[1] is None:raise RuntimeError('No finite GP solution')
        self.theta=best[1]
        self.factor=cho_factor(self.kernel(self.x,self.x)+self.noise+np.eye(len(self.x))*self.jitter,lower=True)
        self.alpha=cho_solve(self.factor,self.y)
        self.record=dict(parameters=self.theta.tolist(),objective=best[0],attempts=attempts,n_points=len(self.y),
            global_pair=self.global_pair,mean='zero in ln(gamma)',kernel='Matern5/2(x)' + (' * RBF(target fingerprint) * RBF(partner fingerprint)' if self.global_pair else ''),
            numerical_variance_jitter=self.jitter,hyperparameter_uncertainty='Not integrated; empirical Bayes/MAP kernel parameters',
            length_x=float(np.exp(self.theta[1])),variance=float(np.exp(self.theta[0])))
        if self.global_pair:self.record.update(target_chemical_length=float(np.exp(self.theta[2])),partner_chemical_length=float(np.exp(self.theta[3])))
        return self
    def predict(self,q):
        cross=self.kernel(np.asarray(q),self.x);mean=cross@self.alpha
        variance=np.diag(self.kernel(np.asarray(q),np.asarray(q)))-np.einsum('ij,ji->i',cross,cho_solve(self.factor,cross.T))
        return mean,np.maximum(variance,0.)
