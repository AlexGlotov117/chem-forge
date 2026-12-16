"""Step-1 repeat with explicit literature pure-Tm training observations."""
import numpy as np
import torch
from models.component_liquidus_experts import ComponentExpert,ExpertCollection,DTYPE,SCALE_K,REGULARIZATION_K


class PureEndpointTrainingExpert(ComponentExpert):
    """Same step-1 kernel and SLE rows; add only the expert's own x_i=1 data."""
    def __init__(self,frame,property_record,descriptor_mode):
        super().__init__(frame,property_record,1,descriptor_mode)
        self.endpoint_training_eligible=bool(property_record['endpoint_training_eligible'])
        self.endpoint_SD_applied=bool(property_record['endpoint_source_SD_applied'])
        start=len(self.observation_rows)
        if self.endpoint_training_eligible:
            for task in self.tasks:
                self.observation_rows.append(dict(x=1.,partner_key=task,descriptor=float(self.descriptors[task]),
                    op=0,target=float(property_record['Tm_K']),role='pure_melting_training_observation',
                    system='',source_row=None,source_type=property_record['Tm_source_type'],
                    source_SD_K=property_record['Tm_std_K'] if self.endpoint_SD_applied else None,
                    source_SD_applied=self.endpoint_SD_applied,
                    source_property_group=self.primary_key,
                    interpretation='Same pure-property datum repeated across partner tasks, with common source covariance'))
        self.n_endpoint_rows=len(self.observation_rows)-start
        self.obs_x=self.pack_rows(self.observation_rows)
        self.y=np.array([(row['target']-self.base_K)/SCALE_K for row in self.observation_rows])
        n=len(self.y)
        self.noise_parts={'regularization':np.eye(n)*(REGULARIZATION_K/SCALE_K)**2,
            'Tm_prior':np.zeros((n,n)),'Hfus_prior':np.zeros((n,n)),'slope_weakness':np.zeros((n,n))}
        if self.endpoint_SD_applied and self.n_endpoint_rows:
            weight=np.zeros(n);weight[start:]=1.
            self.noise_parts['Tm_prior']=np.outer(weight,weight)*(property_record['Tm_std_K']/SCALE_K)**2
        self.noise=sum(self.noise_parts.values())
        self.x=torch.tensor(self.obs_x,dtype=DTYPE)
        self.ty=torch.tensor(self.y,dtype=DTYPE);self.tnoise=torch.tensor(self.noise,dtype=DTYPE)
        self.cache=None

    def record(self):
        record=super().record()
        record.pop('property_prior',None)
        record.update(model='Step-1 dense compound expert with explicit pure-melting training observations',
            fitting_data='All assigned training-mixture branch temperatures plus own x_i=1 literature melting point in each training partner task',
            pure_property_provenance=self.property,
            n_mixture_SLE_rows=len(self.frame),n_pure_endpoint_training_rows=self.n_endpoint_rows,
            pure_endpoint_source_SD_applied=self.endpoint_SD_applied,
            missing_SD='Source SD remains unassigned; such literature endpoints are fixed only in this conditional fit, with the existing statistical nugget',
            covariance_unchanged='Same step-1 shared/private Matérn-5/2 and partner identity/descriptor covariance',
            thermodynamic_priors='No slope priors, no phase coordination and no additional thermodynamic mean',
            endpoint_uncertainty='One common pure-Tm source error across all partner copies; not independent repeated measurements',
            uncertainty='Latent posterior with separate process, numerical/statistical regularization and pure-Tm training-source covariance contributions')
        return record


class PureEndpointCollection(ExpertCollection):
    def predict(self,requests,full_cov=True,budget=False):
        mean,covariance,parts=super().predict(requests,full_cov,budget)
        if parts is not None:
            parts=dict(process=parts['process'],regularization=parts['regularization'],
                Tm_endpoint_source=parts['Tm_prior'])
        return mean,covariance,parts
