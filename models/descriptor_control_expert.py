"""Alternative scaling of the existing partner MR descriptor; legacy models unchanged."""
import numpy as np
from models.mixture_transfer_assessment import TransferExpert

class DescriptorControlExpert(TransferExpert):
    def __init__(self,*args,descriptor_transform='asinh',**kwargs):
        self.descriptor_transform=descriptor_transform
        super().__init__(*args,**kwargs)

    def pack_rows(self,rows):
        values=[]
        for row in rows:
            key=row['partner_key']
            if key not in self.task_ids:self.task_ids[key]=len(self.task_ids)
            value=float(row['descriptor'])
            transformed=np.arcsinh(value) if self.descriptor_transform=='asinh' else value
            values.append([row['x'],self.task_ids[key],(transformed-self.mu)/self.scale,0])
        return np.asarray(values,dtype=float).reshape(-1,4)
