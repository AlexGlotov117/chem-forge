"""One GP per primary compound, shared over its partner compounds."""
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from models.abranches_sle_torch import AbranchesSLETorch


CANDIDATES = (
    {'name': 'isotropic_learned_white', 'anisotropic_xt': False, 'fixed_white_variance': None},
    {'name': 'isotropic_small_white', 'anisotropic_xt': False, 'fixed_white_variance': 1e-10},
    {'name': 'anisotropic_learned_white', 'anisotropic_xt': True, 'fixed_white_variance': None},
    {'name': 'anisotropic_small_white', 'anisotropic_xt': True, 'fixed_white_variance': 1e-10},
)


class PrimaryCompoundGP:
    def __init__(self, use_partner_descriptor):
        self.use_partner_descriptor = use_partner_descriptor

    def inputs(self, frame):
        columns = ['x_i', 'T_K'] + (['partner_molar_mass_g_mol'] if self.use_partner_descriptor else [])
        return frame[columns].to_numpy(float)

    def fit(self, frame, config):
        self.config = config
        inputs = self.inputs(frame)
        scaler = MinMaxScaler(feature_range=(-1, 1)).fit(inputs)
        self.gp = AbranchesSLETorch().fit(inputs, frame.gamma.to_numpy(float), scaler,
            anisotropic_xt=config['anisotropic_xt'], fixed_white_variance=config['fixed_white_variance'],
            lengthscale_starts=(0.2,) if not config['anisotropic_xt'] else ())
        return self

    def predict_ln_mean(self, inputs):
        # Cached smooth-kernel posterior. White is a nugget and has zero cross-covariance.
        import gpytorch
        values = torch.as_tensor(self.gp.scaler.transform(np.asarray(inputs, dtype=float)), dtype=torch.float64)
        result = []
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(2048):
            if self.gp.model.prediction_strategy is None:
                self.gp.model(values[:1]).mean
            weights = self.gp.model.prediction_strategy.mean_cache
            training = self.gp.model.train_inputs[0]
            for chunk in values.split(1024):
                result.append((self.gp.model.mean_module(chunk) + self.gp.model.rq(chunk, training).to_dense() @ weights).numpy())
        return np.concatenate(result)

    def predict_ln(self, inputs):
        import gpytorch
        values = torch.as_tensor(self.gp.scaler.transform(np.asarray(inputs, dtype=float)), dtype=torch.float64)
        means, sds = [], []
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(2048):
            for chunk in values.split(256):
                posterior = self.gp.model(chunk)
                means.append(posterior.mean.numpy())
                sds.append(np.sqrt(posterior.variance.numpy()))
        return np.concatenate(means), np.concatenate(sds)

    def record(self):
        return {'config': self.config, 'input_columns': ['x_i', 'T_K'] +
            (['partner_molar_mass_g_mol'] if self.use_partner_descriptor else []),
            'scaler_min': self.gp.scaler.data_min_.tolist(), 'scaler_max': self.gp.scaler.data_max_.tolist(),
            'parameters': self.gp.parameters_record()}


class PrimaryBranchAdapter:
    def __init__(self, model, partner_mass):
        self.model, self.partner_mass = model, partner_mass

    def inputs(self, values):
        values = np.asarray(values, dtype=float)
        if self.model.use_partner_descriptor:
            return np.column_stack((values, np.full(len(values), self.partner_mass)))
        return values

    def predict(self, values):
        logmean = self.model.predict_ln_mean(self.inputs(values))
        with np.errstate(over='ignore'):
            return np.exp(logmean), None
