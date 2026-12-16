"""Invertible branch-conditioned along/cross coordinates without chemical features."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler


class SLEPathCoordinates:
    @staticmethod
    def rotation(z):
        covariance = np.cov(z, rowvar=False)
        eigenvalues, vectors = np.linalg.eigh(covariance)
        along = vectors[:, -1]
        if along[0] < 0:
            along = -along
        return np.column_stack((along, [-along[1], along[0]])), eigenvalues

    def fit(self, training):
        self.scaler = MinMaxScaler(feature_range=(-1, 1)).fit(training[['x_i', 'T_K']].to_numpy(float))
        experimental = training[training.component_index.isin((0, 1))]
        z = self.scaler.transform(experimental[['x_i', 'T_K']].to_numpy(float))
        self.center = z.mean(axis=0)
        self.pooled_rotation, eigenvalues = self.rotation(z)
        self.rotations, self.records = {}, []
        for (system, component), branch in experimental.groupby(['system', 'component_index']):
            inputs = self.scaler.transform(branch[['x_i', 'T_K']].to_numpy(float))
            if len(inputs) < 2 or np.linalg.norm(np.ptp(inputs, axis=0)) < 1e-10:
                rotation = self.pooled_rotation
                scope = 'pooled training-direction prior: insufficient distinct branch training points'
            else:
                rotation, _ = self.rotation(inputs)
                scope = 'local secant of selected branch training points'
            self.rotations[(system, int(component))] = rotation
            self.records.append({'system': system, 'component_index': int(component),
                'source_rows': branch['Source Row'].astype(int).tolist(),
                'rotation_columns_s_n': rotation.tolist(), 'scope': scope})
        self.record = {'branches': self.records, 'pooled_rotation_columns_s_n': self.pooled_rotation.tolist(),
                      'global_scaled_origin': self.center.tolist(),
                      'pooled_covariance_eigenvalues': eigenvalues.tolist(),
                      'scaler_input_min': self.scaler.data_min_.tolist(),
                      'scaler_input_max': self.scaler.data_max_.tolist()}
        return self

    def transform(self, inputs, system=None, component=None, path=True):
        z = self.scaler.transform(np.asarray(inputs, dtype=float))
        if not path:
            return z
        rotation = self.rotations.get((system, component), self.pooled_rotation)
        return (z - self.center) @ rotation

    def encode_training(self, training, path=True):
        return np.vstack([self.transform([[r.x_i, r.T_K]], r.system, int(r.component_index), path)
                          for r in training.itertuples(index=False)])
