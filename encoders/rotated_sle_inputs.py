"""Full-rank rotation of scaled SLE inputs; no coordinates are discarded."""
import numpy as np


class RotatedSLEInputs:
    def __init__(self, scaler):
        self.original = scaler
        self.base = scaler.base

    def fit(self, experimental_training_inputs):
        z = self.original.transform(experimental_training_inputs)[:, :2]
        self.center = z.mean(axis=0)
        covariance = np.cov(z - self.center, rowvar=False)
        eigenvalues, vectors = np.linalg.eigh(covariance)
        along = vectors[:, -1]
        if along[0] < 0:
            along = -along
        cross = np.array([-along[1], along[0]])
        # Primary coordinate is perpendicular to the observed input trend.
        # Retain a second orthogonal coordinate along the trend.
        self.rotation = np.column_stack((cross, -along))
        self.record = {
            'scaled_xT_mean': self.center.tolist(),
            'rotation_columns_perpendicular_parallel': self.rotation.tolist(),
            'angle_degrees': float(np.degrees(np.arctan2(cross[1], cross[0]))),
            'training_trend_angle_degrees': float(np.degrees(np.arctan2(along[1], along[0]))),
            'covariance_eigenvalues': eigenvalues[::-1].tolist(),
            'dominant_variance_fraction': float(eigenvalues[-1] / eigenvalues.sum()),
            'n_experimental_training_rows': len(z),
            'fit_scope': 'representative experimental training inputs only; excludes virtual anchors, gamma targets and evaluation rows',
            'interpretation': 'Input-correlation prior only; no claim about ln(gamma) gradient direction',
            'coordinates_retained': ['perpendicular', 'parallel'],
            'input_min': self.base.data_min_.tolist(),
            'input_max': self.base.data_max_.tolist(),
        }
        return self

    def transform(self, values):
        encoded = self.original.transform(values)
        return np.column_stack(((encoded[:, :2] - self.center) @ self.rotation,
                                encoded[:, 2:]))
