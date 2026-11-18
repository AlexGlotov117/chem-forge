"""Binary NRTL activity coefficients and per-system parameter fitting."""

import numpy as np
from scipy.optimize import least_squares

R_GAS = 8.314462618


def nrtl_log_gamma(x1, temperature, a12, a21, alpha=0.3):
    """Return (ln gamma1, ln gamma2), with tau_ij = a_ij / (R T)."""
    x1 = np.asarray(x1, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    x2 = 1.0 - x1
    tau12 = a12 / (R_GAS * temperature)
    tau21 = a21 / (R_GAS * temperature)
    g12 = np.exp(-alpha * tau12)
    g21 = np.exp(-alpha * tau21)
    ln_gamma1 = x2 ** 2 * (
        tau21 * (g21 / (x1 + x2 * g21)) ** 2
        + tau12 * g12 / (x2 + x1 * g12) ** 2
    )
    ln_gamma2 = x1 ** 2 * (
        tau12 * (g12 / (x2 + x1 * g12)) ** 2
        + tau21 * g21 / (x1 + x2 * g21) ** 2
    )
    return ln_gamma1, ln_gamma2


def fit_nrtl(x1, temperature, gamma, alpha=0.3):
    """Fit binary NRTL interaction energies to observed component gamma rows.

    Missing component targets are NaN. The non-randomness parameter is fixed
    to alpha; the two interaction energies are fit by nonlinear least squares
    on ln(gamma), using only finite targets from the training split.
    """
    x1 = np.asarray(x1, dtype=float).reshape(-1)
    temperature = np.asarray(temperature, dtype=float).reshape(-1)
    gamma = np.asarray(gamma, dtype=float)
    if gamma.shape != (len(x1), 2) or len(temperature) != len(x1):
        raise ValueError("gamma must have shape (n_samples, 2).")
    valid = np.isfinite(gamma) & (gamma > 0)
    if valid.sum() < 3:
        raise ValueError("At least three observed component gamma values are required.")

    def residual(params):
        pred1, pred2 = nrtl_log_gamma(x1, temperature, params[0], params[1], alpha)
        pred = np.column_stack((pred1, pred2))
        return (pred[valid] - np.log(gamma[valid]))

    result = least_squares(residual, x0=np.array([1000.0, 1000.0]), max_nfev=20000)
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"NRTL fitting failed: {result.message}")
    return {"a12_J_per_mol": float(result.x[0]),
            "a21_J_per_mol": float(result.x[1]),
            "alpha": float(alpha),
            "fit_cost": float(result.cost),
            "fit_message": result.message}
