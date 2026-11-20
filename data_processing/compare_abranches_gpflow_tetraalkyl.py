"""Compare the cbb5a5f Abranches GPflow GP with matching GPyTorch settings.

Both fits use the same branch observations, 100 pure-endpoint constraints,
composition/temperature inputs, and quadratic pure properties. Both learn
RQ, White-kernel, and likelihood parameters from log activity coefficients.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference/ACAL/cbb5a5f/Code"))

import gpflow
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from lib import mlAux as ml
from models.abranches_sle_torch import AbranchesSLETorch

from data_processing.evaluate_quadratic_properties_transfer import (
    SOURCE_RUN, QUADRATIC_RUN, TRAIN_SYSTEMS, HOLDOUT_SYSTEM,
    _load_data, _phase_curves_for_tm_samples, _slug,
)

TORCH_RUN = ROOT / "data/output/20261119/zero_uncertainty_independent_system_gps_163410_148426"
GP_CONFIG = {"kernel": "RQ", "useWhiteKernel": True, "doLogY": True,
             "indepDim": False, "trainLikelihood": True}


class AbranchesGPflowAdapter:
    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler

    def predict(self, x):
        gamma, std = ml.gpPredict(self.model, np.asarray(x, dtype=float),
                                  X_Scaler=self.scaler, gpConfig=GP_CONFIG)
        return gamma.reshape(-1), std.reshape(-1)


def _fit_models(training, scaler):
    fitted, torch_fitted, parameters = {}, {}, {}
    for component in (0, 1):
        frame = training[training["Solid Component Index (zero-based)"].eq(component)]
        x = np.column_stack((frame["Solid Component Mole Fraction"].to_numpy(float),
                             frame["Temperature [K]"].to_numpy(float)))
        y = frame["gamma"].to_numpy(float).reshape(-1, 1)
        with warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter("always", UserWarning)
            model = ml.buildGP(x, y, X_Scaler=scaler, gpConfig=GP_CONFIG)
        fitted[component] = AbranchesGPflowAdapter(model, scaler)
        torch_fitted[component] = AbranchesSLETorch().fit(x, y, scaler)
        fitted_at_training = fitted[component].predict(x)[0]
        torch_at_training = torch_fitted[component].predict(x)[0]
        parameters[f"component_{component + 1}"] = {
            "gpflow": {
                "kernel": {str(key): np.asarray(value).tolist()
                           for key, value in gpflow.utilities.parameter_dict(model.kernel).items()},
                "likelihood_variance": float(model.likelihood.variance.numpy()),
                "optimizer_warnings": [str(item.message) for item in fit_warnings],
                "finite_training_predictions": bool(np.isfinite(fitted_at_training).all()),
            },
            "gpytorch": {
                **torch_fitted[component].parameters_record(),
                "finite_training_predictions": bool(np.isfinite(torch_at_training).all()),
            },
            "training_rows": len(frame),
        }
    return fitted, torch_fitted, parameters


def run(torch_run=TORCH_RUN):
    torch_run = Path(torch_run).resolve()
    tf.random.set_seed(42)
    np.random.seed(42)
    rows, _, properties, raw, acquired, evaluation = _load_data(SOURCE_RUN, QUADRATIC_RUN)
    temps = rows["Temperature [K]"].to_numpy(float)
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(np.array([
        [0.0, float(temps.min())], [1.0, float(temps.max())]]))
    now = datetime.now(ZoneInfo("America/New_York"))
    output = ROOT / "data/output" / now.strftime("%Y%m%d") / now.strftime(
        "abranches_matched_gpytorch_tetraalkyl_%H%M%S_%f")
    figures = output / "figures"
    figures.mkdir(parents=True)
    metrics = []
    all_parameters = {}
    x_grid = np.linspace(0.0, 1.0, 51)

    for system in TRAIN_SYSTEMS + (HOLDOUT_SYSTEM,):
        slug = _slug(system)
        training = pd.read_csv(torch_run / f"{slug}_model_training_data.csv")
        models, torch_models, model_parameters = _fit_models(training, scaler)
        all_parameters[slug] = model_parameters
        valid_gpflow = all(model_parameters[f"component_{component + 1}"]["gpflow"]["finite_training_predictions"]
                           for component in (0, 1))
        valid_torch = all(model_parameters[f"component_{component + 1}"]["gpytorch"]["finite_training_predictions"]
                          for component in (0, 1))
        system_rows = rows[rows["Mixture Name"].eq(system)]
        point_rows = []
        fig_gamma, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
        for component, ax in enumerate(axes):
            part = system_rows[system_rows["Solid Component Index (zero-based)"].eq(component)]
            x_measured = np.column_stack((part["Solid Component Mole Fraction"].to_numpy(float),
                                          part["Temperature [K]"].to_numpy(float)))
            gpflow_gamma = models[component].predict(x_measured)[0]
            torch_gamma = torch_models[component].predict(x_measured)[0]
            for index, (_, row) in enumerate(part.iterrows()):
                point_rows.append({
                    "system": system, "component": component + 1,
                    "Source Row": row["Source Row"], "data_role": row["data_role"],
                    "x_i": row["Solid Component Mole Fraction"],
                    "T_experimental_K": row["Temperature [K]"],
                    "gamma_inferred": row["gamma"],
                    "gamma_Abranches_GPflow": gpflow_gamma[index],
                    "gamma_GPyTorch": torch_gamma[index],
                })
            observed_color = np.where(part["data_role"].eq("heldout_evaluation_only"),
                                      "tab:red", "black")
            ax.scatter(part["Solid Component Mole Fraction"], part["gamma"],
                       c=observed_color, s=30, label="Inferred γ (red: evaluation)", zorder=4)
            if np.isfinite(gpflow_gamma).any():
                ax.scatter(part["Solid Component Mole Fraction"], gpflow_gamma,
                           marker="x", color="tab:orange", s=45,
                           label="Abranches GPflow at measured (x,T)", zorder=6)
            else:
                ax.text(0.04, 0.90, "GPflow fit returned nonfinite predictions",
                        transform=ax.transAxes, color="tab:red", fontsize=8)
            if np.isfinite(torch_gamma).any():
                ax.scatter(part["Solid Component Mole Fraction"], torch_gamma,
                           marker="o", facecolors="none", edgecolors="tab:blue",
                           linewidths=1.3, s=95,
                           label="GPyTorch at measured (x,T)", zorder=5)

            fit_part = part[part["data_role"].isin(("training_observation", "heldout_AL_observation"))]
            for slice_index, temperature in enumerate(sorted(fit_part["Temperature [K]"].agg(["min", "max"]).unique())):
                x_full = np.linspace(0.0, 1.0, 201)
                query = np.column_stack((x_full, np.full_like(x_full, temperature)))
                gpflow_full = models[component].predict(query)[0]
                torch_full = torch_models[component].predict(query)[0]
                ax.plot(x_full, torch_full, linestyle="-", linewidth=1.5,
                        color=("tab:blue" if slice_index == 0 else "tab:purple"),
                        label=f"GPyTorch at {temperature:g} K")
                if np.isfinite(gpflow_full).all():
                    ax.plot(x_full, gpflow_full, linestyle="--", linewidth=1.5,
                            color=("tab:orange" if slice_index == 0 else "tab:green"),
                            label=f"Abranches GPflow at {temperature:g} K")
                else:
                    valid_gpflow = False
                slice_data_out = pd.DataFrame({
                    "system": system, "component": component + 1,
                    "x_i": x_full, "T_fixed_K": temperature,
                    "gamma_Abranches_GPflow": gpflow_full,
                    "gamma_GPyTorch": torch_full,
                })
                slice_data_out.to_csv(output / f"{slug}_component_{component + 1}_T_{slice_index + 1}_slices.csv", index=False)
            ax.set(title=properties[system][component]["component_name"],
                   xlabel="Component mole fraction, xᵢ", xlim=(0, 1.02))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=6.3)
        axes[0].set_ylabel("Activity coefficient, γ")
        fig_gamma.suptitle(f"{system}\nSame inferred targets; Abranches GPflow and GPyTorch")
        fig_gamma.tight_layout()
        fig_gamma.savefig(figures / f"{slug}_activity_coefficient_comparison.png", dpi=220)
        plt.close(fig_gamma)
        pd.DataFrame(point_rows).to_csv(output / f"{slug}_gamma_at_experimental_inputs.csv", index=False)

        props = properties[system]
        pure = [[props[i]["component_name"], props[i]["Tm_K"],
                 props[i]["Hfus_J_per_mol"], 0.0, 0.0] for i in (0, 1)]
        tms = np.array([[props[0]["Tm_K"], props[1]["Tm_K"]]])
        gpflow_phase = (_phase_curves_for_tm_samples(x_grid, pure, models, tms)[0]
                        if valid_gpflow else np.full_like(x_grid, np.nan))
        torch_phase_t = (_phase_curves_for_tm_samples(x_grid, pure, torch_models, tms)[0]
                         if valid_torch else np.full_like(x_grid, np.nan))
        phase = pd.DataFrame({
            "x1": x_grid, "Abranches_GPflow_T_K": gpflow_phase,
            "GPyTorch_T_K": torch_phase_t,
        })
        phase.to_csv(output / f"{slug}_phase_comparison.csv", index=False)
        experiment = raw[raw["Mixture Name"].eq(system)]
        fig, ax = plt.subplots(figsize=(7.4, 5.4))
        for role, label, color, marker in (
            ("training_system_data", "Training SLE", "black", "o"),
            ("heldout_AL", "TEACl AL points", "tab:green", "o"),
            ("heldout_evaluation", "TEACl evaluation", "tab:red", "^"),
        ):
            part = experiment[experiment["plot_role"].eq(role)]
            if len(part):
                ax.scatter(part["x1"], part["T_K"], color=color, marker=marker,
                           s=42, label=label, zorder=4)
        if valid_gpflow:
            ax.plot(x_grid, gpflow_phase, color="tab:orange", linestyle="--", linewidth=2,
                    label="Abranches GPflow")
        else:
            ax.text(0.03, 0.08, "Abranches GPflow: fit invalid (nonfinite predictions)",
                    transform=ax.transAxes, color="tab:red", fontsize=9)
        if valid_torch:
            ax.plot(x_grid, torch_phase_t, color="tab:blue", linewidth=2,
                    label="Abranches-style GPyTorch")
        else:
            ax.text(0.03, 0.15, "GPyTorch: fit invalid (nonfinite predictions)",
                    transform=ax.transAxes, color="tab:red", fontsize=9)
        ax.set(xlabel=f"Mole fraction of {props[0]['component_name']}",
               ylabel="Liquidus temperature / K", xlim=(0, 1), title=system)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / f"{slug}_phase_comparison.png", dpi=220)
        plt.close(fig)
        metrics.append({
            "system": system,
            "GPflow_fit_valid": valid_gpflow,
            "GPyTorch_fit_valid": valid_torch,
            "max_abs_GPflow_minus_GPyTorch_phase_K": (float(np.max(np.abs(gpflow_phase - torch_phase_t)))
                                                       if valid_gpflow and valid_torch else np.nan),
            "RMSE_GPflow_minus_GPyTorch_phase_K": (float(np.sqrt(np.mean((gpflow_phase - torch_phase_t) ** 2)))
                                                   if valid_gpflow and valid_torch else np.nan),
        })

    pd.DataFrame(metrics).to_csv(output / "phase_comparison_metrics.csv", index=False)
    (output / "model_parameters.json").write_text(json.dumps(all_parameters, indent=2))
    (output / "run_manifest.json").write_text(json.dumps({
        "abranches_source": "reference/ACAL/cbb5a5f/Code/lib/mlAux.py buildGP/gpPredict",
        "abranches_gp_config": GP_CONFIG,
        "training_data_source_run": str(torch_run.relative_to(ROOT)),
        "gpytorch_model": "models/abranches_sle_torch.py AbranchesSLETorch: learned RQ, White and Gaussian likelihood noise; log(gamma) targets; isotropic lengthscale; zero mean; float64; L-BFGS-B.",
        "training_data": "Exact training CSVs from the recorded GPyTorch run: same branch observations, three TEACl AL points, 100 virtual pure points per component.",
        "pure_properties": str(QUADRATIC_RUN.relative_to(ROOT)),
        "phase_solver": "Same continuous-root/upper-envelope SLE solver used for the GPyTorch run; this isolates the GP comparison.",
        "activity_plots": "Fixed slices use minimum and maximum experimentally observed training temperatures, x_i=0..1. Orange crosses mark GPflow and blue open circles mark GPyTorch at each measured (x_i,T); pure-component star markers are omitted. The 100 virtual pure-component training constraints remain in both fits.",
        "gpflow_version": gpflow.__version__,
        "limitations": "TEACl quadratic properties used full TEACl liquidus data. GPflow and GPyTorch use separate optimizers and distinct numerical implementations. Nonfinite fits are flagged and omitted from phase comparison.",
    }, indent=2))
    print(output)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    run()
