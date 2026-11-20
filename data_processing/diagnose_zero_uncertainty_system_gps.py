"""Check smooth, separate x,T GPs at zero assigned melting-point uncertainty.

Training systems use all branch observations. The TEACl system uses only the
three previously selected AL observations; its other rows remain evaluation.
This is a diagnostic of the per-system Abranches-style model, not a pooled
cross-system transfer model.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.evaluate_quadratic_properties_transfer import (
    ROOT, SOURCE_RUN, QUADRATIC_RUN, TRAIN_SYSTEMS, HOLDOUT_SYSTEM,
    _load_data, _build_training, _fit_models, _phase_diagram,
    _make_activity_plot, _slug,
)


def run(observation_variance=1e-8, endpoint_count=100):
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "reference/ACAL/cbb5a5f/Code"))
    rows, properties, pure, raw, acquired, evaluation = _load_data(SOURCE_RUN, QUADRATIC_RUN)
    rows["Tm_sigma_K"] = 0.0
    rows["sigma_ln_gamma_Tm"] = 0.0
    rows["gamma_target_95_low"] = rows["gamma"]
    rows["gamma_target_95_high"] = rows["gamma"]
    rng = (float(rows["Temperature [K]"].min()), float(rows["Temperature [K]"].max()))
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(np.array([[0, rng[0]], [1, rng[1]]]))
    all_training = _build_training(rows, rng, endpoint_count=endpoint_count)
    output = ROOT / "data/output" / datetime.now(ZoneInfo("America/New_York")).strftime(
        "%Y%m%d/zero_uncertainty_independent_system_gps_%H%M%S_%f")
    output.mkdir(parents=True)
    figures = output / "figures"
    figures.mkdir()
    results = []
    for index, system in enumerate(TRAIN_SYSTEMS + (HOLDOUT_SYSTEM,)):
        prefix = f"{_slug(system)}_"
        training = all_training[
            all_training["Mixture Name"].isin((system, "pure_endpoint_constraint"))].copy()
        models, parameters = _fit_models(training, scaler, observation_variance,
                                         learn_additional_noise=False,
                                         endpoint_variance=1e-8,
                                         minimum_fixed_noise=1e-10,
                                         fixed_white_variance=1e-10)
        training.to_csv(output / f"{prefix}model_training_data.csv", index=False)
        (output / f"{prefix}model_parameters.json").write_text(json.dumps(parameters, indent=2))
        system_pure = {component: {**record, "Tm_sigma_K": 0.0}
                       for component, record in pure[system].items()}
        _phase_diagram(system, raw[raw["Mixture Name"].eq(system)],
                       system_pure, models, output, 20261120 + index, 0,
                       figure_folder=figures, file_prefix=prefix)
        plotted = _make_activity_plot(system, rows, models, output, 0,
                                      props=system_pure, figure_folder=figures,
                                      file_prefix=prefix)
        pd.DataFrame(plotted).to_csv(output / f"{prefix}activity_fit_at_observations.csv", index=False)
        fitted = pd.DataFrame(plotted)
        fitted = fitted[fitted["data_role"].isin(("training_observation", "heldout_AL_observation"))]
        results.append({"system": system, "plot_role": "activity_fit_at_training_inputs",
                        "n_points": len(fitted), "RMSE_T_K": np.nan,
                        "max_absolute_residual_K": np.nan,
                        "max_absolute_gamma_residual": float((
                            fitted["gamma_GP_mean"] - fitted["gamma_quadratic_property_target"]).abs().max()),
                        "RMSE_gamma": float(np.sqrt(np.mean((
                            fitted["gamma_GP_mean"] - fitted["gamma_quadratic_property_target"]) ** 2)))})
        residuals = pd.read_csv(output / f"{prefix}phase_point_residuals.csv")
        for role, group in residuals.groupby("plot_role"):
            results.append({"system": system, "plot_role": role,
                            "n_points": len(group),
                            "RMSE_T_K": float(np.sqrt(np.mean(group["GP_minus_experiment_K"] ** 2))),
                            "max_absolute_residual_K": float(group["GP_minus_experiment_K"].abs().max())})
    pd.DataFrame(results).to_csv(output / "phase_residual_summary.csv", index=False)
    (output / "run_manifest.json").write_text(json.dumps({
        "model_scope": "Independent x,T GP for each system and solid component.",
        "pure_property_run": str(QUADRATIC_RUN.relative_to(ROOT)),
        "transfer_split_run": str(SOURCE_RUN.relative_to(ROOT)),
        "Tm_uncertainty_K": 0.0,
        "ln_gamma_observation_variance_floor": observation_variance,
        "virtual_endpoint_variance": 1e-8,
        "virtual_endpoint_count_per_component": endpoint_count,
        "gpytorch_min_fixed_noise_double": 1e-10,
        "fixed_white_kernel_variance": 1e-10,
        "additional_likelihood_variance": 0.0,
        "activity_plot_path": "GP evaluated at measured (x,T), along interpolation of fitted experimental SLE temperatures, and across the full x=0..1 domain at the minimum and maximum temperatures of fitted experimental observations.",
        "activity_plot_y_limits": "Automatic; no gamma clipping.",
        "figures_location": "figures/ contains every PNG; CSV files are at the run root with system-name prefixes.",
        "heldout_design": "Only the same three TEACl AL points are included in its GP fit; remaining TEACl observations are evaluation.",
        "limitation": "A separate GP fitted to each system does not demonstrate chemical-system transfer. TEACl pure properties were inferred using all TEACl liquidus data.",
    }, indent=2))
    print(output)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation-variance", type=float, default=1e-8)
    parser.add_argument("--endpoint-count", type=int, default=100)
    args = parser.parse_args()
    run(args.observation_variance, args.endpoint_count)
