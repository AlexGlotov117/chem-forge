"""Evaluate quadratic-derived pure properties on the tetraalkyl transfer split.

Uses the established TPrBr/TPrCl training systems and three retained TEACl
active-learning points. Melting-temperature uncertainty for each system and
component is the absolute difference between its quadratic endpoint estimate
and the literature melting point. Fusion enthalpy is fixed at its quadratic
estimate. The TEACl endpoint estimates use the full TEACl curve, so metrics on
the remaining TEACl rows are diagnostic and are not leakage-free validation.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import PchipInterpolator
from sklearn.preprocessing import MinMaxScaler

from data_processing.plot_temperature_uncertainty_training_fits import (
    CONFIDENCE_Z,
)
from models.uncertainty_aware_sle_gp import UncertaintyAwareSLETorch

SOURCE_RUN = ROOT / "data/output/20261119/tetraalkylammonium_transfer_092945_553059"
QUADRATIC_RUN = ROOT / "data/output/20261119/liquidus_quadratic_property_estimates_132342_307682"
TRAIN_SYSTEMS = (
    "tetramethylammonium chloride + tetrapropylammonium bromide",
    "tetramethylammonium chloride + tetrapropylammonium chloride",
)
HOLDOUT_SYSTEM = "tetramethylammonium chloride + tetraethylammonium chloride"
R_GAS = 8.314462618
MC_SAMPLES = 200
RANDOM_SEED = 20261120
UNCERTAINTY_PERCENTAGES = (0, 25, 50, 75, 100)


def _phase_curves_for_tm_samples(x_grid, properties, models, tm_samples):
    """Track each solid branch from its pure endpoint and take the liquidus."""
    sample_count = len(tm_samples)
    branch_1 = np.full((sample_count, len(x_grid)), np.nan)
    branch_2 = np.full_like(branch_1, np.nan)
    branch_1[:, -1] = tm_samples[:, 0]
    branch_2[:, 0] = tm_samples[:, 1]
    temperature_grid = np.linspace(
        100.0, max(600.0, float(np.nanmax(tm_samples)) + 100.0), 501)
    interior_x = x_grid[1:-1]
    gamma_curves = []
    for component in (0, 1):
        component_x = interior_x if component == 0 else 1.0 - interior_x
        query = np.column_stack((
            np.repeat(component_x, len(temperature_grid)),
            np.tile(temperature_grid, len(component_x))))
        gamma = np.concatenate([
            models[component].predict(query[start:start + 2048])[0]
            for start in range(0, len(query), 2048)])
        gamma_curves.append(gamma.reshape(len(component_x), len(temperature_grid)))
    for component, branch in ((0, branch_1), (1, branch_2)):
        tm = tm_samples[:, component]
        hfus = properties[component][2]
        previous = tm.copy()
        indices = (range(len(x_grid) - 2, 0, -1) if component == 0
                   else range(1, len(x_grid) - 1))
        for index in indices:
            xi = x_grid[index] if component == 0 else 1.0 - x_grid[index]
            gamma = np.maximum(gamma_curves[component][index - 1], 1e-12)
            residual = (np.log(xi * gamma)[None, :] - hfus / R_GAS *
                        (1.0 / tm[:, None] - 1.0 / temperature_grid[None, :]))
            crossings = residual[:, :-1] * residual[:, 1:] <= 0.0
            for sample in range(sample_count):
                positions = np.flatnonzero(crossings[sample])
                if not len(positions):
                    continue
                left = residual[sample, positions]
                right = residual[sample, positions + 1]
                roots = (temperature_grid[positions] - left *
                         (temperature_grid[positions + 1] - temperature_grid[positions]) /
                         np.maximum(np.abs(right - left), 1e-12) * np.sign(right - left))
                chosen = float(roots[np.argmin(np.abs(roots - previous[sample]))])
                branch[sample, index] = chosen
                previous[sample] = chosen
    # A liquid is stable only above both component-solid equilibria. Selecting
    # a single crossing by nearest branch temperatures can splice the lower
    # branch onto the phase diagram and create artificial jumps.
    curves = np.fmax(branch_1, branch_2)
    curves[:, 0] = tm_samples[:, 1]
    curves[:, -1] = tm_samples[:, 0]
    return curves


def _slug(value):
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")


def _load_data(source_run, quadratic_run):
    source = Path(source_run)
    quadratic = Path(quadratic_run)
    rows = pd.read_csv(quadratic / "exact_inferred_activity_coefficients_all.csv")
    properties = pd.read_csv(quadratic / "pure_property_estimates.csv")
    source_rows = pd.read_csv(source / "literature_activity_coefficients.csv")
    acquired = pd.read_csv(source / "heldout_active_learning_points.csv")
    evaluation = pd.read_csv(source / "heldout_evaluation_points.csv")

    successful = properties[properties["property_estimate_status"].eq("quadratic_endpoint_estimate")].copy()
    successful["Tm_sigma_K"] = np.abs(
        successful["Tm_predicted_K"] - successful["Tm_literature_K"])
    needed = list(TRAIN_SYSTEMS) + [HOLDOUT_SYSTEM]
    missing = set(needed) - set(successful["mixture"])
    if missing:
        raise ValueError(f"Quadratic property output is missing required systems: {sorted(missing)}")
    rows = rows[rows["Mixture Name"].isin(needed)].copy()
    prop_lookup = successful.set_index(["mixture", "component_index"])
    props_by_system = {}
    for system in needed:
        props = {}
        for component in (0, 1):
            record = prop_lookup.loc[(system, component)]
            props[component] = {
                "component_name": record["component_name"],
                "Tm_K": float(record["Tm_predicted_K"]),
                "Hfus_J_per_mol": float(record["Hfus_predicted_J_per_mol"]),
                "Tm_literature_K": float(record["Tm_literature_K"]),
                "Tm_sigma_K": float(record["Tm_sigma_K"]),
            }
        props_by_system[system] = props

    # Attach each observation's mixture/component-specific extrapolated
    # properties so uncertainty propagation follows the exact target source.
    for key in ("Tm_K", "Hfus_J_per_mol", "Tm_literature_K", "Tm_sigma_K"):
        rows[key] = [props_by_system[m][int(c)][key] for m, c in zip(
            rows["Mixture Name"], rows["Solid Component Index (zero-based)"].astype(int))]
    rows["sigma_ln_gamma_Tm"] = (
        rows["Hfus_J_per_mol"] / (R_GAS * rows["Tm_K"] ** 2) * rows["Tm_sigma_K"]
    )
    rows["gamma_target_95_low"] = np.exp(rows["ln_gamma"] - CONFIDENCE_Z * rows["sigma_ln_gamma_Tm"])
    rows["gamma_target_95_high"] = np.exp(rows["ln_gamma"] + CONFIDENCE_Z * rows["sigma_ln_gamma_Tm"])

    al_sources = set(acquired["Source Row"].astype(str))
    rows["data_role"] = np.where(
        rows["Mixture Name"].isin(TRAIN_SYSTEMS), "training_observation",
        np.where(rows["Source Row"].astype(str).isin(al_sources), "heldout_AL_observation",
                 "heldout_evaluation_only"))
    # The established split selects these three source rows; fail rather than
    # silently changing the AL design if a source dataset has changed.
    expected_al = set(acquired["Source Row"].astype(str))
    found_al = set(rows.loc[rows["data_role"].eq("heldout_AL_observation"), "Source Row"].astype(str))
    if expected_al != found_al:
        raise ValueError(f"Could not map established AL rows to quadratic targets: {expected_al ^ found_al}")
    source_rows = source_rows[source_rows["Mixture Name"].isin(needed)].copy()
    source_rows["x1"] = source_rows["Composition (ordered mole fractions; ; separated)"].str.split(";").str[0].astype(float)
    source_rows["T_K"] = source_rows["Temperature [K]"].astype(float)
    acquired_sources = set(acquired["Source Row"].astype(str))
    evaluation_sources = set(evaluation["Source Row"].astype(str))
    source_rows["plot_role"] = "training_system_data"
    source_rows.loc[source_rows["Mixture Name"].eq(HOLDOUT_SYSTEM), "plot_role"] = "heldout_non_AL"
    source_rows.loc[source_rows["Source Row"].astype(str).isin(acquired_sources), "plot_role"] = "heldout_AL"
    source_rows.loc[source_rows["Source Row"].astype(str).isin(evaluation_sources), "plot_role"] = "heldout_evaluation"
    return rows, successful, props_by_system, source_rows, acquired, evaluation


def _build_training(rows, temperature_range, endpoint_count=100):
    training = rows[rows["data_role"].isin(("training_observation", "heldout_AL_observation"))].copy()
    endpoints = []
    endpoint_t = np.linspace(*temperature_range, endpoint_count)
    for component in (0, 1):
        for temperature in endpoint_t:
            endpoints.append({
                "Mixture Name": "pure_endpoint_constraint",
                "Solid Component Index (zero-based)": component,
                "Solid Component Name": f"component_{component + 1}",
                "Solid Component Mole Fraction": 1.0,
                "Temperature [K]": temperature,
                "gamma": 1.0,
                "ln_gamma": 0.0,
                "sigma_ln_gamma_Tm": 0.0,
                "data_role": "virtual_pure_endpoint",
            })
    return pd.concat([training, pd.DataFrame(endpoints)], ignore_index=True, sort=False)


def _fit_models(training, scaler, observation_floor_variance,
                learn_additional_noise=True, endpoint_variance=1e-6,
                minimum_fixed_noise=None, fixed_white_variance=None):
    models = {}
    parameters = {}
    for component in (0, 1):
        frame = training[training["Solid Component Index (zero-based)"].eq(component)]
        x = np.column_stack((frame["Solid Component Mole Fraction"].to_numpy(float),
                             frame["Temperature [K]"].to_numpy(float)))
        y = frame["gamma"].to_numpy(float)
        is_observed = frame["data_role"].ne("virtual_pure_endpoint").to_numpy()
        variance = np.full(len(frame), endpoint_variance, dtype=float)
        variance[is_observed] = np.maximum(
            frame.loc[is_observed, "sigma_ln_gamma_Tm"].to_numpy(float) ** 2,
            observation_floor_variance)
        model = UncertaintyAwareSLETorch().fit(
            x, y, scaler, variance, learn_additional_noise=learn_additional_noise,
            minimum_fixed_noise=minimum_fixed_noise,
            fixed_white_variance=fixed_white_variance)
        models[component] = model
        parameters[f"component_{component + 1}"] = model.parameters_record()
    return models, parameters


def _make_activity_plot(system, rows, model, output_folder, percentage,
                        props=None, figure_folder=None, file_prefix=""):
    """Plot GP(x,T) at measured T and along interpolation of fitted SLE T(x)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    out_rows = []
    slice_rows = []
    system_rows = rows[rows["Mixture Name"].eq(system)]
    for component, ax in enumerate(axes):
        data = system_rows[system_rows["Solid Component Index (zero-based)"].eq(component)].copy()
        if data.empty:
            ax.set_visible(False)
            continue
        color_role = {
            "training_observation": ("tab:blue", "Training observations"),
            "heldout_AL_observation": ("tab:green", "Held-out AL points used in fit"),
            "heldout_evaluation_only": ("tab:red", "Held-out evaluation points"),
        }
        for role, group in data.groupby("data_role"):
            color, label = color_role[role]
            low = group["gamma_target_95_low"].to_numpy(float)
            high = group["gamma_target_95_high"].to_numpy(float)
            center = group["gamma"].to_numpy(float)
            ax.errorbar(group["Solid Component Mole Fraction"], center,
                        yerr=np.vstack((np.maximum(center - low, 0.0),
                                        np.maximum(high - center, 0.0))), fmt="o",
                        color=color, ecolor=color, capsize=3, label=label, zorder=4)
        query = np.column_stack((data["Solid Component Mole Fraction"].to_numpy(float),
                                 data["Temperature [K]"].to_numpy(float)))
        mean, _, ln_mean, ln_std = model[component].predict(query)
        pred_low = np.exp(ln_mean - CONFIDENCE_Z * ln_std)
        pred_high = np.exp(ln_mean + CONFIDENCE_Z * ln_std)
        ax.scatter(data["Solid Component Mole Fraction"], mean, marker="s",
                   color="black", s=18, label="GP at measured (x,T)", zorder=5)
        fitted = data[data["data_role"].isin(
            ("training_observation", "heldout_AL_observation"))].copy()
        reference = fitted[["Solid Component Mole Fraction", "Temperature [K]"]].drop_duplicates(
            subset=["Solid Component Mole Fraction"]).sort_values("Solid Component Mole Fraction")
        reference_x = reference["Solid Component Mole Fraction"].to_numpy(float)
        reference_t = reference["Temperature [K]"].to_numpy(float)
        if props is not None and reference_x[-1] < 1.0:
            reference_x = np.r_[reference_x, 1.0]
            reference_t = np.r_[reference_t, props[component]["Tm_K"]]
        path_x = np.linspace(reference_x[0], reference_x[-1], 160)
        path_t = PchipInterpolator(reference_x, reference_t)(path_x)
        path_mean, _, path_ln_mean, path_ln_std = model[component].predict(
            np.column_stack((path_x, path_t)))
        ax.plot(path_x, path_mean, color="tab:purple", linewidth=1.7,
                label="GP along measured SLE T(x)")
        # A GP(x,T) has no unique one-dimensional curve. Fixed measured-T
        # slices expose the full composition domain without inventing T(x)
        # outside the observed liquidus branch.
        full_x = np.linspace(0.0, 1.0, 201)
        slice_temperatures = np.unique([
            float(fitted["Temperature [K]"].min()),
            float(fitted["Temperature [K]"].max()),
        ])
        for slice_index, temperature in enumerate(slice_temperatures):
            full_gamma = model[component].predict(
                np.column_stack((full_x, np.full_like(full_x, temperature))))[0]
            ax.plot(full_x, full_gamma, linestyle="--", linewidth=1.4,
                    color=("tab:orange" if slice_index == 0 else "tab:green"),
                    label=f"GP at measured T={temperature:g} K")
            slice_rows.extend({
                "Mixture Name": system, "component": component + 1,
                "x_i": float(xi), "T_fixed_K": temperature,
                "gamma_GP_mean": float(gamma),
            } for xi, gamma in zip(full_x, full_gamma))
        ax.scatter([1], [1], marker="*", color="tab:red", edgecolor="black", s=130,
                   label="Exact pure endpoint γ=1", zorder=7)
        ax.set(title=f"Component {component + 1}: {data['Solid Component Name'].iloc[0]}",
               xlabel="Component mole fraction, xᵢ", xlim=(0, 1.02))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
        for idx, (_, row) in enumerate(data.iterrows()):
            out_rows.append({
                "Mixture Name": system,
                "data_role": row["data_role"],
                "Source Row": row["Source Row"],
                "component": component + 1,
                "chemical": row["Solid Component Name"],
                "x_i": row["Solid Component Mole Fraction"],
                "T_K": row["Temperature [K]"],
                "gamma_quadratic_property_target": row["gamma"],
                "sigma_Tm_K": row["Tm_sigma_K"],
                "sigma_ln_gamma_Tm": row["sigma_ln_gamma_Tm"],
                "gamma_target_95_low": row["gamma_target_95_low"],
                "gamma_target_95_high": row["gamma_target_95_high"],
                "gamma_GP_mean": mean[idx],
                "gamma_GP_95_low": pred_low[idx],
                "gamma_GP_95_high": pred_high[idx],
            })
    axes[0].set_ylabel("Activity coefficient, γ")
    fig.suptitle(f"{system}\nQuadratic pure properties; σTm = {percentage}% of discrepancy")
    fig.text(0.5, 0.01, "Fusion enthalpies are fixed. Target intervals propagate only the assigned pure melting-point uncertainty.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig((figure_folder or output_folder) / f"{file_prefix}activity_coefficient_fit.png", dpi=220)
    if figure_folder is None:
        fig.savefig(output_folder / f"{file_prefix}activity_coefficient_fit.pdf")
    plt.close(fig)
    pd.DataFrame(slice_rows).to_csv(
        output_folder / f"{file_prefix}full_composition_gp_slices.csv", index=False)
    return out_rows


def _phase_diagram(system, raw, props, models, output_folder, seed, percentage,
                   figure_folder=None, file_prefix=""):
    from lib import thermoAux as thermo

    names = [props[i]["component_name"] for i in (0, 1)]
    pure_props = [[names[i], props[i]["Tm_K"], props[i]["Hfus_J_per_mol"], 0.0, 0.0]
                  for i in (0, 1)]
    x_grid = np.linspace(0.0, 1.0, 51)
    tm_mean = np.array([props[i]["Tm_K"] for i in (0, 1)])
    tm_sigma = np.array([props[i]["Tm_sigma_K"] for i in (0, 1)])
    rng = np.random.default_rng(seed)
    tm_samples = rng.normal(tm_mean, tm_sigma, size=(MC_SAMPLES, 2))
    curves = _phase_curves_for_tm_samples(x_grid, pure_props, models, tm_samples)
    central = _phase_curves_for_tm_samples(x_grid, pure_props, models, tm_mean.reshape(1, 2))[0]
    low, high = np.nanquantile(curves, [0.025, 0.975], axis=0)
    mean = np.nanmean(curves, axis=0)
    ideal = thermo.compute_Tx_SLE_Ideal_Binary(pure_props[0], pure_props[1], x1_range=x_grid)
    curve_df = pd.DataFrame({"x1": x_grid, "GP_T_mean_K": mean,
                             "GP_T_95_low_K": low, "GP_T_95_high_K": high,
                             "GP_T_central_Tm_K": central, "ideal_T_K": ideal[:, 1]})
    curve_df.to_csv(output_folder / f"{file_prefix}phase_diagram_curves.csv", index=False)
    raw.to_csv(output_folder / f"{file_prefix}experimental_points.csv", index=False)
    phase_residuals = raw[["Mixture Name", "Source Row", "plot_role", "x1", "T_K"]].copy()
    phase_residuals["GP_phase_T_central_K"] = np.interp(phase_residuals["x1"], x_grid, central)
    phase_residuals["GP_minus_experiment_K"] = (
        phase_residuals["GP_phase_T_central_K"] - phase_residuals["T_K"])
    phase_residuals.to_csv(output_folder / f"{file_prefix}phase_point_residuals.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    for role, label, color, marker in (
        ("training_system_data", "Training SLE points", "black", "o"),
        ("heldout_AL", "Held-out AL points used", "tab:green", "o"),
        ("heldout_evaluation", "Held-out evaluation points", "tab:red", "^"),
        ("heldout_non_AL", "Other held-out data", "0.55", "o"),
    ):
        subset = raw[raw["plot_role"].eq(role)]
        if not subset.empty:
            ax.scatter(subset["x1"], subset["T_K"], color=color, marker=marker,
                       facecolors="none" if role == "heldout_evaluation" else color,
                       s=55 if role != "training_system_data" else 32, label=label, zorder=4)
    ax.plot(ideal[:, 0], ideal[:, 1], linestyle=":", color="0.5", label="Ideal SLE")
    ax.fill_between(x_grid, low, high, color="tab:blue", alpha=0.2,
                    label="Pure Tm discrepancy propagated (95%)")
    ax.plot(x_grid, mean, color="tab:blue", linewidth=2, label="GP-based phase curve")
    ax.plot(x_grid, central, color="tab:blue", linestyle="--", linewidth=1,
            label="Central extrapolated Tm values")
    ax.set(xlabel=f"Mole fraction of {names[0]}", ylabel="Liquidus temperature / K",
           xlim=(0, 1))
    ax.set_title(f"{system}\nσTm = {percentage}% of literature discrepancy")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig((figure_folder or output_folder) / f"{file_prefix}phase_diagram.png", dpi=220)
    if figure_folder is None:
        fig.savefig(output_folder / f"{file_prefix}phase_diagram.pdf")
    plt.close(fig)
    pd.DataFrame({
        "sample": np.repeat(np.arange(MC_SAMPLES), len(x_grid)),
        "x1": np.tile(x_grid, MC_SAMPLES),
        "T_K": curves.reshape(-1),
        "Tm_component_1_sample_K": np.repeat(tm_samples[:, 0], len(x_grid)),
        "Tm_component_2_sample_K": np.repeat(tm_samples[:, 1], len(x_grid)),
    }).to_csv(output_folder / f"{file_prefix}phase_diagram_tm_samples.csv", index=False)
    return curve_df


def run(source_run=SOURCE_RUN, quadratic_run=QUADRATIC_RUN,
        uncertainty_percentages=UNCERTAINTY_PERCENTAGES):
    torch.set_num_threads(1)
    rows, property_table, props_by_system, raw_points, acquired, evaluation = _load_data(
        source_run, quadratic_run)
    temps = rows["Temperature [K]"].to_numpy(float)
    temperature_range = (float(temps.min()), float(temps.max()))
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(np.array([
        [0.0, temperature_range[0]], [1.0, temperature_range[1]],
    ]))
    acal_path = ROOT / "reference/ACAL/cbb5a5f/Code"
    sys.path.insert(0, str(acal_path))
    now = datetime.now(ZoneInfo("America/New_York"))
    output = ROOT / "data/output" / now.strftime("%Y%m%d") / now.strftime(
        "quadratic_property_transfer_%H%M%S_%f")
    output.mkdir(parents=True)
    figures = output / "figures"
    figures.mkdir()
    property_table.to_csv(output / "quadratic_property_estimates_used.csv", index=False)
    acquired.to_csv(output / "heldout_active_learning_points.csv", index=False)
    evaluation.to_csv(output / "heldout_evaluation_points.csv", index=False)
    all_metrics = []
    all_fit_metrics = []
    for percentage in uncertainty_percentages:
        fraction = percentage / 100.0
        scenario_rows = rows.copy()
        scenario_rows["Tm_sigma_K"] = scenario_rows["Tm_sigma_K"] * fraction
        scenario_rows["sigma_ln_gamma_Tm"] = (
            scenario_rows["Hfus_J_per_mol"] /
            (R_GAS * scenario_rows["Tm_K"] ** 2) * scenario_rows["Tm_sigma_K"]
        )
        scenario_rows["gamma_target_95_low"] = np.exp(
            scenario_rows["ln_gamma"] - CONFIDENCE_Z * scenario_rows["sigma_ln_gamma_Tm"])
        scenario_rows["gamma_target_95_high"] = np.exp(
            scenario_rows["ln_gamma"] + CONFIDENCE_Z * scenario_rows["sigma_ln_gamma_Tm"])
        scenario_props = {
            system: {
                component: {**record, "Tm_sigma_K": record["Tm_sigma_K"] * fraction}
                for component, record in records.items()
            }
            for system, records in props_by_system.items()
        }
        training = _build_training(scenario_rows, temperature_range)
        observation_floor_variance = 1e-3 if percentage == 0 else 1e-6
        models, parameters = _fit_models(training, scaler, observation_floor_variance)
        scenario_folder = output / f"uncertainty_{percentage:03d}pct"
        scenario_folder.mkdir()
        training.to_csv(scenario_folder / "model_training_data_with_endpoints.csv", index=False)
        scenario_rows.to_csv(scenario_folder / "activity_targets_with_uncertainty.csv", index=False)
        (scenario_folder / "model_parameters.json").write_text(json.dumps(parameters, indent=2))
        (scenario_folder / "noise_floor.json").write_text(json.dumps({
            "observed_ln_gamma_variance_floor": observation_floor_variance,
            "virtual_endpoint_ln_gamma_variance": 1e-6,
        }, indent=2))

        predicted = []
        for _, row in scenario_rows.iterrows():
            component = int(row["Solid Component Index (zero-based)"])
            x = np.array([[float(row["Solid Component Mole Fraction"]), float(row["Temperature [K]"])]])
            mean, std, ln_mean, ln_std = models[component].predict(x)
            predicted.append({
                "Mixture Name": row["Mixture Name"], "Source Row": row["Source Row"],
                "data_role": row["data_role"], "component": component + 1,
                "x_i": x[0, 0], "T_K": x[0, 1],
                "gamma_target": row["gamma"], "ln_gamma_target": row["ln_gamma"],
                "gamma_GP_mean": mean[0], "gamma_GP_std": std[0],
                "gamma_GP_95_low": np.exp(ln_mean[0] - CONFIDENCE_Z * ln_std[0]),
                "gamma_GP_95_high": np.exp(ln_mean[0] + CONFIDENCE_Z * ln_std[0]),
                "uncertainty_percent_of_current": percentage,
                "sigma_Tm_K": row["Tm_sigma_K"],
                "sigma_ln_gamma_Tm": row["sigma_ln_gamma_Tm"],
            })
        predictions = pd.DataFrame(predicted)
        predictions.to_csv(scenario_folder / "activity_coefficient_predictions.csv", index=False)
        fit_rows = predictions[predictions["data_role"].isin(
            ("training_observation", "heldout_AL_observation"))]
        fit_metrics = []
        for (system, role, component), group in fit_rows.groupby(
                ["Mixture Name", "data_role", "component"]):
            row_out = {
                "uncertainty_percent_of_current": percentage,
                "Mixture Name": system,
                "data_role": role,
                "component": int(component),
                "n_points": len(group),
                "RMSE_ln_gamma_in_sample": float(np.sqrt(np.mean((np.log(group["gamma_GP_mean"]) -
                                                                     group["ln_gamma_target"]) ** 2))),
                "RMSE_gamma_in_sample": float(np.sqrt(np.mean((group["gamma_GP_mean"] -
                                                                group["gamma_target"]) ** 2))),
            }
            fit_metrics.append(row_out)
            all_fit_metrics.append(row_out)
        pd.DataFrame(fit_metrics).to_csv(scenario_folder / "training_fit_metrics_in_sample.csv", index=False)

        evaluation_predictions = predictions[predictions["data_role"].eq("heldout_evaluation_only")]
        metrics = []
        for component, group in evaluation_predictions.groupby("component"):
            row_out = {
                "uncertainty_percent_of_current": percentage,
                "component": int(component), "n_heldout_evaluation_points": len(group),
                "RMSE_ln_gamma": float(np.sqrt(np.mean((np.log(group["gamma_GP_mean"]) -
                                                              group["ln_gamma_target"]) ** 2))),
                "RMSE_gamma": float(np.sqrt(np.mean((group["gamma_GP_mean"] -
                                                     group["gamma_target"]) ** 2))),
                "metric_interpretation": "Diagnostic only: held-out TEACl SLE data contributed to its quadratic-derived pure properties and target construction.",
            }
            metrics.append(row_out)
            all_metrics.append(row_out)
        pd.DataFrame(metrics).to_csv(scenario_folder / "heldout_diagnostic_metrics.csv", index=False)

        plot_rows = []
        for system in list(TRAIN_SYSTEMS) + [HOLDOUT_SYSTEM]:
            folder = scenario_folder / _slug(system)
            folder.mkdir()
            _phase_diagram(
                system, raw_points[raw_points["Mixture Name"].eq(system)],
                scenario_props[system], models, folder,
                RANDOM_SEED + list(TRAIN_SYSTEMS + (HOLDOUT_SYSTEM,)).index(system), percentage,
                figure_folder=figures,
                file_prefix=f"uncertainty_{percentage:03d}pct_{_slug(system)}_")
            plot_rows.extend(_make_activity_plot(
                system, scenario_rows, models, folder, percentage,
                props=scenario_props[system], figure_folder=figures,
                file_prefix=f"uncertainty_{percentage:03d}pct_{_slug(system)}_"))
        pd.DataFrame(plot_rows).to_csv(scenario_folder / "activity_coefficient_fit_rows.csv", index=False)

    pd.DataFrame(all_metrics).to_csv(output / "heldout_diagnostic_metrics_all_percentages.csv", index=False)
    pd.DataFrame(all_fit_metrics).to_csv(output / "training_fit_metrics_all_percentages.csv", index=False)
    (output / "run_manifest.json").write_text(json.dumps({
        "source_transfer_run": str(Path(source_run).resolve().relative_to(ROOT)),
        "quadratic_property_run": str(Path(quadratic_run).resolve().relative_to(ROOT)),
        "training_systems": list(TRAIN_SYSTEMS),
        "heldout_system": HOLDOUT_SYSTEM,
        "heldout_active_learning_points": int(len(acquired)),
        "heldout_evaluation_rows": int(len(evaluation)),
        "uncertainty_percentages_of_current_sigma_Tm": list(uncertainty_percentages),
        "zero_percent_observation_noise": "At 0% only, the inferred ln(gamma) targets retain a 1e-3 variance floor to stabilize the pooled GP fit. Virtual gamma=1 endpoints retain variance 1e-6.",
        "heldout_design": "The same three AL rows are included in training; remaining seven SLE rows are evaluation only.",
        "pure_properties": "Each system/component uses the quadratic-derived Tm and Hfus; Hfus is fixed. Tm uncertainty is sigma_Tm=abs(Tm_quadratic-Tm_literature). Target sigma_ln_gamma=Hfus/(R*Tm_quadratic^2)*sigma_Tm.",
        "phase_diagram_uncertainty": f"For each {tuple(uncertainty_percentages)}% case, {MC_SAMPLES} seeded independent normal samples of each component Tm use that percentage of its system-specific literature-quadratic discrepancy as sigma; Hfus and GP posterior-mean gamma are fixed. Bands are pointwise 95% quantiles.",
        "activity_coefficient_GP": "Independent component-position GPyTorch x,T GPs, fixed heteroscedastic variance in ln(gamma), RQ+White kernel, plus exact gamma=1 pure endpoints.",
        "liquidus_branch_combination": "Each component-solid equilibrium branch is followed continuously from its pure melting endpoint by selecting the temperature root nearest the previous composition. The liquidus is the upper envelope of the two branches.",
        "holdout_caveat": "TEACl extrapolated properties were estimated from the full TEACl liquidus curve, including evaluation compositions. Heldout GP metrics therefore diagnose the effect of these property estimates but are not leakage-free performance estimates.",
        "excluded_systems": {
            "tetramethylammonium chloride + tetrabutylammonium chloride": "Boundary minimum; second liquidus branch not observed/assigned.",
            "tetramethylammonium chloride + tetraethylammonium bromide": "Missing second-component SMILES and literature pure properties in the source workflow.",
        },
        "uncertainty_distribution_assumption": "Normal distribution centered at quadratic Tm with standard deviation equal to the absolute literature-quadratic discrepancy; this is a diagnostic uncertainty assignment, not a statistical estimate.",
    }, indent=2))
    print(output)
    print("\nHeld-out diagnostic metrics:")
    print(pd.DataFrame(all_metrics).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", default=str(SOURCE_RUN.relative_to(ROOT)))
    parser.add_argument("--quadratic-run", default=str(QUADRATIC_RUN.relative_to(ROOT)))
    parser.add_argument("--percentages", nargs="+", type=int,
                        default=UNCERTAINTY_PERCENTAGES)
    args = parser.parse_args()
    run(args.source_run, args.quadratic_run, tuple(args.percentages))
