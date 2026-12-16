"""Infer pure properties from quadratic fits to binary liquidus branches.

The endpoint relation assumes smooth excess Gibbs energy, so at a pure
component endpoint d(ln gamma_i)/d(x_i)=0. Differentiating
ln(x_i gamma_i)=H_fus/R*(1/T_m-1/T) then gives
T_m=T(x_i=1) and H_fus=R*T_m**2/(dT/dx_i at x_i=1).

This is an exploratory point-estimate workflow. It treats all values as exact,
does not propagate uncertainty, and fits one composition-temperature GP to
each mixture/component branch independently.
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
from sklearn.preprocessing import MinMaxScaler

from data_processing.calculate_activity_coefficients import (
    _to_j_per_mol, _to_kelvin, R_GAS,
)
from models.abranches_sle_torch import AbranchesSLETorch

PURE_COMPONENTS = ROOT / "data/input/pure_component_literature.xlsx"


def _split_cell(value):
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";")]


def _slug(value):
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")


def _tetraalkyl_systems(data):
    systems = []
    for mixture, frame in data.groupby("Mixture Name", dropna=True):
        names = _split_cell(frame["Component Names (ordered; ; separated)"].iloc[0])
        if len(names) == 2 and names[0].lower() == "tetramethylammonium chloride" \
                and names[1].lower().startswith("tetra"):
            systems.append(mixture)
    return tuple(systems)


def _literature_properties_by_name(path):
    melting = pd.read_excel(path, sheet_name="Melting Point")
    fusion = pd.read_excel(path, sheet_name="Enthalpy of Fusion")
    output = {}
    for frame, prop, converter in (
        (melting, "Tm", _to_kelvin),
        (fusion, "Hfus", _to_j_per_mol),
    ):
        value_unit_column = "Value Unit" if "Value Unit" in frame.columns else "Unit"
        if value_unit_column not in frame.columns:
            raise ValueError(f"Pure-property sheet is missing a value-unit column: {list(frame.columns)}")
        for _, row in frame.iterrows():
            name = str(row["Full Name"]).strip().lower()
            try:
                value = converter(row["Value"], row[value_unit_column])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            output.setdefault(name, {})[prop] = float(value)
            output[name][f"{prop}_source"] = row["Value Source"]
    return output


def _collect_liquidus_branches(data, systems):
    branches = {mixture: {} for mixture in systems}
    points_by_system = {}
    assignment_rows = []
    for mixture in systems:
        mixture_rows = data[data["Mixture Name"].eq(mixture)].copy()
        points = []
        for row_index, row in mixture_rows.iterrows():
            try:
                fractions = [float(x) for x in _split_cell(row["Composition (ordered mole fractions; ; separated)"])]
                if len(fractions) != 2:
                    continue
                x1 = fractions[0]
                t_kelvin = _to_kelvin(row["Value"], row["Value Unit"])
            except (TypeError, ValueError):
                continue
            points.append({
                "row_index": row_index,
                "Source Row": row.get("Source Row", row_index + 2),
                "x1": x1,
                "T_K": t_kelvin,
                "row": row,
            })
        points.sort(key=lambda item: item["x1"])
        points_by_system[mixture] = points
        if len(points) < 4:
            continue
        minimum_index = int(np.argmin([point["T_K"] for point in points]))
        eutectic_x1 = points[minimum_index]["x1"]
        boundary_minimum = minimum_index in {0, len(points) - 1}
        for index, point in enumerate(points):
            if index == minimum_index:
                assignment_rows.append({
                    "mixture": mixture, "Source Row": point["Source Row"],
                    "x1": point["x1"], "T_K": point["T_K"],
                    "branch_component_index": np.nan, "branch_status": "minimum_unassigned",
                    "eutectic_x1_estimate": eutectic_x1,
                    "boundary_minimum": boundary_minimum,
                })
                continue
            if boundary_minimum and minimum_index == 0:
                component = 0
                status = "single_observed_component_1_branch_boundary_minimum"
            elif boundary_minimum and minimum_index == len(points) - 1:
                component = 1
                status = "single_observed_component_2_branch_boundary_minimum"
            else:
                component = 0 if point["x1"] > eutectic_x1 else 1
                status = "assigned_by_side_of_interior_minimum"
            component_names = _split_cell(point["row"]["Component Names (ordered; ; separated)"])
            smiles = _split_cell(point["row"].get("Component SMILES (ordered; ; separated)", ""))
            x_i = point["x1"] if component == 0 else 1.0 - point["x1"]
            branch_record = {
                "mixture": mixture,
                "Source Row": point["Source Row"],
                "component_index": component,
                "component_name": component_names[component],
                "SMILES": smiles[component] if len(smiles) > component else "",
                "x_i": x_i,
                "x1": point["x1"],
                "T_K": point["T_K"],
                "branch_assignment_status": status,
            }
            branches[mixture].setdefault(component, []).append(branch_record)
            assignment_rows.append({
                "mixture": mixture, "Source Row": point["Source Row"],
                "x1": point["x1"], "T_K": point["T_K"],
                "branch_component_index": component, "branch_status": status,
                "eutectic_x1_estimate": eutectic_x1,
                "boundary_minimum": boundary_minimum,
            })
    return branches, points_by_system, pd.DataFrame(assignment_rows)


def _fit_quadratic_branch(frame, mixture, component):
    x = frame["x_i"].to_numpy(float)
    temperature = frame["T_K"].to_numpy(float)
    coefficients = np.polyfit(x, temperature, deg=2)
    predicted = np.polyval(coefficients, x)
    residual_ss = float(np.sum((temperature - predicted) ** 2))
    total_ss = float(np.sum((temperature - temperature.mean()) ** 2))
    r_squared = 1.0 - residual_ss / total_ss if total_ss > 0 else 1.0
    intercept = float(np.polyval(coefficients, 1.0))
    endpoint_slope = float(2.0 * coefficients[0] + coefficients[1])
    if intercept <= 0 or endpoint_slope <= 0:
        raise ValueError(
            f"{mixture}, component {component + 1}: "
            f"nonphysical pure endpoint (Tm={intercept:.4g} K, slope={endpoint_slope:.4g} K/fraction)."
        )
    enthalpy = float(R_GAS * intercept ** 2 / endpoint_slope)
    return coefficients, intercept, endpoint_slope, enthalpy, r_squared


def _make_property_records(data, systems, branches, literature):
    property_by_mixture = {}
    property_rows = []
    branch_rows = []
    for mixture in systems:
        system_rows = data[data["Mixture Name"].eq(mixture)]
        names = _split_cell(system_rows["Component Names (ordered; ; separated)"].iloc[0])
        smiles = _split_cell(system_rows["Component SMILES (ordered; ; separated)"].iloc[0])
        mixture_properties = {}
        for component in (0, 1):
            name = names[component]
            component_smiles = smiles[component] if len(smiles) > component else ""
            lit = literature.get(name.lower(), {})
            frame = pd.DataFrame(branches[mixture].get(component, []))
            estimate = {
                "mixture": mixture,
                "component_index": component,
                "component_name": name,
                "SMILES": component_smiles,
                "n_branch_points": int(len(frame)),
                "x_i_min": float(frame["x_i"].min()) if not frame.empty else np.nan,
                "x_i_max": float(frame["x_i"].max()) if not frame.empty else np.nan,
                "quadratic_a_K": np.nan,
                "quadratic_b_K": np.nan,
                "quadratic_c_K": np.nan,
                "quadratic_R_squared": np.nan,
                "endpoint_slope_dT_dxi_K_per_fraction": np.nan,
                "Tm_predicted_K": np.nan,
                "Tm_literature_K": lit.get("Tm", np.nan),
                "Tm_difference_predicted_minus_literature_K": np.nan,
                "Hfus_predicted_J_per_mol": np.nan,
                "Hfus_literature_J_per_mol": lit.get("Hfus", np.nan),
                "Hfus_difference_predicted_minus_literature_J_per_mol": np.nan,
                "Tm_literature_source": lit.get("Tm_source", "not available in pure-property workbook"),
                "Hfus_literature_source": lit.get("Hfus_source", "not available in pure-property workbook"),
                "property_estimate_status": "insufficient branch data",
            }
            if len(frame) >= 3:
                try:
                    coefficients, tm_fit, slope, hfus_fit, r_squared = _fit_quadratic_branch(
                        frame, mixture, component)
                    estimate.update({
                        "quadratic_a_K": float(coefficients[0]),
                        "quadratic_b_K": float(coefficients[1]),
                        "quadratic_c_K": float(coefficients[2]),
                        "quadratic_R_squared": r_squared,
                        "endpoint_slope_dT_dxi_K_per_fraction": slope,
                        "Tm_predicted_K": tm_fit,
                        "Tm_difference_predicted_minus_literature_K": (
                            tm_fit - lit["Tm"] if "Tm" in lit else np.nan),
                        "Hfus_predicted_J_per_mol": hfus_fit,
                        "Hfus_difference_predicted_minus_literature_J_per_mol": (
                            hfus_fit - lit["Hfus"] if "Hfus" in lit else np.nan),
                        "property_estimate_status": "quadratic_endpoint_estimate",
                    })
                    mixture_properties[component] = estimate
                    for _, point in frame.iterrows():
                        branch_rows.append({
                            "mixture": mixture,
                            "component_index": component,
                            "component_name": name,
                            "Source Row": point["Source Row"],
                            "x_i": float(point["x_i"]),
                            "x1": float(point["x1"]),
                            "T_experimental_K": float(point["T_K"]),
                            "T_quadratic_fit_K": float(np.polyval(coefficients, point["x_i"])),
                            "branch_assignment_status": point.get("branch_assignment_status", ""),
                        })
                except ValueError as exc:
                    estimate["property_estimate_status"] = f"failed: {exc}"
            mixture_properties[component] = estimate
            property_rows.append(estimate)
        property_by_mixture[mixture] = mixture_properties
    return property_by_mixture, pd.DataFrame(property_rows), pd.DataFrame(branch_rows)


def _recalculate_gamma(branches, property_by_mixture):
    rows = []
    for mixture, mixture_branches in branches.items():
        for component, records in mixture_branches.items():
            props = property_by_mixture[mixture].get(component)
            if props is None or props["property_estimate_status"] != "quadratic_endpoint_estimate":
                continue
            for row in records:
                x_i = float(row["x_i"])
                temperature = float(row["T_K"])
                try:
                    if x_i <= 0 or temperature <= 0:
                        continue
                    ln_gamma = (props["Hfus_predicted_J_per_mol"] / R_GAS *
                                (1.0 / props["Tm_predicted_K"] - 1.0 / temperature) - np.log(x_i))
                    gamma = float(np.exp(ln_gamma))
                    rows.append({
                        "Mixture Name": mixture,
                        "Source Row": row["Source Row"],
                        "Solid Component Name": props["component_name"],
                        "Solid Component Index (zero-based)": component,
                        "Solid Component Mole Fraction": x_i,
                        "Temperature [K]": temperature,
                        "gamma": gamma,
                        "ln_gamma": float(ln_gamma),
                        "Pure Melting Point [K]": props["Tm_predicted_K"],
                        "Pure Enthalpy of Fusion [J/mol]": props["Hfus_predicted_J_per_mol"],
                        "Property Estimate Source": "quadratic experimental liquidus branch endpoint",
                    })
                except (TypeError, ValueError, KeyError, OverflowError):
                    continue
    return pd.DataFrame(rows)


def _make_phase_and_gamma_plots(data, systems, points_by_system, properties,
                                gamma_data, scaler, models, output):
    parameters = {}
    fit_metrics = []
    for mixture in systems:
        mixture_slug = _slug(mixture)
        folder = output / mixture_slug
        folder.mkdir(exist_ok=True)
        system_data = data[data["Mixture Name"].eq(mixture)].copy()
        system_targets = gamma_data[gamma_data["Mixture Name"].eq(mixture)].copy()
        estimates = properties[mixture]

        fig, ax = plt.subplots(figsize=(7.4, 5.4))
        valid_points = [(point["x1"], point["T_K"]) for point in points_by_system[mixture]]
        if valid_points:
            points = np.asarray(valid_points)
            ax.scatter(points[:, 0], points[:, 1], color="black", s=34,
                       label="Literature SLE points", zorder=4)

        for component in (0, 1):
            prop = estimates[component]
            if prop["property_estimate_status"] != "quadratic_endpoint_estimate":
                continue
            observed = system_targets[system_targets["Solid Component Index (zero-based)"].eq(component)]
            if observed.empty:
                continue
            x_min = float(observed["Solid Component Mole Fraction"].min())
            observed_x = observed["Solid Component Mole Fraction"].to_numpy(float)
            observed_t = observed["Temperature [K]"].to_numpy(float)
            predicted_at_targets = models[mixture][component].predict(
                np.column_stack((observed_x, observed_t)))[0]
            gamma_target = observed["gamma"].to_numpy(float)
            ln_residual = np.log(predicted_at_targets) - observed["ln_gamma"].to_numpy(float)
            fit_metrics.append({
                "mixture": mixture,
                "component_index": component,
                "component_name": prop["component_name"],
                "n_exact_inferred_gamma_targets": int(len(observed)),
                "in_sample_RMSE_gamma": float(np.sqrt(np.mean((predicted_at_targets - gamma_target) ** 2))),
                "in_sample_RMSE_ln_gamma": float(np.sqrt(np.mean(ln_residual ** 2))),
                "evaluation": "in-sample",
            })
            x_grid = np.linspace(x_min, 1.0, 121)
            temperature = np.polyval(
                [prop["quadratic_a_K"], prop["quadratic_b_K"], prop["quadratic_c_K"]], x_grid)
            x1_grid = x_grid if component == 0 else 1.0 - x_grid
            order = np.argsort(x1_grid)
            ax.plot(x1_grid[order], temperature[order], linewidth=2,
                    label=f"Component {component + 1} quadratic liquidus")
            ax.scatter(1.0 if component == 0 else 0.0, prop["Tm_predicted_K"],
                       marker="s", s=60, label=f"Component {component + 1} predicted Tm")
            pure_x1 = 1.0 if component == 0 else 0.0
            # Literature Tm is shown at its pure composition as a separate reference.
            if pd.notna(prop["Tm_literature_K"]):
                ax.scatter(pure_x1, prop["Tm_literature_K"], marker="*", s=130,
                           facecolors="none", edgecolors="tab:red", linewidth=1.5,
                           label=f"Component {component + 1} literature Tm")

        ax.set(xlabel="Mole fraction of component 1", ylabel="Liquidus temperature / K",
               xlim=(0, 1), title=f"{mixture}\nQuadratic fits to separate liquidus branches")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(folder / "quadratic_liquidus_branches.png", dpi=220)
        fig.savefig(folder / "quadratic_liquidus_branches.pdf")
        plt.close(fig)

        for component in (0, 1):
            prop = estimates[component]
            if prop["property_estimate_status"] != "quadratic_endpoint_estimate":
                continue
            observed = system_targets[system_targets["Solid Component Index (zero-based)"].eq(component)]
            if observed.empty:
                continue
            x_min = float(observed["Solid Component Mole Fraction"].min())
            x_grid = np.linspace(x_min, 1.0, 121)
            temperature = np.polyval(
                [prop["quadratic_a_K"], prop["quadratic_b_K"], prop["quadratic_c_K"]], x_grid)
            model_x = np.column_stack((x_grid, temperature))
            gamma_mean, _ = models[mixture][component].predict(model_x)

            fig, ax = plt.subplots(figsize=(6.5, 4.8))
            ax.scatter(observed["Solid Component Mole Fraction"], observed["gamma"],
                       color="black", s=38, label="Exact inferred γ targets")
            ax.plot(x_grid, gamma_mean, color="tab:blue", linewidth=2,
                    label="Independent GPyTorch GP mean")
            ax.scatter([1.0], [1.0], color="tab:red", marker="*", s=130,
                       edgecolors="black", label="Exact pure-component endpoint")
            ax.set(xlabel="Component mole fraction, xᵢ", ylabel="Activity coefficient, γ",
                   xlim=(max(0.0, x_min - 0.03), 1.04), ylim=(0.0, None),
                   title=f"{mixture}\n{prop['component_name']}: exact-target GP fit")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(folder / f"activity_coefficient_component_{component + 1}.png", dpi=220)
            fig.savefig(folder / f"activity_coefficient_component_{component + 1}.pdf")
            plt.close(fig)

            predictions = pd.DataFrame({
                "x_i": x_grid,
                "T_quadratic_K": temperature,
                "gamma_GP_mean": gamma_mean,
            })
            predictions.to_csv(folder / f"activity_coefficient_component_{component + 1}_curve.csv", index=False)
            parameters[f"{mixture_slug}_component_{component + 1}"] = (
                models[mixture][component].parameters_record())
        system_targets.to_csv(folder / "exact_inferred_activity_coefficients.csv", index=False)
        system_data.to_csv(folder / "source_mixture_rows.csv", index=False)
    return parameters, pd.DataFrame(fit_metrics)


def run(source_run):
    torch.set_num_threads(1)
    source = Path(source_run).resolve()
    data = pd.read_csv(source / "literature_activity_coefficients.csv")
    systems = _tetraalkyl_systems(data)
    if not systems:
        raise ValueError("No tetraalkylammonium binary systems found in the input data.")
    branches, points_by_system, assignments = _collect_liquidus_branches(data, systems)
    literature = _literature_properties_by_name(PURE_COMPONENTS)
    properties, property_table, branch_table = _make_property_records(
        data, systems, branches, literature)
    gamma_data = _recalculate_gamma(branches, properties)
    if gamma_data.empty:
        raise ValueError("No branches had enough points and physical quadratic endpoint estimates to fit the GP.")

    valid_properties = [
        prop for system in properties.values() for prop in system.values()
        if prop["property_estimate_status"] == "quadratic_endpoint_estimate"
    ]
    min_temperature = min(float(gamma_data["Temperature [K]"].min()),
                          min(p["Tm_predicted_K"] for p in valid_properties))
    max_temperature = max(float(gamma_data["Temperature [K]"].max()),
                          max(p["Tm_predicted_K"] for p in valid_properties))
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(np.asarray([
        [0.0, min_temperature], [1.0, max_temperature],
    ]))

    models = {}
    for mixture in systems:
        models[mixture] = {}
        for component in (0, 1):
            targets = gamma_data[
                gamma_data["Mixture Name"].eq(mixture) &
                gamma_data["Solid Component Index (zero-based)"].eq(component)
            ].copy()
            if targets.empty:
                continue
            observed_x = targets["Solid Component Mole Fraction"].to_numpy(float)
            observed_t = targets["Temperature [K]"].to_numpy(float)
            x = np.column_stack((observed_x, observed_t))
            # Exact gamma=1 constraints at the pure endpoint over several T values.
            property_record = properties[mixture][component]
            if property_record["property_estimate_status"] != "quadratic_endpoint_estimate":
                continue
            endpoint_t = np.linspace(min(min_temperature, property_record["Tm_predicted_K"]),
                                     max(max_temperature, property_record["Tm_predicted_K"]), 11)
            endpoint_t = np.unique(np.append(endpoint_t, property_record["Tm_predicted_K"]))
            endpoint = np.column_stack((np.ones(len(endpoint_t)), endpoint_t))
            train_x = np.vstack((x, endpoint))
            train_gamma = np.concatenate((targets["gamma"].to_numpy(float), np.ones(len(endpoint_t))))
            models[mixture][component] = AbranchesSLETorch().fit(train_x, train_gamma, scaler)

    now = datetime.now(ZoneInfo("America/New_York"))
    output = ROOT / "data/output" / now.strftime("%Y%m%d") / now.strftime("liquidus_quadratic_property_estimates_%H%M%S_%f")
    output.mkdir(parents=True)
    property_table.to_csv(output / "pure_property_estimates.csv", index=False)
    branch_table.to_csv(output / "quadratic_liquidus_branch_fits.csv", index=False)
    assignments.to_csv(output / "liquidus_branch_assignments.csv", index=False)
    gamma_data.to_csv(output / "exact_inferred_activity_coefficients_all.csv", index=False)
    gp_parameters, gp_fit_metrics = _make_phase_and_gamma_plots(
        data, systems, points_by_system, properties, gamma_data, scaler, models, output)
    (output / "gp_model_parameters.json").write_text(json.dumps(gp_parameters, indent=2))
    gp_fit_metrics.to_csv(output / "gp_fit_metrics_in_sample.csv", index=False)
    (output / "run_manifest.json").write_text(json.dumps({
        "source_run": str(source.relative_to(ROOT)),
        "systems": systems,
        "heldout_data": False,
        "evaluation": "All available tetraalkylammonium binary SLE points are used. This is an exploratory in-sample analysis; there is no held-out mixture or composition.",
        "scope_note": "The selected source dataset contains five TMACl + tetraalkylammonium chloride/bromide systems. It contains no tetraalkylammonium borohydride binary SLE system; the word borohydride in the request was interpreted as referring to the tetraalkylammonium transfer dataset discussed immediately before.",
        "liquidus_fit": "Separate degree-2 least-squares polynomial T(x_i) for each component-rich branch of the literature SLE data; shared eutectic points are excluded from branch fits.",
        "pure_property_inference": "Tm is the quadratic value at x_i=1. Assuming smooth excess Gibbs energy and d(ln gamma_i)/d(x_i)=0 at the pure endpoint, endpoint slope s=dT/dx_i gives Hfus=R*Tm^2/s.",
        "uncertainties": "No measurement, property, target, or GP confidence intervals are propagated or plotted. Quadratic-derived pure properties and recalculated gamma targets are treated as exact point estimates.",
        "activity_coefficients": "Recalculated from each branch-specific Tm/Hfus pair using the constant-fusion SLE equation. Each mixture/component branch has an independent x_i,T GPyTorch GP and exact gamma=1 endpoint constraints over a temperature grid.",
        "limitations": "Polynomial extrapolation to x_i=1 can be unstable, especially for sparsely sampled branches. Boundary-minimum mixtures have only one observed branch and no fit for the other component. TMACl has separate branch-derived property estimates in each mixture; these were not averaged.",
    }, indent=2))
    print(output)
    print(f"Systems included: {len(systems)}")
    print(property_table[[
        "mixture", "component_name", "n_branch_points", "quadratic_R_squared",
        "endpoint_slope_dT_dxi_K_per_fraction", "Tm_predicted_K", "Tm_literature_K",
        "Hfus_predicted_J_per_mol", "Hfus_literature_J_per_mol",
    ]].to_string(index=False))
    print("\nIn-sample GP fit RMSEs (exact inferred gamma targets):")
    print(gp_fit_metrics.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", default="data/output/20261119/tetraalkylammonium_transfer_092945_553059")
    run(parser.parse_args().source_run)
