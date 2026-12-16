"""Sparse Abranches-style GPyTorch SLE GP with role-aware SMILES inputs.

Each mixture/component branch contributes one or two midpoint-nearest measured
gamma targets. One fit excludes the held-out chemical system; a second fit
includes every eligible system but still uses only representative targets.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import os
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from data_processing.calculate_activity_coefficients import R_GAS, _to_kelvin
from data_processing.infer_pure_properties_from_liquidus import (
    _collect_liquidus_branches, _literature_properties_by_name,
    _make_property_records, _slug,
)
from encoders.role_aware_smiles import (
    RoleAwareScaler, canonical_smiles, describe_smiles, encode_rows,
    select_role_descriptors,
)
from models.abranches_sle_torch import AbranchesSLETorch

MIXTURE_PATH = ROOT / "data/input/mixture_literature.xlsx"
PURE_PATH = ROOT / "data/input/pure_component_literature.xlsx"
HOLDOUT = "tetramethylammonium chloride + tetrapropylammonium chloride"
ABRANCHES_CODE = ROOT / "reference/ACAL/cbb5a5f/Code"
ABRANCHES_COMMIT = "cbb5a5fc9a8eb1c0bb6d1620959aaf12138acad7"
ABRANCHES_GP_CONFIG = {
    "kernel": "RQ", "useWhiteKernel": True, "doLogY": True,
    "indepDim": False, "trainLikelihood": True,
}
# Keep one exact gamma=1 endpoint anchor per training solid identity. The
# surface plots impose the exact pure-endpoint relation analytically at x_i=1.
ENDPOINT_COUNT = 1
CONTOUR_X_COUNT = 101
CONTOUR_T_COUNT = 101


def _resolved_smiles(data, literature, pure_path=PURE_PATH):
    """Fill only names with a structure explicitly recorded in an input workbook."""
    by_name = {}
    sources = {}
    pure = pd.read_excel(pure_path, sheet_name="Melting Point")
    for _, row in pure.iterrows():
        if pd.notna(row["SMILES"]):
            name = str(row["Full Name"]).strip().lower()
            by_name[name] = canonical_smiles(row["SMILES"])
            sources[name] = "pure_component_literature.xlsx"
    for _, row in data.iterrows():
        names = str(row["Component Names (ordered; ; separated)"]).split(";")
        smiles = str(row["Component SMILES (ordered; ; separated)"]).split(";")
        if len(names) != 2 or len(smiles) != 2:
            continue
        for name, structure in zip(names, smiles):
            if structure.strip() and structure.strip().lower() != "nan":
                key = name.strip().lower()
                value = canonical_smiles(structure)
                if key in by_name and by_name[key] != value:
                    raise ValueError(f"Conflicting SMILES for {name!r} in the input workbooks.")
                by_name[key] = value
                sources[key] = "mixture_literature.xlsx"
    resolved = {}
    for system, frame in data.groupby("Mixture Name"):
        names = [part.strip() for part in str(
            frame["Component Names (ordered; ; separated)"].iloc[0]).split(";")]
        if len(names) != 2:
            continue
        resolved[system] = {
            "names": names,
            "smiles": [by_name.get(name.lower(), "") for name in names],
            "smiles_sources": [sources.get(name.lower(), "missing") for name in names],
        }
    return resolved


def _selected_properties(system, names, estimates, literature):
    selected = {}
    records = []
    for component, name in enumerate(names):
        lit = literature.get(name.lower(), {})
        polynomial = estimates[system][component]
        polynomial_ok = polynomial["property_estimate_status"] == "quadratic_endpoint_estimate"
        tm = lit.get("Tm", polynomial["Tm_predicted_K"] if polynomial_ok else np.nan)
        hf = lit.get("Hfus", polynomial["Hfus_predicted_J_per_mol"] if polynomial_ok else np.nan)
        tm_kind = "literature" if "Tm" in lit else ("quadratic_SLE_extrapolation" if polynomial_ok else "missing")
        hf_kind = "literature" if "Hfus" in lit else ("quadratic_SLE_extrapolation" if polynomial_ok else "missing")
        record = {
            "system": system, "component_index": component, "component_name": name,
            "Tm_K": tm, "Hfus_J_per_mol": hf,
            "Tm_source_type": tm_kind, "Hfus_source_type": hf_kind,
            "Tm_literature_source": lit.get("Tm_source", ""),
            "Hfus_literature_source": lit.get("Hfus_source", ""),
            "Tm_quadratic_K": polynomial["Tm_predicted_K"],
            "Hfus_quadratic_J_per_mol": polynomial["Hfus_predicted_J_per_mol"],
            "quadratic_status": polynomial["property_estimate_status"],
            "quadratic_branch_points": polynomial["n_branch_points"],
            "quadratic_R_squared": polynomial["quadratic_R_squared"],
        }
        records.append(record)
        selected[component] = record
    return selected, records


def prepare(pure_path=PURE_PATH):
    data = pd.read_excel(MIXTURE_PATH, sheet_name="SLE Temperature")
    data["Source Row"] = np.arange(len(data)) + 2
    systems = tuple(sorted(data["Mixture Name"].dropna().unique()))
    branches, points, assignments = _collect_liquidus_branches(data, systems)
    literature = _literature_properties_by_name(pure_path)
    estimates, estimate_table, quadratic_fits = _make_property_records(
        data, systems, branches, literature)
    structures = _resolved_smiles(data, literature, pure_path)
    selected, property_rows, eligible, observations = {}, [], [], []
    for system in systems:
        meta = structures[system]
        props, rows = _selected_properties(system, meta["names"], estimates, literature)
        selected[system] = props
        property_rows.extend(rows)
        system_assignment = assignments[assignments["mixture"].eq(system)]
        boundary = bool(system_assignment["boundary_minimum"].any())
        reasons = []
        if boundary:
            reasons.append("sampled minimum at composition boundary; solid branch unresolved")
        if not all(meta["smiles"]):
            reasons.append("missing SMILES for at least one component in source workbooks")
        if not all(np.isfinite(props[i]["Tm_K"]) and np.isfinite(props[i]["Hfus_J_per_mol"])
                   for i in (0, 1)):
            reasons.append("missing usable pure-component property for phase diagram")
        for component in (0, 1):
            for point in branches[system].get(component, []):
                if boundary or not all(meta["smiles"]):
                    continue
                prop = props[component]
                if not (np.isfinite(prop["Tm_K"]) and np.isfinite(prop["Hfus_J_per_mol"])):
                    continue
                x_i, temperature = float(point["x_i"]), float(point["T_K"])
                ln_gamma = (prop["Hfus_J_per_mol"] / R_GAS *
                            (1.0 / prop["Tm_K"] - 1.0 / temperature) - np.log(x_i))
                gamma = float(np.exp(ln_gamma))
                if not np.isfinite(gamma) or gamma <= 0:
                    continue
                observations.append({
                    "system": system, "Source Row": point["Source Row"],
                    "component_index": component,
                    "solid_name": meta["names"][component],
                    "partner_name": meta["names"][1 - component],
                    "solid_smiles": meta["smiles"][component],
                    "partner_smiles": meta["smiles"][1 - component],
                    "x_i": x_i, "x1": float(point["x1"]), "T_K": temperature,
                    "gamma": gamma, "ln_gamma": ln_gamma,
                    "Tm_source_type": prop["Tm_source_type"],
                    "Hfus_source_type": prop["Hfus_source_type"],
                    "data_role": "heldout_evaluation" if system == HOLDOUT else "training_observation",
                })
        eligible.append({
            "system": system, "n_SLE_rows": len(points[system]),
            "component_1_branch_points": len(branches[system].get(0, [])),
            "component_2_branch_points": len(branches[system].get(1, [])),
            "resolved_component_1_SMILES": meta["smiles"][0],
            "resolved_component_2_SMILES": meta["smiles"][1],
            "component_1_SMILES_source": meta["smiles_sources"][0],
            "component_2_SMILES_source": meta["smiles_sources"][1],
            "phase_eligible": not reasons,
            "exclusion_reasons": "; ".join(reasons),
        })
    observations = pd.DataFrame(observations)
    if HOLDOUT not in set(observations["system"]):
        raise ValueError("The chosen held-out system has no eligible gamma observations.")
    if any(selected[HOLDOUT][i][key] != "literature" for i in (0, 1)
           for key in ("Tm_source_type", "Hfus_source_type")):
        raise ValueError("Held-out pure properties must come from independent literature data.")
    return data, points, observations, pd.DataFrame(eligible), pd.DataFrame(property_rows), estimates, estimate_table, quadratic_fits, assignments, selected


def _endpoint_rows(observed, temperature_range):
    anchors = []
    temperatures = (np.array([float(np.mean(temperature_range))])
                    if ENDPOINT_COUNT == 1 else
                    np.linspace(*temperature_range, ENDPOINT_COUNT))
    for solid_smiles, part in observed.groupby("solid_smiles"):
        for temperature in temperatures:
            anchors.append({
                "system": "pure_endpoint_constraint",
                "component_index": -1, "solid_name": part["solid_name"].iloc[0],
                "partner_name": "absent at pure endpoint",
                "solid_smiles": solid_smiles,
                "partner_smiles": part["partner_smiles"].iloc[0],
                "x_i": 1.0, "x1": np.nan, "T_K": float(temperature),
                "gamma": 1.0, "ln_gamma": 0.0,
                "data_role": "virtual_pure_endpoint",
            })
    return pd.DataFrame(anchors)


def _select_representative_points(observed, points_per_branch):
    """Choose measured gamma targets nearest each branch's observed x midpoint."""
    selected = []
    for (system, component), branch in observed.groupby(
            ["system", "component_index"], sort=True):
        midpoint = (float(branch["x_i"].min()) + float(branch["x_i"].max())) / 2.0
        ranked = branch.assign(
            representative_midpoint_x_i=midpoint,
            distance_to_branch_midpoint=(branch["x_i"] - midpoint).abs(),
        ).sort_values(["distance_to_branch_midpoint", "Source Row"], kind="stable")
        chosen = ranked.head(points_per_branch).copy()
        chosen["representative_rank"] = np.arange(1, len(chosen) + 1)
        chosen["representative_selection"] = (
            f"{points_per_branch} point(s) nearest the observed branch-composition midpoint"
        )
        selected.append(chosen)
    if not selected:
        raise ValueError("No experimental branch points were available for representative selection.")
    return pd.concat(selected, ignore_index=True)


def _fit_shared(observed, points_per_branch, prior_mean=None, anisotropic_xt=False,
                rotate_xt=False, perpendicular_long_axis=False):
    representative_rows = _select_representative_points(observed, points_per_branch)
    descriptor_smiles = sorted(set(representative_rows["solid_smiles"]) |
                               set(representative_rows["partner_smiles"]))
    descriptors = {smiles: describe_smiles(smiles) for smiles in descriptor_smiles}
    chosen, selection = select_role_descriptors(representative_rows, descriptors)
    temperature_range = (float(representative_rows["T_K"].min()),
                         float(representative_rows["T_K"].max()))
    training = pd.concat((representative_rows,
                          _endpoint_rows(representative_rows, temperature_range)),
                         ignore_index=True)
    encoded = encode_rows(training, descriptors, chosen)
    scaler = RoleAwareScaler().fit(encoded)
    if rotate_xt:
        from encoders.rotated_sle_inputs import RotatedSLEInputs
        scaler = RotatedSLEInputs(scaler).fit(encoded[:len(representative_rows)])
    model = AbranchesSLETorch().fit(
        encoded, training["gamma"].to_numpy(float), scaler,
        max_cholesky_size=4096, prior_mean=prior_mean, anisotropic_xt=anisotropic_xt,
        perpendicular_long_axis=perpendicular_long_axis,
    )
    probe = encoded[:3]
    if not np.allclose(model.predict_mean(probe), model.predict_mean_fast(probe),
                       rtol=1e-7, atol=1e-9):
        raise RuntimeError("Cached GP posterior mean disagrees with the standard prediction path.")
    return (model, descriptors, chosen, selection, training, temperature_range,
            representative_rows)


def _fit_input_baselines(training, properties):
    """Fit per-system, per-component GPflow references using Code 11 settings."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    if str(ABRANCHES_CODE) not in sys.path:
        sys.path.insert(0, str(ABRANCHES_CODE))
    import gpflow
    import tensorflow as tf
    from lib import mlAux as abranches_ml

    data_rows = training[training["component_index"].isin((0, 1))]
    training_systems = sorted(data_rows["system"].unique())
    fitted = {"composition_temperature": {}, "composition_only": {}}
    parameters = {"composition_temperature": {}, "composition_only": {}}
    x1_ideal = np.linspace(0.0, 1.0, 101)
    for system in training_systems:
        ideal_branches = []
        for component in (0, 1):
            prop = properties[system][component]
            x_i = x1_ideal if component == 0 else 1.0 - x1_ideal
            ideal_branches.append(_sle_temperature_from_gamma(
                x_i, np.ones_like(x_i), float(prop["Tm_K"]),
                float(prop["Hfus_J_per_mol"]),
            ))
        ideal_liquidus = np.fmax(ideal_branches[0], ideal_branches[1])
        valid = np.isfinite(ideal_liquidus)
        ideal_inputs = np.column_stack((x1_ideal[valid], ideal_liquidus[valid]))
        temperature_range = (float(np.min(ideal_inputs[:, 1])),
                             float(np.max(ideal_inputs[:, 1])))
        xt_scaler = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(ideal_inputs)
        x_scaler = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(
            np.array([[0.0], [1.0]], dtype=float))

        for name, columns, scaler in (
            ("composition_temperature", ["x1", "T_K"], xt_scaler),
            ("composition_only", ["x1"], x_scaler),
        ):
            fitted[name][system] = {}
            parameters[name][system] = {"ideal_temperature_range_K": list(temperature_range)}
            for component in (0, 1):
                observed = data_rows[
                    data_rows["system"].eq(system)
                    & data_rows["component_index"].eq(component)
                ]
                observed_x = observed[columns].to_numpy(float)
                endpoint_count = 100 if name == "composition_temperature" else 1
                endpoint_x = (np.ones(endpoint_count) if component == 0
                              else np.zeros(endpoint_count))
                if name == "composition_temperature":
                    endpoint_temperatures = np.linspace(*temperature_range, endpoint_count)
                    endpoint_inputs = np.column_stack((endpoint_x, endpoint_temperatures))
                else:
                    endpoint_inputs = endpoint_x.reshape(-1, 1)
                inputs = np.vstack((endpoint_inputs, observed_x))
                targets = np.concatenate((np.ones(endpoint_count),
                                          observed["gamma"].to_numpy(float)))[:, None]
                with warnings.catch_warnings(record=True) as fit_warnings:
                    warnings.simplefilter("always")
                    model = abranches_ml.buildGP(
                        inputs, targets, X_Scaler=scaler, gpConfig=ABRANCHES_GP_CONFIG,
                    )
                original_posterior = model.posterior

                def compiled_posterior(*args, **kwargs):
                    posterior = original_posterior(*args, **kwargs)
                    posterior.predict_f = tf.function(
                        posterior.predict_f,
                        input_signature=[tf.TensorSpec(
                            shape=[None, inputs.shape[1]], dtype=tf.float64)],
                    )
                    return posterior

                model.posterior = compiled_posterior
                posterior = model.posterior()
                fitted[name][system][component] = AbranchesGPflowAdapter(
                    posterior, scaler, abranches_ml, ABRANCHES_GP_CONFIG,
                    include_temperature=(name == "composition_temperature"),
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    predicted = abranches_ml.gpPredict(
                        posterior, inputs, X_Scaler=scaler,
                        gpConfig=ABRANCHES_GP_CONFIG,
                    )[0]
                parameters[name][system][f"component_{component + 1}"] = {
                    "kernel_parameters": {
                        str(key): np.asarray(value).tolist()
                        for key, value in gpflow.utilities.parameter_dict(model.kernel).items()
                    },
                    "likelihood_variance": float(model.likelihood.variance.numpy()),
                    "training_observations": int(len(inputs)),
                    "selected_experimental_targets": int(len(observed)),
                    "virtual_pure_endpoint_targets": endpoint_count,
                    "finite_training_predictions": bool(np.isfinite(predicted).all()),
                    "input_columns": columns,
                    "optimizer_warnings": [str(item.message) for item in fit_warnings],
                }
    record = {
        "backend": f"GPflow {gpflow.__version__}",
        "source_commit": ABRANCHES_COMMIT,
        "source_files": [
            "reference/ACAL/cbb5a5f/Code/lib/mlAux.py:buildGP/gpPredict",
            "reference/ACAL/cbb5a5f/Code/11_AL_Binary_SLE_Experimental.py:GP configuration and branch setup",
        ],
        "gp_config": ABRANCHES_GP_CONFIG,
        "fit_scope": "Code 11's two independent component GPs are fit separately for each binary system in the all_systems_sparse_fit diagnostic, rather than pooled across chemical systems.",
        "pure_endpoint_rule": "For each mixture, GP(x,T) uses 100 gamma=1 virtual points per component GP at x1=1 for component 1 and x1=0 for component 2, with temperatures spanning that mixture's ideal SLE liquidus range. The GP(x) ablation uses one gamma=1 point at the same pure-composition endpoint because temperature is absent.",
        "models": parameters,
    }
    return fitted, record


class SharedBranchAdapter:
    def __init__(self, model, descriptors, chosen, solid, partner):
        self.model = model
        self.solid = descriptors[solid][chosen]
        self.partner = descriptors[partner][chosen]

    def predict(self, x):
        x = np.asarray(x, dtype=float).reshape(-1, 2)
        solid = np.tile(self.solid, (len(x), 1))
        partner = (1.0 - x[:, :1]) * self.partner[None, :]
        return self.model.predict_mean_fast(np.column_stack((x, solid, partner))), None


class AbranchesGPflowAdapter:
    """Abranches GPflow posterior using overall x1 and optionally temperature."""

    uses_overall_x1 = True

    def __init__(self, posterior, scaler, ml_aux, gp_config, include_temperature):
        self.posterior = posterior
        self.scaler = scaler
        self.ml_aux = ml_aux
        self.gp_config = gp_config
        self.include_temperature = include_temperature

    def predict(self, x):
        x = np.asarray(x, dtype=float).reshape(-1, 2)
        query = x if self.include_temperature else x[:, :1]
        predictions = []
        for start in range(0, len(query), 8192):
            gamma, _ = self.ml_aux.gpPredict(
                self.posterior, query[start:start + 8192],
                X_Scaler=self.scaler, gpConfig=self.gp_config,
            )
            predictions.append(np.asarray(gamma).reshape(-1))
        return np.concatenate(predictions), None


def _sle_temperature_from_gamma(x_i, gamma, tm, hfus):
    """Convert a predicted gamma(x,T_input) to its implied SLE temperature."""
    x_i = np.asarray(x_i, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    denominator = np.full(np.broadcast_shapes(x_i.shape, gamma.shape), np.nan)
    valid = ((x_i > 0.0) & (gamma > 0.0) & np.isfinite(x_i) & np.isfinite(gamma))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        denominator[valid] = (1.0 / tm - R_GAS / hfus *
                              np.log(x_i[valid] * gamma[valid]))
        result = np.full_like(denominator, np.nan)
        valid_denominator = valid & np.isfinite(denominator) & (denominator > 0.0)
        result[valid_denominator] = 1.0 / denominator[valid_denominator]
    return result


def _plot_activity_contours(system, mode, system_observations, raw_points, properties,
                            adapters, representative_rows, output, figure_dir):
    """Plot each solid/partner descriptor role as an ln(gamma)(x,T) contour."""
    names = [properties[system][i]["component_name"] for i in (0, 1)]
    raw = raw_points[system]
    measured_temperatures = np.asarray([point["T_K"] for point in raw], dtype=float)
    margin = max(2.0, 0.05 * float(np.ptp(measured_temperatures)))
    temperature_grid = np.linspace(
        float(measured_temperatures.min()) - margin,
        float(measured_temperatures.max()) + margin,
        CONTOUR_T_COUNT,
    )
    x1_grid = np.linspace(0.0, 1.0, CONTOUR_X_COUNT)
    x_mesh, input_t_mesh = np.meshgrid(x1_grid, temperature_grid)
    gamma_surfaces, log_gamma_surfaces = [], []
    for component in (0, 1):
        x_i_mesh = x_mesh if component == 0 else 1.0 - x_mesh
        query = np.column_stack((x_i_mesh.ravel(), input_t_mesh.ravel()))
        gamma = adapters[component].predict(query)[0].reshape(x_i_mesh.shape)
        gamma[np.isclose(x_i_mesh, 1.0)] = 1.0
        gamma[x_i_mesh <= 0.0] = np.nan
        log_gamma = np.full_like(gamma, np.nan)
        positive = np.isfinite(gamma) & (gamma > 0.0)
        log_gamma[positive] = np.log(gamma[positive])
        gamma_surfaces.append(gamma)
        log_gamma_surfaces.append(log_gamma)

    observed_gamma = system_observations["gamma"].to_numpy(float)
    observed_log_gamma = np.full_like(observed_gamma, np.nan)
    positive_observations = np.isfinite(observed_gamma) & (observed_gamma > 0.0)
    observed_log_gamma[positive_observations] = np.log(observed_gamma[positive_observations])
    finite_arrays = [surface[np.isfinite(surface)] for surface in log_gamma_surfaces
                     if np.isfinite(surface).any()]
    if np.isfinite(observed_log_gamma).any():
        finite_arrays.append(observed_log_gamma[np.isfinite(observed_log_gamma)])
    finite_surface = np.concatenate(finite_arrays)
    low, high = np.nanpercentile(finite_surface, [2.0, 98.0])
    vmin = min(float(np.nanmin(observed_log_gamma)), float(low))
    vmax = max(float(np.nanmax(observed_log_gamma)), float(high))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.nanmin(observed_log_gamma)) - 0.1, float(np.nanmax(observed_log_gamma)) + 0.1
    levels = np.linspace(vmin, vmax, 32)

    selected_keys = set(zip(
        representative_rows["Source Row"].astype(int),
        representative_rows["component_index"].astype(int),
    )) if not representative_rows.empty else set()
    fig = plt.figure(figsize=(14.0, 6.8))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.045), wspace=0.20)
    axes = [fig.add_subplot(grid[0, 0])]
    axes.append(fig.add_subplot(grid[0, 1], sharex=axes[0], sharey=axes[0]))
    colorbar_axis = fig.add_subplot(grid[0, 2])
    mappable = None
    for component, ax in enumerate(axes):
        mappable = ax.contourf(
            x_mesh, input_t_mesh, np.ma.masked_invalid(log_gamma_surfaces[component]),
            levels=levels, cmap="plasma", extend="both",
        )
        branch = system_observations[
            system_observations["component_index"].eq(component)
        ]
        if not branch.empty:
            positive_branch = branch[branch["gamma"].gt(0.0)]
            ax.scatter(positive_branch["x1"], positive_branch["T_K"],
                       c=np.log(positive_branch["gamma"]), cmap="plasma",
                       vmin=vmin, vmax=vmax, s=48, edgecolors="white", linewidths=0.7,
                       zorder=5, label="SLE-inferred experimental ln(γ)")
            selected_mask = np.asarray([
                (int(row), component) in selected_keys for row in branch["Source Row"]
            ], dtype=bool)
            selected_branch = branch.loc[
                selected_mask & branch["gamma"].gt(0.0).to_numpy()
            ]
            if not selected_branch.empty:
                ax.scatter(selected_branch["x1"], selected_branch["T_K"], marker="*",
                           s=180, facecolors="none", edgecolors="black", linewidths=1.2,
                           zorder=7, label="Representative training point(s)")
        ax.set(xlim=(0.0, 1.0), ylim=(temperature_grid[0], temperature_grid[-1]),
               xlabel=f"Mole fraction of {names[0]}, x₁",
               title=f"Solid branch: {names[component]}\nPartner descriptor: {names[1-component]}")
        ax.grid(alpha=0.16)

    axes[0].set_ylabel("Input temperature to γ GP / K")
    handles = [
        Line2D([], [], color="0.35", marker="o", linestyle="none",
               markerfacecolor="0.65",
               label="SLE-inferred experimental ln(γ); point color = ln(γ)"),
        Line2D([], [], color="black", marker="*", linestyle="none",
               markerfacecolor="none", label="Representative GP training point"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 0.015),
               ncol=2, fontsize=8)
    if mappable is not None:
        colorbar = fig.colorbar(mappable, cax=colorbar_axis)
        colorbar.set_label("Natural log of activity coefficient, ln(γ)")
    fig.suptitle(f"{system}\n{mode}: GP ln(activity coefficient) over composition and input temperature")
    fig.subplots_adjust(left=0.075, right=0.91, bottom=0.20, top=0.84, wspace=0.20)
    slug = _slug(system)
    fig.savefig(figure_dir / f"{slug}_{mode}_activity_contour.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(
        output / f"{slug}_{mode}_activity_surface.npz",
        x1_grid=x1_grid, input_temperature_grid_K=temperature_grid,
        gamma_by_component=np.asarray(gamma_surfaces),
        ln_gamma_by_component=np.asarray(log_gamma_surfaces),
        component_names=np.asarray(names),
    )


def _plot_activity_gp_x(system, mode, system_observations, baseline_models,
                        representative_rows, figure_dir):
    """Plot only the Abranches composition-only gamma fits for each component."""
    system_models = baseline_models.get("composition_only", {}).get(system)
    if not system_models:
        return

    names = [
        system_observations.loc[
            system_observations["component_index"].eq(component), "solid_name"
        ].iloc[0]
        for component in (0, 1)
    ]
    selected_keys = set(zip(
        representative_rows["Source Row"].astype(int),
        representative_rows["component_index"].astype(int),
    )) if not representative_rows.empty else set()
    temperatures = system_observations["T_K"].to_numpy(float)
    temperature_min, temperature_max = float(temperatures.min()), float(temperatures.max())
    norm = Normalize(vmin=temperature_min,
                     vmax=temperature_max if temperature_max > temperature_min
                     else temperature_min + 1.0)
    x_i_grid = np.linspace(0.0, 1.0, 301)
    fig = plt.figure(figsize=(13.0, 5.4))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.045), wspace=0.22)
    axes = [fig.add_subplot(grid[0, 0])]
    axes.append(fig.add_subplot(grid[0, 1], sharey=axes[0]))
    colorbar_axis = fig.add_subplot(grid[0, 2])
    for component, ax in enumerate(axes):
        branch = system_observations[
            system_observations["component_index"].eq(component)
        ]
        overall_x1 = x_i_grid if component == 0 else 1.0 - x_i_grid
        # The Code 11 component-2 GP uses overall x1 as its input, so convert
        # the component-specific horizontal axis back to x1 for prediction.
        query = np.column_stack((overall_x1, np.zeros_like(overall_x1)))
        gamma = system_models[component].predict(query)[0]
        ax.plot(x_i_grid, gamma, color="tab:purple", linewidth=2.2,
                linestyle=":", label="Abranches GPflow GP(x)")
        scatter = ax.scatter(
            branch["x_i"], branch["gamma"], c=branch["T_K"], cmap="viridis",
            norm=norm, s=42, edgecolors="white", linewidths=0.6,
            zorder=4, label="SLE-inferred experimental γ",
        )
        selected_mask = [
            (int(source_row), component) in selected_keys
            for source_row in branch["Source Row"]
        ]
        selected = branch.loc[selected_mask]
        if not selected.empty:
            ax.scatter(selected["x_i"], selected["gamma"], marker="*", s=155,
                       facecolors="none", edgecolors="black", linewidths=1.2,
                       zorder=6, label="Selected GP training target(s)")
        ax.scatter([1.0], [1.0], marker="D", s=55, color="tab:red",
                   edgecolors="white", linewidths=0.7, zorder=7,
                   label="Pure endpoint constraint, γ=1")
        ax.set(xlim=(0.0, 1.0), xlabel=f"Mole fraction of {names[component]}, xᵢ",
               title=f"Solid component: {names[component]}")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8, loc="best")

    axes[0].set_ylabel("Activity coefficient, γ (linear scale)")
    colorbar = fig.colorbar(scatter, cax=colorbar_axis)
    colorbar.set_label("Experimental temperature / K (not an input to GP(x))")
    fig.suptitle(
        f"{system}\n{mode}: Abranches GPflow activity fits using composition only"
    )
    fig.subplots_adjust(left=0.075, right=0.94, bottom=0.14, top=0.82, wspace=0.22)
    fig.savefig(
        figure_dir / f"{_slug(system)}_{mode}_gpx_activity.png",
        dpi=220, bbox_inches="tight",
    )
    plt.close(fig)


def _plot_phase_diagram(system, mode, system_observations, raw_points, properties,
                        adapters, baseline_models, representative_rows, output,
                        figure_dir, model_label="SMILES GP"): 
    """Plot GP-derived liquidus branches against composition in a 2D phase diagram."""
    names = [properties[system][i]["component_name"] for i in (0, 1)]
    raw = raw_points[system]
    experimental_temperature = np.asarray([point["T_K"] for point in raw], dtype=float)
    tm_values = [float(properties[system][component]["Tm_K"]) for component in (0, 1)]
    maximum_temperature = max(
        600.0, max(tm_values) + 100.0,
        float(np.nanmax(experimental_temperature)) + 50.0,
    )
    temperature_grid = np.linspace(100.0, maximum_temperature, 501)
    x1_grid = np.linspace(0.0, 1.0, CONTOUR_X_COUNT)
    def solve_liquidus_curves(branch_adapters):
        branch_curves = []
        for component in (0, 1):
            prop = properties[system][component]
            tm = float(prop["Tm_K"])
            hfus = float(prop["Hfus_J_per_mol"])
            curve = np.full(len(x1_grid), np.nan)
            pure_index = -1 if component == 0 else 0
            curve[pure_index] = tm

            interior_indices = np.arange(1, len(x1_grid) - 1)
            x_i_values = (x1_grid[interior_indices] if component == 0
                          else 1.0 - x1_grid[interior_indices])
            adapter = branch_adapters[component]
            composition_values = (x1_grid[interior_indices]
                                  if getattr(adapter, "uses_overall_x1", False)
                                  else x_i_values)
            query = np.column_stack((
                np.repeat(composition_values, len(temperature_grid)),
                np.tile(temperature_grid, len(x_i_values)),
            ))
            gamma_grid = adapter.predict(query)[0].reshape(
                len(interior_indices), len(temperature_grid))

            # Continue from the pure-component endpoint and choose the implicit
            # SLE root nearest the prior composition to follow one curve.
            branch_order = (interior_indices[::-1] if component == 0
                            else interior_indices)
            gamma_order = (gamma_grid[::-1] if component == 0 else gamma_grid)
            x_i_order = (x_i_values[::-1] if component == 0 else x_i_values)
            previous_temperature = tm
            for grid_index, x_i, gamma_temperature_curve in zip(
                    branch_order, x_i_order, gamma_order):
                positive = (np.isfinite(gamma_temperature_curve)
                            & (gamma_temperature_curve > 0.0))
                residual = np.full(len(temperature_grid), np.nan)
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    residual[positive] = (
                        np.log(x_i * gamma_temperature_curve[positive])
                        - hfus / R_GAS * (1.0 / tm - 1.0 / temperature_grid[positive])
                    )
                left_residual, right_residual = residual[:-1], residual[1:]
                brackets = np.flatnonzero(
                    np.isfinite(left_residual) & np.isfinite(right_residual)
                    & (left_residual * right_residual <= 0.0)
                )
                if not len(brackets):
                    continue
                roots = []
                for bracket in brackets:
                    t0, t1 = temperature_grid[bracket:bracket + 2]
                    r0, r1 = residual[bracket:bracket + 2]
                    if r0 == 0.0:
                        roots.append(float(t0))
                    elif r1 == 0.0:
                        roots.append(float(t1))
                    else:
                        roots.append(float(t0 - r0 * (t1 - t0) / (r1 - r0)))
                solution = min(roots, key=lambda value: abs(value - previous_temperature))
                curve[grid_index] = solution
                previous_temperature = solution
            branch_curves.append(curve)
        return branch_curves, np.fmax(branch_curves[0], branch_curves[1])

    branch_curves, stable_liquidus = solve_liquidus_curves(adapters)
    baseline_liquidus_curves = {}
    for model_name, systems_models in baseline_models.items():
        if system not in systems_models:
            continue
        _, baseline_stable = solve_liquidus_curves(systems_models[system])
        baseline_liquidus_curves[model_name] = baseline_stable
    selected_keys = set(zip(
        representative_rows["Source Row"].astype(int),
        representative_rows["component_index"].astype(int),
    )) if not representative_rows.empty else set()
    eutectic = min(raw, key=lambda point: point["T_K"])
    fig, ax = plt.subplots(figsize=(10.5, 7.0))
    colors = ("tab:blue", "tab:orange")
    markers = ("o", "s")
    for component in (0, 1):
        prop = properties[system][component]
        ax.plot(x1_grid, branch_curves[component], color=colors[component],
                linewidth=1.6, linestyle="--",
                label=f"{model_label} branch {component + 1}")
        branch = system_observations[
            system_observations["component_index"].eq(component)
        ]
        if not branch.empty:
            ax.scatter(branch["x1"], branch["T_K"], color=colors[component],
                       marker=markers[component], s=48, edgecolors="white",
                       linewidths=0.7, zorder=5,
                       label=f"Experimental solid {component + 1}")
            selected_mask = [
                (int(row), component) in selected_keys for row in branch["Source Row"]
            ]
            selected_branch = branch.loc[selected_mask]
            if not selected_branch.empty:
                ax.scatter(selected_branch["x1"], selected_branch["T_K"],
                           marker="*", s=180, facecolors="none", edgecolors="black",
                           linewidths=1.2, zorder=7,
                           label="Selected training point(s)")
        pure_x = 1.0 if component == 0 else 0.0
        ax.scatter([pure_x], [prop["Tm_K"]], marker="^", s=78,
                   facecolors="white", edgecolors=colors[component], linewidths=1.5,
                   zorder=8, label="Pure-component Tₘ")
    ax.plot(x1_grid, stable_liquidus, color="black", linewidth=2.5,
            label=f"{model_label} stable liquidus")
    for model_name, label, color, linestyle in (
        ("composition_temperature", "Abranches GPflow GP(x,T)", "tab:green", "-."),
        ("composition_only", "Abranches GPflow GP(x)", "tab:purple", ":"),
    ):
        if model_name in baseline_liquidus_curves:
            ax.plot(x1_grid, baseline_liquidus_curves[model_name], color=color,
                    linewidth=2.0, linestyle=linestyle, label=label)
    ax.scatter([eutectic["x1"]], [eutectic["T_K"]], marker="D", s=72,
               facecolors="gold", edgecolors="black", linewidths=0.8,
               zorder=9, label="Experimental minimum / eutectic")
    ax.set(xlim=(0.0, 1.0), xlabel=f"Mole fraction of {names[0]}, x₁",
           ylabel="SLE temperature / K")
    ax.grid(alpha=0.22)
    legend_handles = [
        Line2D([], [], color=colors[component], linewidth=1.6, linestyle="--",
               label=f"{model_label} branch {component + 1}")
        for component in (0, 1)
    ] + [
        Line2D([], [], color=colors[component], marker=markers[component],
               linestyle="none", markeredgecolor="white", markersize=6,
               label=f"Experimental solid {component + 1}")
        for component in (0, 1)
    ] + [
        Line2D([], [], color="black", marker="*", linestyle="none",
               markerfacecolor="none", markersize=10, label="Selected training point(s)"),
        Line2D([], [], color="0.3", marker="^", linestyle="none",
               markerfacecolor="white", markersize=7, label="Pure-component Tₘ"),
        Line2D([], [], color="black", linewidth=2.5,
               label=f"{model_label} stable liquidus"),
        Line2D([], [], color="black", marker="D", linestyle="none",
               markerfacecolor="gold", markersize=7,
               label="Experimental minimum / eutectic"),
    ]
    if "composition_temperature" in baseline_liquidus_curves:
        legend_handles.append(Line2D(
            [], [], color="tab:green", linewidth=2.0, linestyle="-.",
            label="Abranches GPflow GP(x,T)"))
    if "composition_only" in baseline_liquidus_curves:
        legend_handles.append(Line2D(
            [], [], color="tab:purple", linewidth=2.0, linestyle=":",
            label="Abranches GPflow GP(x)"))
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=4, fontsize=7.6, framealpha=0.96)
    fig.suptitle(f"{system}\n{mode}: GP-predicted SLE phase diagram")
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22, top=0.88)
    slug = _slug(system)
    fig.savefig(figure_dir / f"{slug}_{mode}_phase_diagram.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)
    phase_curve_data = {
        "x1": x1_grid,
        f"{names[0]}_solid_branch_SLE_K": branch_curves[0],
        f"{names[1]}_solid_branch_SLE_K": branch_curves[1],
        "smiles_GP_stable_liquidus_K": stable_liquidus,
    }
    for model_name, curve in baseline_liquidus_curves.items():
        phase_curve_data[f"{model_name}_stable_liquidus_K"] = curve
    pd.DataFrame(phase_curve_data).to_csv(
        output / f"{slug}_{mode}_phase_curve.csv", index=False)

    phase_predictions = []
    for point in raw:
        branch_temperatures = []
        for component in (0, 1):
            x_i = point["x1"] if component == 0 else 1.0 - point["x1"]
            gamma_value = adapters[component].predict(
                np.array([[x_i, point["T_K"]]], dtype=float)
            )[0][0]
            prop = properties[system][component]
            t_sle = float(_sle_temperature_from_gamma(
                np.array([x_i]), np.array([gamma_value]),
                float(prop["Tm_K"]), float(prop["Hfus_J_per_mol"]),
            )[0])
            branch_temperatures.append(t_sle)
        finite_branches = [value for value in branch_temperatures if np.isfinite(value)]
        predicted_liquidus = max(finite_branches) if finite_branches else np.nan
        phase_predictions.append({
            "mode": mode, "system": system,
            "Source Row": point.get("Source Row", np.nan),
            "x1": float(point["x1"]), "T_experimental_K": float(point["T_K"]),
            "component_1_SLE_from_GP_K": branch_temperatures[0],
            "component_2_SLE_from_GP_K": branch_temperatures[1],
            "predicted_stable_liquidus_K": predicted_liquidus,
            "liquidus_residual_K": predicted_liquidus - float(point["T_K"]),
        })
    return phase_predictions


def _plot_system(system, mode, observations, points, properties, models, descriptors,
                 chosen, baseline_models, representative_rows, output, figure_dir):
    system_points = observations[observations["system"].eq(system)]
    smiles = [system_points[system_points["component_index"].eq(i)]["solid_smiles"].iloc[0]
              if not system_points[system_points["component_index"].eq(i)].empty else None
              for i in (0, 1)]
    if None in smiles:
        return [], []
    adapters = {i: SharedBranchAdapter(models, descriptors, chosen, smiles[i], smiles[1-i])
                for i in (0, 1)}
    selected_keys = set(zip(
        representative_rows["Source Row"].astype(int),
        representative_rows["component_index"].astype(int),
    )) if not representative_rows.empty else set()
    predicted_rows = []
    for component in (0, 1):
        part = system_points[system_points["component_index"].eq(component)]
        if part.empty:
            continue
        query = np.column_stack((part["x_i"].to_numpy(float), part["T_K"].to_numpy(float)))
        predicted = adapters[component].predict(query)[0]
        for index, (_, row) in enumerate(part.iterrows()):
            selected = (int(row["Source Row"]), component) in selected_keys
            predicted_rows.append({
                "mode": mode, "system": system, "Source Row": row["Source Row"],
                "component_index": component, "data_role": row["data_role"],
                "selected_for_training": selected,
                "x_i": row["x_i"], "T_experimental_K": row["T_K"],
                "gamma_inferred": row["gamma"], "gamma_GP_at_measured_xT": predicted[index],
                "gamma_residual": predicted[index] - row["gamma"],
            })

    _plot_activity_contours(
        system, mode, system_points, points, properties, adapters,
        representative_rows, output, figure_dir,
    )
    _plot_activity_gp_x(
        system, mode, system_points, baseline_models, representative_rows, figure_dir,
    )
    phase_predictions = _plot_phase_diagram(
        system, mode, system_points, points, properties, adapters, baseline_models,
        representative_rows, output, figure_dir,
    )
    return predicted_rows, phase_predictions


def export_grouped_component_activity(observed, predictions, model, descriptors, chosen,
                                     output):
    """Export per-chemical grouped activity data without producing extra figures."""
    keys = ["system", "Source Row", "component_index"]
    details = observed[[
        *keys, "solid_name", "partner_name", "solid_smiles", "partner_smiles",
    ]]
    grouped_predictions = predictions[predictions["mode"].eq("all_systems_sparse_fit")].merge(
        details, on=keys, how="left", validate="one_to_one",
    )
    grouped_predictions.rename(columns={
        "T_experimental_K": "T_K", "gamma_inferred": "gamma",
    }, inplace=True)
    grouped_predictions.to_csv(output / "grouped_component_activity_points.csv", index=False)

    curve_records, summary_records = [], []
    for chemical, chemical_rows in grouped_predictions.groupby("solid_name", sort=True):
        system_groups = list(chemical_rows.groupby(["system", "component_index"], sort=True))
        if len(system_groups) < 2:
            continue

        ranges = [(float(group["T_K"].min()), float(group["T_K"].max()))
                  for _, group in system_groups]
        common_low = max(bounds[0] for bounds in ranges)
        common_high = min(bounds[1] for bounds in ranges)
        has_common_temperature = common_low <= common_high
        reference_temperature = (common_low + common_high) / 2.0 if has_common_temperature else np.nan
        for (system, component), group in system_groups:
            partner = str(group["partner_name"].iloc[0])
            summary_records.append({
                "solid_component": chemical, "mixture": system,
                "partner_component": partner, "n_inferred_gamma_points": len(group),
                "temperature_min_K": float(group["T_K"].min()),
                "temperature_max_K": float(group["T_K"].max()),
                "common_temperature_across_all_partners_K": reference_temperature,
                "matched_temperature_curves_exported": has_common_temperature,
            })

            if has_common_temperature:
                x_min = float(group["x_i"].min())
                x_curve = np.linspace(x_min, 1.0, 201)
                adapter = SharedBranchAdapter(
                    model, descriptors, chosen,
                    str(group["solid_smiles"].iloc[0]),
                    str(group["partner_smiles"].iloc[0]),
                )
                gamma_curve = adapter.predict(
                    np.column_stack((x_curve, np.full_like(x_curve, reference_temperature)))
                )[0]
                curve_records.extend({
                    "solid_component": chemical, "mixture": system,
                    "partner_component": partner,
                    "temperature_K": reference_temperature, "x_i": float(x_value),
                    "gamma_GP": float(gamma_value),
                    "curve_scope": "shared-temperature model curve from sparse representative-point fit",
                } for x_value, gamma_value in zip(x_curve, gamma_curve))

    pd.DataFrame(curve_records).to_csv(output / "grouped_component_activity_curves.csv", index=False)
    pd.DataFrame(summary_records).to_csv(output / "grouped_component_activity_summary.csv", index=False)


def plot_experimental_phase_only(data, points, eligibility, figure_dir):
    """Show raw SLE points for systems excluded from gamma fitting, with the reason."""
    excluded = eligibility[~eligibility["phase_eligible"]]
    for row in excluded.itertuples(index=False):
        system_points = points.get(row.system, [])
        if not system_points:
            continue
        first = data[data["Mixture Name"].eq(row.system)].iloc[0]
        names = [part.strip() for part in str(
            first["Component Names (ordered; ; separated)"]).split(";")]
        fig, ax = plt.subplots(figsize=(7.2, 5.0))
        temperatures = [point["T_K"] for point in system_points]
        scatter = ax.scatter([point["x1"] for point in system_points], temperatures,
                             c=temperatures, cmap="viridis", s=42,
                             edgecolors="black", linewidths=0.5,
                             label="Experimental SLE")
        colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
        colorbar.set_label("Measured SLE temperature / K")
        ax.set(xlabel=f"Mole fraction of {names[0]}", ylabel="Temperature / K",
               xlim=(0, 1), title=f"{row.system}\nExperimental points only: {row.exclusion_reasons}")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figure_dir / f"{_slug(row.system)}_experimental_phase_only.png", dpi=220)
        plt.close(fig)


def run(output_dir=None, pure_path=PURE_PATH, representative_points_per_branch=1):
    if representative_points_per_branch not in {1, 2}:
        raise ValueError("representative_points_per_branch must be 1 or 2.")
    torch.set_num_threads(1)
    (data, points, observations, eligibility, property_table, estimates,
     estimate_table, quadratic_fits, assignments, properties) = prepare(pure_path)
    now = datetime.now(ZoneInfo("America/New_York"))
    output = (Path(output_dir).resolve() if output_dir else ROOT / "data/output" /
              now.strftime("%Y%m%d") / now.strftime(
                  f"sparse_shared_identity_sle_{representative_points_per_branch}rep_%H%M%S_%f"))
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    # A rerun into an existing output directory should not leave the retired
    # filled SLE surfaces beside the replacement 2D phase diagrams.
    for stale_figure in figures.glob("*_phase_contour.png"):
        stale_figure.unlink()
    for stale_surface in output.glob("*_phase_surface.npz"):
        stale_surface.unlink()
    eligibility.to_csv(output / "system_eligibility.csv", index=False)
    property_table.to_csv(output / "selected_pure_properties.csv", index=False)
    estimate_table.to_csv(output / "quadratic_pure_property_estimates.csv", index=False)
    quadratic_fits.to_csv(output / "quadratic_liquidus_fits.csv", index=False)
    assignments.to_csv(output / "liquidus_branch_assignments.csv", index=False)
    observations.to_csv(output / "inferred_activity_coefficients.csv", index=False)

    valid_systems = set(eligibility.loc[eligibility["phase_eligible"], "system"])
    observed = observations[observations["system"].isin(valid_systems)].copy()
    train_only = observed[observed["system"].ne(HOLDOUT)].copy()
    all_data = observed.copy()
    if train_only.empty or all_data.empty:
        raise ValueError("No eligible training data were found.")
    results, phase_results, representative_selections = [], [], []
    models_record = {}
    all_systems_model_bundle = None
    for mode, source in (("heldout_evaluation", train_only),
                         ("all_systems_sparse_fit", all_data)):
        (model, descriptors, chosen, selection, training, temp_range,
         representatives) = _fit_shared(source, representative_points_per_branch)
        if mode == "all_systems_sparse_fit":
            baseline_models, baseline_record = _fit_input_baselines(training, properties)
        else:
            baseline_models = {}
            baseline_record = {
                "backend": "GPflow",
                "source_commit": ABRANCHES_COMMIT,
                "status": (
                    "Per-system Abranches GPflow references are not fit in the strict "
                    "heldout_evaluation mode because that would train on each mixture's "
                    "held-out observations. See all_systems_sparse_fit for per-system references."
                ),
            }
        representatives = representatives.copy()
        representatives["mode"] = mode
        representative_selections.append(representatives)
        if mode == "all_systems_sparse_fit":
            all_systems_model_bundle = (model, descriptors, chosen)
        models_record[mode] = {"model": model.parameters_record(), "selection": selection,
                               "selected_feature_indices": chosen.tolist(),
                               "temperature_anchor_range_K": temp_range,
                               "representative_points_per_branch": representative_points_per_branch,
                               "input_baselines": baseline_record,
                               "n_representative_gamma_targets": int(len(representatives)),
                               "n_virtual_pure_endpoint_constraints": int(
                                   len(training) - len(representatives)),
                               "representative_selection_rule": (
                                   "Within each mixture and solid-component branch, select the "
                                   "measured inferred-gamma point(s) nearest the midpoint of the "
                                   "observed composition range for that branch."
                               )}
        training.to_csv(output / f"{mode}_model_training_data.csv", index=False)
        systems_to_plot = [HOLDOUT] if mode == "heldout_evaluation" else sorted(valid_systems)
        for system in systems_to_plot:
            system_representatives = representatives[representatives["system"].eq(system)]
            gamma_rows, phase_rows = _plot_system(
                system, mode, observed, points, properties,
                model, descriptors, chosen, baseline_models,
                system_representatives, output, figures,
            )
            results.extend(gamma_rows)
            phase_results.extend(phase_rows)
    representative_table = pd.concat(representative_selections, ignore_index=True)
    representative_table.to_csv(output / "representative_point_selections.csv", index=False)
    (output / "model_parameters_and_descriptors.json").write_text(
        json.dumps(models_record, indent=2))
    prediction_table = pd.DataFrame(results)
    prediction_table.to_csv(output / "gamma_predictions_at_experimental_xT.csv", index=False)
    phase_table = pd.DataFrame(phase_results)
    phase_table.to_csv(output / "phase_equilibrium_predictions_at_experimental_xT.csv", index=False)
    if all_systems_model_bundle is None:
        raise RuntimeError("The all-systems sparse model was not fitted.")
    export_grouped_component_activity(
        observed, prediction_table, *all_systems_model_bundle, output,
    )
    plot_experimental_phase_only(data, points, eligibility, figures)
    metrics = []
    for (mode, system), frame in prediction_table.groupby(["mode", "system"]):
        selected = frame[frame["selected_for_training"]]
        unselected = frame[~frame["selected_for_training"]]
        metrics.append({"mode": mode, "system": system, "n_evaluated_gamma_points": len(frame),
                        "n_representative_training_points": int(len(selected)),
                        "RMSE_gamma": float(np.sqrt(np.mean(frame["gamma_residual"] ** 2))),
                        "RMSE_gamma_selected_points": (
                            float(np.sqrt(np.mean(selected["gamma_residual"] ** 2)))
                            if not selected.empty else np.nan),
                        "RMSE_gamma_unselected_points": (
                            float(np.sqrt(np.mean(unselected["gamma_residual"] ** 2)))
                            if not unselected.empty else np.nan),
                        "max_abs_gamma_residual": float(np.max(np.abs(frame["gamma_residual"])))})
    pd.DataFrame(metrics).to_csv(output / "gamma_fit_metrics.csv", index=False)
    phase_metrics = []
    for (mode, system), frame in phase_table.groupby(["mode", "system"]):
        residuals = frame["liquidus_residual_K"].to_numpy(float)
        valid = np.isfinite(residuals)
        chosen_count = len(representative_table[
            representative_table["mode"].eq(mode) & representative_table["system"].eq(system)
        ])
        phase_metrics.append({
            "mode": mode, "system": system, "n_experimental_SLE": int(len(frame)),
            "n_representative_training_points": int(chosen_count),
            "n_finite_predictions": int(valid.sum()),
            "RMSE_T_K": (float(np.sqrt(np.mean(residuals[valid] ** 2)))
                         if valid.any() else np.nan),
            "max_abs_T_residual_K": (float(np.max(np.abs(residuals[valid])))
                                     if valid.any() else np.nan),
            "metric_definition": (
                "At each measured (x,T_input), predict both component-specific SLE "
                "temperatures from GP gamma and compare the larger finite branch to the "
                "measured liquidus temperature."
            ),
        })
    pd.DataFrame(phase_metrics).to_csv(output / "phase_fit_metrics.csv", index=False)
    (output / "model_parameters_and_descriptors.json").write_text(json.dumps(models_record, indent=2))
    (output / "run_manifest.json").write_text(json.dumps({
        "mixture_source": str(MIXTURE_PATH.relative_to(ROOT)),
        "pure_literature_source": str(Path(pure_path).resolve().relative_to(ROOT)),
        "pure_property_aggregation": (
            "This run reads the separate averaged pure-property workbook. Distinct "
            "literature records for each chemical/property were averaged after unit "
            "conversion; exact duplicate source rows were counted once. Source-reported "
            "uncertainties were not averaged or propagated. See the workbook's Original "
            "Source Records and Aggregation Summary sheets."
        ),
        "heldout_system": HOLDOUT,
        "heldout_design": "All gamma targets from the held-out system are excluded from the heldout_evaluation GP and descriptor selection. Its pure properties are not estimated from its mixture data. The all_systems_sparse_fit includes every eligible system but still fits only the selected midpoint-nearest representative targets per branch.",
        "branch_rule": "For an interior sampled liquidus minimum, observations strictly left/right are assigned to component 2/1 solid. The minimum itself is unassigned. Boundary minima are excluded.",
        "property_rule": "Use reported literature Tm/Hfus when present; otherwise use separate degree-2 liquidus-branch extrapolations, with Tm=T(x_i=1) and Hfus=R*Tm^2/(dT/dx_i at 1). Nonphysical or underdetermined extrapolations are missing.",
        "thermodynamic_target": "gamma_i is inferred, not measured: ln(gamma_i)=Hfus_i/R*(1/Tm_i-1/T_experimental)-ln(x_i). Constant fusion enthalpy, pure-component solid, no heat-capacity correction.",
        "gp": "The chemistry-conditioned model is an exact GPyTorch GP. The GP(x,T) comparison is fit directly through the paper-era Abranches GPflow mlAux.buildGP implementation at reference commit cbb5a5f; an x-only GPflow ablation uses the same kernel, target transform, optimizer and likelihood settings with T removed.",
        "input_baselines": "In all_systems_sparse_fit, each binary mixture gets two independent Abranches GPflow models, one per solid branch, fit only to that mixture's selected representative observations. Inputs follow Code 11: both models use overall x1 and T, with pure endpoints at x1=1 and x1=0. GP(x,T) gets 100 gamma=1 endpoint rows per branch; the GP(x) ablation gets one endpoint row because T is absent. No per-system GPflow fits are made in strict heldout_evaluation, preserving the held-out targets.",
        "gp_numerics": "The chemistry-conditioned GPyTorch model uses the cached posterior-mean solve. GPflow references call the original mlAux.gpPredict posterior with its prediction input chunked to control memory.",
        "inputs": "x_i, measured T, selected descriptors of the solid component, selected descriptors of the partner times (1-x_i). Roles are assigned by solid identity rather than workbook order; at x_i=1 partner identity has zero weight.",
        "descriptor_filter": "Morgan radius-2 bits and seven RDKit scalars; training-only variance, collinearity, and mutual-information filters; no fallback descriptor.",
        "representative_points_per_branch": representative_points_per_branch,
        "representative_selection": "For each mixture/component liquidus branch, select one or two measured gamma targets nearest the midpoint of that branch's observed composition range. All other measured points remain in plots and evaluation tables but are excluded from fitting and descriptor selection.",
        "pure_anchors": "The chemistry-conditioned GPyTorch model uses one virtual gamma=1 anchor per distinct training solid chemical. The all-systems Abranches GPflow reference uses 100 virtual gamma=1 rows per component branch at that system's original Code 11 pure-composition endpoint. The exact pure gamma=1 relation is imposed analytically in the activity-coefficient contour and all phase curves use the selected pure-component melting temperature at their pure endpoint.",
        "figures": "All PNG files are directly in figures/. Each eligible mixture has a two-panel chemistry-conditioned ln(gamma) contour, one panel per component-specific solid branch and partner SMILES descriptor, plus a conventional 2D SLE phase diagram (composition x1 versus SLE temperature). The all-systems diagnostic has one two-panel Abranches GPflow GP(x) figure per eligible mixture, showing experimental gamma points and selected training targets. The GP(x,T) chemistry-conditioned surface remains available as the ln(gamma) contour. All-systems phase diagrams show per-mixture Abranches GPflow GP(x,T) and GPflow GP(x) stable-liquidus curves; these per-system reference fits are omitted from the strict held-out phase diagram to keep its targets out of fitting.",
        "activity_surface": "Contour colors and experimental point colors are natural log activity coefficient ln(gamma), transformed from positive gamma values. The pure-component boundary gamma=1 is imposed analytically at x_i=1, giving ln(gamma)=0; x_i<=0 is masked because the component is absent. NPZ files retain both gamma and ln(gamma) surfaces.",
        "phase_diagram": "For each component role and interior x_i, solve ln(x_i*gamma) = Hfus/R*(1/Tm-1/T) on a temperature grid. The chemistry GP is queried at (x_i,T); the Abranches GPflow references are queried at (x1,T) as in Code 11, separately for component-index 1 and 2. Continue each branch outward from its pure-component melting temperature by selecting the root nearest the prior composition. Each plotted model curve is the pointwise higher finite branch. Nonpositive GP gamma values are not logged and leave that branch undefined at the affected composition.",
        "excluded_system_plots": "Systems excluded from gamma fitting still receive experimental phase-point-only figures, with the exclusion reason in the title. No GP phase curve or inferred gamma is reported for them.",
        "uncertainty": "No reported measurement or polynomial-property uncertainty is propagated here. The learned GP likelihood noise is not interpreted as measurement uncertainty.",
        "limitation": "Quadratic-derived properties are in-sample and may be unstable, especially for short branches. Representative-point fits are evaluated against the unselected experimental points; system and composition holdouts remain distinct. Missing SMILES/property systems are listed in system_eligibility.csv.",
        "optimizer_status": "See model_parameters_and_descriptors.json. If the held-out optimizer fails, its predictions are diagnostic failure output rather than a validated transfer estimate.",
    }, indent=2))
    print(output)
    print("Eligible systems:", len(valid_systems),
          "training representative gamma rows:", int(len(representative_table[
              representative_table["mode"].eq("heldout_evaluation")])),
          "held-out gamma rows:", len(observed) - len(train_only))
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        help="Use an existing run directory to resume/rebuild its outputs.")
    parser.add_argument("--pure-path", type=Path, default=PURE_PATH,
                        help="Pure-component workbook to use for property inference.")
    parser.add_argument("--representative-points-per-branch", type=int, choices=(1, 2), default=1,
                        help="Measured points nearest each branch midpoint used for GP fitting.")
    args = parser.parse_args()
    run(args.output_dir, args.pure_path, args.representative_points_per_branch)
