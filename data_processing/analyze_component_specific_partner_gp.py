"""Held-out TMACl/TPrCl SLE from two independent component-specific GPs.

The TMACl GP is trained only on TMACl-solid branches in three other binary
systems. The TPrCl GP is trained only on its solid branch with urea. Both are
the same Abranches-style log-gamma GPyTorch model, with pure gamma=1 anchors.
The controlled ablation changes only TMACl's partner descriptor block.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.preprocessing import MinMaxScaler

from data_processing.calculate_activity_coefficients import R_GAS
from data_processing.run_expanded_shared_identity_sle import (
    HOLDOUT, MIXTURE_PATH, PURE_PATH, prepare,
)
from encoders.component_descriptor_selection import select_component_descriptors
from encoders.role_aware_smiles import FEATURE_NAMES, RoleAwareScaler, describe_smiles
from models.abranches_sle_torch import AbranchesSLETorch


TMA_CL = "tetramethylammonium chloride"
TPR_CL = "tetrapropylammonium chloride"
TPR_CL_SOURCE = "urea + tetrapropylammonium chloride"
TEA_CL_SYSTEM = "tetramethylammonium chloride + tetraethylammonium chloride"
VARIANTS = ("xT_only", "heavy_atoms", "bromide", "both", "filtered")
X_GRID = np.linspace(0.0, 1.0, 51)
ENDPOINT_COUNT = 100
TEMP_SCAN_COUNT = 501


def _partner_features(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid partner SMILES: {smiles!r}")
    bromide = int(any(atom.GetAtomicNum() == 35 for atom in molecule.GetAtoms()))
    chloride = int(any(atom.GetAtomicNum() == 17 for atom in molecule.GetAtoms()))
    if bromide + chloride != 1:
        raise ValueError(f"Expected a chloride or bromide partner: {smiles!r}")
    return np.asarray([describe_smiles(smiles)[1030], float(bromide)])


def _variant_features(variant, training, all_smiles):
    if variant == "xT_only":
        return {}, {"selected": [], "selection_rule": "no chemical input"}
    if variant in ("heavy_atoms", "bromide", "both"):
        indices = {"heavy_atoms": [0], "bromide": [1], "both": [0, 1]}[variant]
        names = ["Partner heavy atoms / 50", "Partner contains bromide"]
        return ({smiles: _partner_features(smiles)[indices] for smiles in all_smiles},
                {"selected": [names[i] for i in indices],
                 "selection_rule": "predeclared partner descriptor ablation"})
    full = {smiles: describe_smiles(smiles) for smiles in all_smiles}
    vectors = np.stack([full[smiles] for smiles in training.partner_smiles])
    selected, record = select_component_descriptors(
        vectors, training.gamma.to_numpy(float),
        np.ones(len(training), dtype=bool), FEATURE_NAMES,
        variance_threshold=0.01, correlation_threshold=0.99,
        mi_threshold=1e-4, mi_scope="acquired_only", max_features=8)
    if not len(selected):
        raise ValueError("No TMACl-partner descriptor passed all three filters.")
    record["selection_scope"] = (f"Only {len(training)} retained TMACl-solid observations from three training partners; "
                                  "no excluded point, held-out target, or virtual endpoint. MI ranks repeated rows and is exploratory.")
    return {smiles: full[smiles][selected] for smiles in all_smiles}, record


def _training_with_pure_anchors(observed, temperature_range, endpoint_count=ENDPOINT_COUNT):
    anchors = pd.DataFrame({
        "system": "pure_endpoint_constraint",
        "solid_name": observed.solid_name.iloc[0],
        "partner_name": "absent at pure endpoint",
        "partner_smiles": observed.partner_smiles.iloc[0],
        "x_i": 1.0,
        "T_K": np.linspace(*temperature_range, endpoint_count),
        "gamma": 1.0,
        "data_role": "virtual_pure_endpoint",
    })
    frame = observed.copy()
    frame["data_role"] = "training_observation"
    return pd.concat((frame, anchors), ignore_index=True)


def _encode(frame, feature_map, include_temperature=True):
    base = frame[["x_i", "T_K"] if include_temperature else ["x_i"]].to_numpy(float)
    if not feature_map:
        return base
    partner = np.stack([feature_map[smiles] for smiles in frame.partner_smiles])
    return np.column_stack((base, partner * (1.0 - frame["x_i"].to_numpy(float)[:, None])))


class _PartnerOnlyScaler:
    """Match the x and partner scaling of RoleAwareScaler without a T input."""

    def fit(self, values):
        self.composition = MinMaxScaler(feature_range=(-1, 1)).fit(values[:, :1])
        self.chemistry = MinMaxScaler(feature_range=(-1, 1)).fit(values[:, 1:])
        self.width = values.shape[1] - 1
        return self

    def transform(self, values):
        return np.column_stack((self.composition.transform(values[:, :1]),
                                self.chemistry.transform(values[:, 1:]) / np.sqrt(self.width)))


class _ComponentGP:
    def __init__(self, model, features, partner_smiles, include_temperature=True,
                 enforce_pure_limit=False):
        self.model = model
        self.features = features
        self.partner_smiles = partner_smiles
        self.include_temperature = include_temperature
        self.enforce_pure_limit = enforce_pure_limit

    def inputs(self, xi, temperature, partner_smiles=None):
        xi = np.asarray(xi, dtype=float).reshape(-1)
        temperature = np.broadcast_to(temperature, xi.shape).reshape(-1)
        base = (np.column_stack((xi, temperature)) if self.include_temperature
                else xi[:, None])
        if not self.features:
            return base
        if partner_smiles is None:
            partner = np.tile(self.features[self.partner_smiles], (len(xi), 1))
        else:
            partner_smiles = list(partner_smiles)
            if len(partner_smiles) != len(xi):
                raise ValueError("One partner SMILES is required for each prediction row.")
            partner = np.stack([self.features[smiles] for smiles in partner_smiles])
        return np.column_stack((base, (1.0 - xi[:, None]) * partner))

    def predict(self, query, partner_smiles=None):
        query = np.asarray(query, dtype=float).reshape(-1, 2)
        encoded = self.inputs(query[:, 0], query[:, 1], partner_smiles)
        gamma = self.model.predict_mean_fast(encoded)
        if self.enforce_pure_limit:
            pure_encoded = self.inputs(np.ones(len(query)), query[:, 1], partner_smiles)
            gamma = gamma / self.model.predict_mean_fast(pure_encoded)
        return gamma, None


def _phase_trace(models, properties):
    """Follow each solid equilibrium from its pure endpoint; expose all roots."""
    tm = [properties[i]["Tm_K"] for i in (0, 1)]
    hfus = [properties[i]["Hfus_J_per_mol"] for i in (0, 1)]
    t_grid = np.linspace(100.0, max(600.0, max(tm) + 100.0), TEMP_SCAN_COUNT)
    roots_selected = np.full((2, len(X_GRID)), np.nan)
    root_count = np.zeros((2, len(X_GRID)), dtype=int)
    roots_selected[0, -1] = tm[0]
    roots_selected[1, 0] = tm[1]
    root_count[0, -1] = root_count[1, 0] = 1
    for component in (0, 1):
        previous = tm[component]
        indices = (range(len(X_GRID) - 2, 0, -1) if component == 0
                   else range(1, len(X_GRID) - 1))
        for index in indices:
            xi = X_GRID[index] if component == 0 else 1.0 - X_GRID[index]
            gamma = np.concatenate([
                models[component].predict(np.column_stack((
                    np.full(end-start, xi), t_grid[start:end])))[0]
                for start, end in ((k, min(k+256, len(t_grid)))
                                   for k in range(0, len(t_grid), 256))])
            with np.errstate(divide="ignore", invalid="ignore"):
                residual = (np.log(xi) + np.log(gamma) - hfus[component] / R_GAS *
                            (1.0 / tm[component] - 1.0 / t_grid))
            crossing = np.flatnonzero(np.isfinite(residual[:-1]) &
                                      np.isfinite(residual[1:]) &
                                      (residual[:-1] * residual[1:] <= 0.0))
            root_count[component, index] = len(crossing)
            if not len(crossing):
                continue
            left, right = residual[crossing], residual[crossing + 1]
            roots = t_grid[crossing] - left * (t_grid[crossing + 1] - t_grid[crossing]) / (right - left)
            previous = float(roots[np.argmin(np.abs(roots - previous))])
            roots_selected[component, index] = previous
    phase = np.fmax(roots_selected[0], roots_selected[1])
    phase[0], phase[-1] = tm[1], tm[0]
    return pd.DataFrame({"x1": X_GRID, "GP_T_K": phase,
                         "TMACl_solid_root_K": roots_selected[0],
                         "TPrCl_solid_root_K": roots_selected[1],
                         "TMACl_root_count": root_count[0],
                         "TPrCl_root_count": root_count[1],
                         "temperature_scan_min_K": t_grid[0],
                         "temperature_scan_max_K": t_grid[-1]})


def run(omit_first_two_teacl=False, include_tmacl_temperature=True, scenario_label=None):
    torch.set_num_threads(1)
    (_, points, observations, eligibility, property_table, _, _, _, _, properties) = prepare()
    valid = set(eligibility.loc[eligibility.phase_eligible, "system"])
    if HOLDOUT not in valid or TPR_CL_SOURCE not in valid:
        raise ValueError("The held-out pair or the TPrCl training system is not eligible.")
    observations = observations[observations.system.isin(valid)].copy()
    heldout = observations[observations.system.eq(HOLDOUT)].copy()
    tmacl_available = observations[(observations.solid_name.eq(TMA_CL)) &
                                   (observations.system.ne(HOLDOUT))].copy()
    excluded = tmacl_available.iloc[0:0].copy()
    if omit_first_two_teacl:
        teacl = tmacl_available[tmacl_available.system.eq(TEA_CL_SYSTEM)].sort_values("Source Row")
        excluded = teacl.head(2).copy()
        if list(excluded["Source Row"].astype(int)) != [30, 31]:
            raise ValueError("The first two workbook-order TEACl/TMACl points no longer match source rows 30 and 31.")
        tmacl_train = tmacl_available[~tmacl_available["Source Row"].isin(excluded["Source Row"])].copy()
    else:
        tmacl_train = tmacl_available
    tprcl_train = observations[(observations.solid_name.eq(TPR_CL)) &
                               (observations.system.ne(HOLDOUT))]
    if len(tmacl_train) != (16 if omit_first_two_teacl else 18) or len(tprcl_train) != 4:
        raise ValueError("Unexpected component-specific training counts or source systems.")
    if set(tprcl_train.system) != {TPR_CL_SOURCE}:
        raise ValueError("TPrCl training must come only from the urea binary system.")
    if not all(properties[HOLDOUT][i][key] == "literature" for i in (0, 1)
               for key in ("Tm_source_type", "Hfus_source_type")):
        raise ValueError("Held-out phase calculation requires independent pure properties.")
    temp_range = (float(min(tmacl_train.T_K.min(), tprcl_train.T_K.min())),
                  float(max(tmacl_train.T_K.max(), tprcl_train.T_K.max(),
                            properties[HOLDOUT][0]["Tm_K"],
                            properties[HOLDOUT][1]["Tm_K"])))
    now = datetime.now(ZoneInfo("America/New_York"))
    if scenario_label is None:
        scenario_label = ("omit_TEACl_first_two_xT_SMILES" if include_tmacl_temperature
                          else "omit_TEACl_first_two_x_SMILES") if omit_first_two_teacl else "component_specific_partner_gp"
    output = ROOT / "data/output" / now.strftime("%Y%m%d") / now.strftime(
        f"{scenario_label}_%H%M%S_%f")
    figures = output / "figures"
    figures.mkdir(parents=True)
    pd.concat((tmacl_train, tprcl_train, heldout)).to_csv(
        output / "component_observations_and_heldout.csv", index=False)
    if omit_first_two_teacl:
        excluded["exclusion_reason"] = "User-directed omission of first two workbook-order TMACl-solid points in TEACl mixture (high x_i)"
        excluded.to_csv(output / "excluded_TEACl_TMACl_points.csv", index=False)
    property_table[property_table.system.eq(HOLDOUT)].to_csv(
        output / "heldout_pure_properties.csv", index=False)
    partner_smiles = heldout.loc[heldout.solid_name.eq(TMA_CL), "partner_smiles"].iloc[0]
    tmacl_partner_smiles = sorted(set(tmacl_train.partner_smiles) | {partner_smiles})
    pd.DataFrame([{"partner_smiles": smiles,
                   "partner_name": (tmacl_train.loc[tmacl_train.partner_smiles.eq(smiles), "partner_name"].iloc[0]
                                    if smiles in set(tmacl_train.partner_smiles) else TPR_CL),
                   "data_role": "heldout_partner" if smiles == partner_smiles else "training_partner",
                   "heavy_atoms_per_50": _partner_features(smiles)[0],
                   "contains_bromide": int(_partner_features(smiles)[1]),
                   "Morgan_bit_116": int(describe_smiles(smiles)[116]),
                   "Morgan_bit_780": int(describe_smiles(smiles)[780])}
                  for smiles in tmacl_partner_smiles]).to_csv(
                      output / "partner_descriptor_values.csv", index=False)

    tprcl_training = _training_with_pure_anchors(tprcl_train, temp_range)
    tprcl_input = _encode(tprcl_training, {})
    tprcl_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(tprcl_input)
    tprcl_model = AbranchesSLETorch().fit(tprcl_input,
                                          tprcl_training.gamma.to_numpy(float), tprcl_scaler,
                                          lengthscale_starts=(0.3, 3.0),
                                          fixed_white_variance=1e-10 if omit_first_two_teacl else None)
    tprcl_training.to_csv(output / "TPrCl_xT_training_data.csv", index=False)
    tprcl_adapter = _ComponentGP(tprcl_model, {}, None,
                                 enforce_pure_limit=omit_first_two_teacl)

    all_predictions, all_curves, metrics, model_records = [], [], [], {}
    variants = VARIANTS if include_tmacl_temperature else tuple(v for v in VARIANTS if v != "xT_only")
    tmacl_inputs_label = "x,T,partner descriptors" if include_tmacl_temperature else "x,partner descriptors"
    for variant in variants:
        features, selection = _variant_features(variant, tmacl_train, tmacl_partner_smiles)
        endpoint_count = ENDPOINT_COUNT if include_tmacl_temperature else 1
        training = _training_with_pure_anchors(tmacl_train, temp_range, endpoint_count)
        encoded = _encode(training, features, include_tmacl_temperature)
        scaler = (MinMaxScaler(feature_range=(-1, 1)).fit(encoded) if variant == "xT_only"
                  else RoleAwareScaler().fit(encoded) if include_tmacl_temperature
                  else _PartnerOnlyScaler().fit(encoded))
        model = AbranchesSLETorch().fit(encoded, training.gamma.to_numpy(float), scaler,
                                       lengthscale_starts=(0.3, 3.0),
                                       fixed_white_variance=1e-10 if omit_first_two_teacl else None)
        training.to_csv(output / f"TMACl_{variant}_training_data.csv", index=False)
        model_records[variant] = {"TMACl_model": model.parameters_record(),
                                  "TPrCl_model": tprcl_model.parameters_record(),
                                  "TMACl_partner_descriptors": selection,
                                  "TMACl_input_columns": (["x_i", "T_K"] if include_tmacl_temperature
                                                          else ["x_i"]) + list(selection["selected"]),
                                  "TMACl_pure_anchor_count": endpoint_count,
                                  "pure_limit_projection": omit_first_two_teacl,
                                  "pure_anchor_temperature_range_K": temp_range}
        adapters = {0: _ComponentGP(model, features, partner_smiles,
                                   include_temperature=include_tmacl_temperature,
                                   enforce_pure_limit=omit_first_two_teacl),
                    1: tprcl_adapter}

        for component, component_model, training_frame in (
                (0, adapters[0], tmacl_train), (1, adapters[1], tprcl_train)):
            for role, frame in (("training", training_frame),
                                ("excluded_diagnostic", excluded if component == 0 else excluded.iloc[0:0]),
                                ("heldout", heldout[heldout.component_index.eq(component)])):
                if frame.empty:
                    continue
                row_partners = frame.partner_smiles.tolist() if component == 0 else None
                predicted = component_model.predict(
                    frame[["x_i", "T_K"]].to_numpy(float), row_partners)[0]
                for (_, row), gamma in zip(frame.iterrows(), predicted):
                    all_predictions.append({"variant": variant, "component_index": component,
                                            "component_name": TMA_CL if component == 0 else TPR_CL,
                                            "role": role, "system": row.system,
                                            "Source Row": row["Source Row"],
                                            "x_i": row.x_i, "T_experimental_K": row.T_K,
                                            "gamma_inferred": row.gamma,
                                            "gamma_GP_at_measured_xT": float(gamma),
                                            "ln_gamma_residual": float(np.log(gamma) - row.ln_gamma)})

        curve = _phase_trace(adapters, properties[HOLDOUT])
        curve.insert(0, "variant", variant)
        all_curves.append(curve)
        curve.to_csv(output / f"heldout_phase_{variant}.csv", index=False)
        experimental = np.asarray([(p["x1"], p["T_K"]) for p in points[HOLDOUT]])
        phase_at_points = np.interp(experimental[:, 0], X_GRID, curve.GP_T_K)
        covered = np.isfinite(phase_at_points)
        metrics.append({"variant": variant,
                        "TMACl_optimizer_success": bool(model.optimization.success),
                        "TPrCl_optimizer_success": bool(tprcl_model.optimization.success),
                        "n_experimental_SLE": len(experimental),
                        "n_covered_experimental_points": int(covered.sum()),
                        "n_finite_phase_grid": int(np.isfinite(curve.GP_T_K).sum()),
                        "heldout_RMSE_T_K": (float(np.sqrt(np.mean((
                            phase_at_points[covered] - experimental[covered, 1]) ** 2)))
                            if covered.any() else np.nan),
                        "max_adjacent_phase_jump_K": float(np.nanmax(np.abs(np.diff(curve.GP_T_K)))),
                        "n_grid_points_with_multiple_TMACl_roots": int((curve.TMACl_root_count > 1).sum()),
                        "n_grid_points_with_multiple_TPrCl_roots": int((curve.TPrCl_root_count > 1).sum())})

        fig, ax = plt.subplots(figsize=(7.6, 5.6))
        ax.scatter(experimental[:, 0], experimental[:, 1], color="black", s=42,
                   label="Experimental SLE (held out)", zorder=5)
        ax.plot(X_GRID, curve.TMACl_solid_root_K, "--", color="tab:blue",
                alpha=0.55, label="TMACl-solid equilibrium")
        ax.plot(X_GRID, curve.TPrCl_solid_root_K, "--", color="tab:purple",
                alpha=0.55, label="TPrCl-solid equilibrium")
        ax.plot(X_GRID, curve.GP_T_K, color="tab:green", linewidth=2,
                label="Combined GP liquidus")
        ax.set(xlabel=f"Mole fraction of {TMA_CL}", ylabel="Temperature / K",
               title=f"{HOLDOUT}\nTMACl: {variant} ({tmacl_inputs_label}); TPrCl: x,T", xlim=(0, 1))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / f"heldout_phase_{variant}.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
        for component, ax in enumerate(axes):
            frame = heldout[heldout.component_index.eq(component)]
            predicted = adapters[component].predict(frame[["x_i", "T_K"]].to_numpy(float))[0]
            ax.scatter(frame.x_i, frame.gamma, color="black", s=38,
                       label="Inferred γ (held out)", zorder=5)
            ax.scatter(frame.x_i, predicted, facecolors="none", edgecolors="tab:blue",
                       s=80, label=("GP at measured (x,T)" if component == 1 or include_tmacl_temperature
                                    else "GP at measured x"), zorder=6)
            temperatures = ((float(frame.T_K.min()), float(frame.T_K.max()))
                            if component == 1 or include_tmacl_temperature else (float(frame.T_K.mean()),))
            for temperature in temperatures:
                x = np.linspace(0, 1, 201)
                gamma = adapters[component].predict(np.column_stack((
                    x, np.full_like(x, temperature))))[0]
                ax.plot(x, gamma, label=(f"GP at {temperature:g} K" if component == 1 or include_tmacl_temperature
                                         else "GP, independent of T"))
            ax.set(title=TMA_CL if component == 0 else TPR_CL,
                   xlabel="Solid component mole fraction, xᵢ", xlim=(0, 1.02))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7)
        axes[0].set_ylabel("Activity coefficient, γ")
        fig.suptitle(f"{HOLDOUT}\nTMACl: {variant} ({tmacl_inputs_label}); TPrCl: x,T")
        fig.tight_layout()
        fig.savefig(figures / f"heldout_activity_{variant}.png", dpi=220)
        plt.close(fig)

    prediction_table = pd.DataFrame(all_predictions)
    prediction_table.to_csv(output / "gamma_predictions_at_experimental_xT.csv", index=False)
    for variant in variants:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
        for component, ax in enumerate(axes):
            training_points = prediction_table[(prediction_table.variant.eq(variant)) &
                                               (prediction_table.component_index.eq(component)) &
                                               (prediction_table.role.eq("training"))]
            for system, frame in training_points.groupby("system"):
                partner = system.split(" + ", 1)[1] if component == 0 else "urea"
                color = ax.scatter(frame.x_i, frame.gamma_inferred, s=36,
                                   label=f"{partner}: inferred γ").get_facecolor()[0]
                ax.scatter(frame.x_i, frame.gamma_GP_at_measured_xT, s=85,
                           facecolors="none", edgecolors=[color], linewidths=1.3,
                           label=(f"{partner}: GP at (x,T)" if component == 1 or include_tmacl_temperature
                                  else f"{partner}: GP at x"))
            if component == 0 and not excluded.empty:
                ax.scatter(excluded.x_i, excluded.gamma, marker="x", color="gray",
                           s=80, linewidths=1.7, label="Excluded TEACl points", zorder=6)
            ax.set(title=TMA_CL if component == 0 else TPR_CL,
                   xlabel="Solid component mole fraction, xᵢ", xlim=(0, 1.02))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=6)
        axes[0].set_ylabel("Activity coefficient, γ")
        fig.suptitle(f"Component-specific GP training data: TMACl {variant} ({tmacl_inputs_label}); TPrCl x,T")
        fig.tight_layout()
        fig.savefig(figures / f"training_activity_{variant}.png", dpi=220)
        plt.close(fig)

        # Companion view: include held-out inferred targets and GP predictions
        # while preserving marker shape and fill to distinguish the roles.
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
        for component, ax in enumerate(axes):
            section = prediction_table[(prediction_table.variant.eq(variant)) &
                                       (prediction_table.component_index.eq(component))]
            train_points = section[section.role.eq("training")]
            heldout_points = section[section.role.eq("heldout")]
            for system, frame in train_points.groupby("system"):
                partner = system.split(" + ", 1)[1] if component == 0 else "urea"
                color = ax.scatter(frame.x_i, frame.gamma_inferred, s=36,
                                   label=f"{partner}: training γ").get_facecolor()[0]
                ax.scatter(frame.x_i, frame.gamma_GP_at_measured_xT, s=85,
                           facecolors="none", edgecolors=[color], linewidths=1.3,
                           label=f"{partner}: training GP")
            if not heldout_points.empty:
                ax.scatter(heldout_points.x_i, heldout_points.gamma_inferred,
                           marker="^", color="black", s=48,
                           label="Held-out inferred γ", zorder=6)
                ax.scatter(heldout_points.x_i,
                           heldout_points.gamma_GP_at_measured_xT,
                           marker="^", facecolors="none", edgecolors="red",
                           linewidths=1.5, s=100, label="Held-out GP", zorder=7)
            if component == 0 and not excluded.empty:
                ax.scatter(excluded.x_i, excluded.gamma, marker="x", color="gray",
                           s=80, linewidths=1.7, label="Excluded TEACl points", zorder=6)
            ax.set(title=TMA_CL if component == 0 else TPR_CL,
                   xlabel="Solid component mole fraction, xᵢ", xlim=(0, 1.02))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=6)
        axes[0].set_ylabel("Activity coefficient, γ")
        fig.suptitle(f"Component-specific GP: training and held-out data; "
                     f"TMACl {variant} ({tmacl_inputs_label}); TPrCl x,T")
        fig.tight_layout()
        fig.savefig(figures / f"training_activity_with_heldout_{variant}.png", dpi=220)
        plt.close(fig)
    metrics_table = pd.DataFrame(metrics)
    for (variant, component, role), frame in prediction_table.groupby(
            ["variant", "component_index", "role"]):
        mask = metrics_table.variant.eq(variant)
        label = "TMACl" if component == 0 else "TPrCl"
        metrics_table.loc[mask, f"{label}_{role}_RMSE_ln_gamma"] = float(np.sqrt(
            np.mean(frame.ln_gamma_residual.to_numpy(float) ** 2)))
    metrics_table.to_csv(output / "heldout_metrics.csv", index=False)
    combined = pd.concat(all_curves, ignore_index=True)
    combined.to_csv(output / "heldout_phase_curves.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.scatter(experimental[:, 0], experimental[:, 1], color="black", s=42,
               label="Experimental SLE (held out)", zorder=5)
    for variant in variants:
        section = combined[combined.variant.eq(variant)]
        ax.plot(section.x1, section.GP_T_K, label=variant.replace("_", " "))
    ax.set(xlabel=f"Mole fraction of {TMA_CL}", ylabel="Temperature / K",
           title=f"{HOLDOUT}\nTMACl {tmacl_inputs_label}; TPrCl x,T", xlim=(0, 1))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "heldout_phase_variant_comparison.png", dpi=220)
    plt.close(fig)

    (output / "model_parameters_and_descriptors.json").write_text(json.dumps(model_records, indent=2))
    (output / "run_manifest.json").write_text(json.dumps({
        "mixture_source": str(MIXTURE_PATH.relative_to(ROOT)),
        "pure_literature_source": str(PURE_PATH.relative_to(ROOT)),
        "heldout_system": HOLDOUT,
        "model_rule": ("Two independent Abranches-style GPyTorch log-gamma GPs, each trained only on the assigned solid component's other eligible SLE branches. "
                       f"TMACl receives {'x_i,T' if include_tmacl_temperature else 'x_i'} and optional descriptors of its partner; TPrCl receives x_i,T only."),
        "controlled_comparison": "The TPrCl GP, its training data, pure properties, anchor temperatures, and phase solver are identical across variants. Only the TMACl partner descriptor representation changes.",
        "scenario": scenario_label,
        "TMACl_temperature_input_included": include_tmacl_temperature,
        "excluded_TEACl_TMACl_source_rows": excluded["Source Row"].astype(int).tolist(),
        "excluded_point_rule": "The first two workbook-order TMACl-solid TEACl points (source rows 30 and 31, high x_i) are excluded from model fitting and descriptor selection, retained as diagnostic observations and marked in training plots.",
        "optimizer": "Each Abranches-style GP uses three L-BFGS-B starts for its RQ length scale (1.0, 0.3, 3.0); the best converged marginal-likelihood solution is retained, with failures flagged.",
        "latent_white_variance": ("Fixed to 1e-10 for both component GPs in the user-directed omission scenarios so the no-T pure anchor is not weakened by an independently learned latent white term. The Gaussian likelihood variance remains learned."
                                  if omit_first_two_teacl else "Learned as in the original baseline."),
        "pure_limit_projection": ("For both component GPs, predicted ln(gamma_i) is the GP posterior log-mean at (x_i,T) minus its posterior log-mean at (x_i=1,T), using the same partner input. This exact boundary-conditioned GP prediction ensures gamma_i=1 at pure composition despite learned observation noise."
                                  if omit_first_two_teacl else "No posterior boundary projection; only virtual pure anchors."),
        "training_systems": {"TMACl": sorted(tmacl_train.system.unique().tolist()),
                             "TPrCl": sorted(tprcl_train.system.unique().tolist())},
        "heldout_rule": "No held-out SLE target enters GP fitting, descriptor filtering, or anchor temperature selection. Held-out pure Tm and Hfus come from literature rows.",
        "anchors": (f"TPrCl has {ENDPOINT_COUNT} virtual gamma=1 points at x_i=1. TMACl has "
                    f"{ENDPOINT_COUNT if include_tmacl_temperature else 1}; without T input, temperature-spaced pure anchors are identical and are represented once. Partner descriptors are multiplied by 1-x_i."),
        "thermodynamics": "Inferred gamma assumes simple pure-component solids and constant fusion enthalpy, with no heat-capacity correction. The component GPs are independent and do not enforce Gibbs-Duhem consistency.",
        "phase_solver": f"Each solid branch is followed from its pure Tm through roots found on a {TEMP_SCAN_COUNT}-point temperature grid; the liquidus is the upper envelope. Root counts, missing roots, and finite search bounds are saved; no curve smoothing or root clipping is applied.",
        "uncertainty": "Pure-property and measurement uncertainty is not propagated. Learned likelihood noise is not interpreted as measurement uncertainty.",
    }, indent=2))
    print(output)
    print(metrics_table.to_string(index=False))


if __name__ == "__main__":
    run()
