"""Descriptor ablation for TMACl + tetraalkylammonium halide SLE systems.

Every fit uses the same excess-Gibbs GP and a single varying-partner input.
Each of the four systems is held out in turn. A fold with SLE-extrapolated
held-out pure properties is retained as a diagnostic and flagged accordingly.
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

from data_processing.diagnose_excess_gibbs_sle import _analytic_phase
from data_processing.run_expanded_shared_identity_sle import (
    MIXTURE_PATH, PURE_PATH, X_GRID, _slug, prepare,
)
from encoders.component_descriptor_selection import select_component_descriptors
from encoders.role_aware_smiles import FEATURE_NAMES, describe_smiles
from models.excess_gibbs_sle_torch import ExcessGibbsSLEGP, rk_basis


FIXED = "tetramethylammonium chloride"
PARTNERS = (
    "tetraethylammonium bromide",
    "tetraethylammonium chloride",
    "tetrapropylammonium bromide",
    "tetrapropylammonium chloride",
)
SYSTEMS = tuple(f"{FIXED} + {partner}" for partner in PARTNERS)
VARIANTS = ("heavy_atoms", "bromide", "both", "filtered")


def _partner_features(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid partner SMILES: {smiles}")
    bromide = int(any(atom.GetAtomicNum() == 35 for atom in molecule.GetAtoms()))
    chloride = int(any(atom.GetAtomicNum() == 17 for atom in molecule.GetAtoms()))
    if bromide + chloride != 1:
        raise ValueError(f"Expected one chloride or bromide: {smiles}")
    return np.asarray([describe_smiles(smiles)[1030], float(bromide)])


def _features(variant, train, system_to_smiles, raw_descriptors):
    if variant != "filtered":
        indices = {"heavy_atoms": [0], "bromide": [1], "both": [0, 1]}[variant]
        values = {system: _partner_features(smiles)[indices]
                  for system, smiles in system_to_smiles.items()}
        names = ["Partner heavy atoms / 50", "Partner contains bromide"]
        return values, {"selected": [names[i] for i in indices],
                        "selection_rule": "predeclared chemical descriptor ablation"}

    vectors = np.stack([raw_descriptors[system_to_smiles[system]]
                        for system in train.system])
    selected, selection = select_component_descriptors(
        vectors, train.gamma.to_numpy(float),
        np.ones(len(train), dtype=bool), FEATURE_NAMES,
        variance_threshold=0.01, correlation_threshold=0.99,
        mi_threshold=1e-4, mi_scope="acquired_only", max_features=8)
    if not len(selected):
        raise ValueError("No varying-partner descriptor passed all three training-only filters.")
    selection["caveat"] = (
        "MI uses repeated SLE targets for only three distinct training partners; "
        "its ranking is exploratory and must not be read as chemical-level evidence.")
    values = {system: raw_descriptors[smiles][selected]
              for system, smiles in system_to_smiles.items()}
    return values, selection


class _FixedPartnerBranch:
    def __init__(self, model, partner_features, component):
        self.model = model
        self.features = np.asarray(partner_features, dtype=float)
        self.component = component

    def ln_gamma(self, xi, temperature):
        xi = np.asarray(xi, dtype=float).reshape(-1)
        temperature = np.broadcast_to(temperature, xi.shape).reshape(-1)
        x1 = xi if self.component == 0 else 1.0 - xi
        basis = rk_basis(x1, np.full(len(x1), self.component))
        features = np.tile(self.features, (len(xi), 1))
        return self.model.predict_ln_gamma(basis, temperature, features)

    def predict(self, query):
        query = np.asarray(query, dtype=float).reshape(-1, 2)
        return np.exp(self.ln_gamma(query[:, 0], query[:, 1])), None


def _independent_properties(props):
    return all(props[i][key] == "literature" for i in (0, 1)
               for key in ("Tm_source_type", "Hfus_source_type"))


def run():
    torch.set_num_threads(1)
    (_, points, observations, eligibility, property_table, _, _, _, _, properties) = prepare()
    eligible = set(eligibility.loc[eligibility.phase_eligible, "system"])
    if not set(SYSTEMS).issubset(eligible):
        raise ValueError(f"Missing eligible TMACl partner systems: {sorted(set(SYSTEMS) - eligible)}")
    observations = observations[observations.system.isin(SYSTEMS)].copy()
    system_to_smiles = {}
    for system in SYSTEMS:
        part = observations[(observations.system.eq(system)) &
                            (observations.component_index.eq(1))]
        if part.empty:
            raise ValueError(f"No partner-solid observations: {system}")
        system_to_smiles[system] = part.solid_smiles.iloc[0]
    raw_descriptors = {smiles: describe_smiles(smiles)
                       for smiles in set(system_to_smiles.values())}

    now = datetime.now(ZoneInfo("America/New_York"))
    output = ROOT / "data/output" / now.strftime("%Y%m%d") / now.strftime(
        "fixed_tmacl_partner_descriptor_ablation_%H%M%S_%f")
    figures = output / "figures"
    figures.mkdir(parents=True)
    property_table[property_table.system.isin(SYSTEMS)].to_csv(
        output / "selected_pure_properties.csv", index=False)
    observations.to_csv(output / "inferred_activity_coefficients.csv", index=False)
    pd.DataFrame([{"system": system, "partner_name": PARTNERS[index],
                   "partner_smiles": system_to_smiles[system],
                   "partner_heavy_atoms_per_50": _partner_features(system_to_smiles[system])[0],
                   "partner_is_bromide": int(_partner_features(system_to_smiles[system])[1]),
                   "Morgan_bit_780": int(raw_descriptors[system_to_smiles[system]][780]),
                   "Morgan_bit_116": int(raw_descriptors[system_to_smiles[system]][116]),
                   "n_inferred_gamma": int(observations.system.eq(system).sum()),
                   "independent_heldout_pure_properties": _independent_properties(properties[system])}
                  for index, system in enumerate(SYSTEMS)]).to_csv(
                      output / "family_data_contract.csv", index=False)

    results, predictions, curve_rows, records = [], [], [], {}
    for heldout in SYSTEMS:
        train = observations[observations.system.ne(heldout)]
        evaluation = observations[observations.system.eq(heldout)]
        records[heldout] = {}
        for variant in VARIANTS:
            features, selection = _features(variant, train, system_to_smiles,
                                            raw_descriptors)
            train_basis = rk_basis(train.x1.to_numpy(float),
                                   train.component_index.to_numpy(int))
            train_features = np.stack([features[s] for s in train.system])
            model = ExcessGibbsSLEGP().fit(train_basis, train.T_K.to_numpy(float),
                                           train_features, train.ln_gamma.to_numpy(float),
                                           lengthscale_starts=(0.3, 3.0))
            records[heldout][variant] = {"model": model.record(),
                                         "feature_selection": selection}

            for role, frame in (("training", train), ("heldout", evaluation)):
                basis = rk_basis(frame.x1.to_numpy(float),
                                 frame.component_index.to_numpy(int))
                descriptor_values = np.stack([features[s] for s in frame.system])
                fitted = model.predict_ln_gamma(basis, frame.T_K.to_numpy(float),
                                                descriptor_values)
                for (_, row), ln_prediction in zip(frame.iterrows(), fitted):
                    predictions.append({"heldout_system": heldout, "variant": variant,
                                        "data_role": role, "system": row.system,
                                        "Source Row": row["Source Row"],
                                        "component_index": row.component_index,
                                        "x_i": row.x_i, "T_experimental_K": row.T_K,
                                        "gamma_inferred": row.gamma,
                                        "gamma_GP_at_measured_xT": float(np.exp(ln_prediction)),
                                        "ln_gamma_residual": float(ln_prediction - row.ln_gamma)})

            branches = {i: _FixedPartnerBranch(model, features[heldout], i)
                        for i in (0, 1)}
            phase, roots = _analytic_phase(X_GRID, properties[heldout], branches)
            curve_rows.extend({"heldout_system": heldout, "variant": variant,
                               "x1": float(x), "GP_T_K": float(t),
                               "solid_1_root_K": float(r1),
                               "solid_2_root_K": float(r2)}
                              for x, t, r1, r2 in zip(X_GRID, phase, roots[0], roots[1]))
            experimental = np.asarray([(p["x1"], p["T_K"]) for p in points[heldout]])
            finite = np.isfinite(phase)
            # Keep undefined segments undefined; interpolating over removed
            # NaNs would invent a phase curve across a missing equilibrium.
            phase_at_experiment = np.interp(experimental[:, 0], X_GRID, phase)
            covered = np.isfinite(phase_at_experiment)
            results.append({"heldout_system": heldout, "variant": variant,
                            "independent_heldout_pure_properties": _independent_properties(properties[heldout]),
                            "optimizer_success": bool(model.optimization.success),
                            "training_n": len(train), "heldout_n": len(evaluation),
                            "n_experimental_SLE": len(experimental),
                            "heldout_RMSE_T_K": (float(np.sqrt(np.mean(
                                (phase_at_experiment[covered] - experimental[covered, 1]) ** 2)))
                                if covered.any() else np.nan),
                            "n_covered_experimental_points": int(covered.sum()),
                            "all_experimental_points_covered": bool(covered.all()),
                            "n_finite_phase_grid": int(finite.sum()),
                            "full_composition_phase_defined": bool(finite.all()),
                            "max_adjacent_phase_jump_K": float(np.nanmax(np.abs(np.diff(phase))))})

    prediction_table = pd.DataFrame(predictions)
    prediction_table.to_csv(output / "gamma_predictions_at_measured_xT.csv", index=False)
    result_table = pd.DataFrame(results)
    for (heldout, variant), frame in prediction_table.groupby(["heldout_system", "variant"]):
        for role in ("training", "heldout"):
            data = frame[frame.data_role.eq(role)]
            mask = result_table.heldout_system.eq(heldout) & result_table.variant.eq(variant)
            result_table.loc[mask, f"{role}_RMSE_ln_gamma"] = float(np.sqrt(
                np.mean(data.ln_gamma_residual.to_numpy(float) ** 2)))
    result_table.to_csv(output / "descriptor_ablation_metrics.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(output / "heldout_phase_curves.csv", index=False)

    # An all-data fit answers a different question from chemical-system
    # transfer: can the chosen partner representation describe the four
    # observed systems when each is actually present in training?
    all_data_records, all_data_gamma, all_data_curves, all_data_metrics = {}, [], [], []
    for variant in VARIANTS:
        features, selection = _features(variant, observations, system_to_smiles,
                                        raw_descriptors)
        basis = rk_basis(observations.x1.to_numpy(float),
                         observations.component_index.to_numpy(int))
        descriptors = np.stack([features[s] for s in observations.system])
        model = ExcessGibbsSLEGP().fit(basis, observations.T_K.to_numpy(float),
                                       descriptors, observations.ln_gamma.to_numpy(float),
                                       lengthscale_starts=(0.3, 3.0))
        all_data_records[variant] = {"model": model.record(),
                                     "feature_selection": selection}
        fitted = model.predict_ln_gamma(basis, observations.T_K.to_numpy(float), descriptors)
        for (_, row), ln_prediction in zip(observations.iterrows(), fitted):
            all_data_gamma.append({"variant": variant, "system": row.system,
                                   "Source Row": row["Source Row"],
                                   "component_index": row.component_index,
                                   "x_i": row.x_i, "T_experimental_K": row.T_K,
                                   "gamma_inferred": row.gamma,
                                   "gamma_GP_at_measured_xT": float(np.exp(ln_prediction)),
                                   "ln_gamma_residual": float(ln_prediction - row.ln_gamma)})
        for system in SYSTEMS:
            branches = {i: _FixedPartnerBranch(model, features[system], i)
                        for i in (0, 1)}
            phase, roots = _analytic_phase(X_GRID, properties[system], branches)
            all_data_curves.extend({"system": system, "variant": variant,
                                    "x1": float(x), "GP_T_K": float(t),
                                    "solid_1_root_K": float(r1),
                                    "solid_2_root_K": float(r2)}
                                   for x, t, r1, r2 in zip(X_GRID, phase, roots[0], roots[1]))
            experimental = np.asarray([(p["x1"], p["T_K"]) for p in points[system]])
            finite = np.isfinite(phase)
            predicted = np.interp(experimental[:, 0], X_GRID, phase)
            covered = np.isfinite(predicted)
            all_data_metrics.append({"system": system, "variant": variant,
                                     "optimizer_success": bool(model.optimization.success),
                                     "n_finite_phase_grid": int(finite.sum()),
                                     "full_composition_phase_defined": bool(finite.all()),
                                     "n_experimental_SLE": len(experimental),
                                     "n_covered_experimental_points": int(covered.sum()),
                                     "all_experimental_points_covered": bool(covered.all()),
                                     "in_sample_RMSE_T_K": (float(np.sqrt(np.mean(
                                         (predicted[covered] - experimental[covered, 1]) ** 2)))
                                         if covered.any() else np.nan),
                                     "max_adjacent_phase_jump_K": float(np.nanmax(np.abs(np.diff(phase))))})
    all_data_gamma = pd.DataFrame(all_data_gamma)
    all_data_gamma.to_csv(output / "all_data_gamma_predictions_at_measured_xT.csv", index=False)
    all_data_curves = pd.DataFrame(all_data_curves)
    all_data_curves.to_csv(output / "all_data_phase_curves.csv", index=False)
    all_data_metrics = pd.DataFrame(all_data_metrics)
    for (system, variant), frame in all_data_gamma.groupby(["system", "variant"]):
        mask = all_data_metrics.system.eq(system) & all_data_metrics.variant.eq(variant)
        all_data_metrics.loc[mask, "in_sample_RMSE_ln_gamma"] = float(np.sqrt(
            np.mean(frame.ln_gamma_residual.to_numpy(float) ** 2)))
    all_data_metrics.to_csv(output / "all_data_fit_metrics.csv", index=False)

    for system in SYSTEMS:
        system_curves = pd.DataFrame(curve_rows)
        experimental = np.asarray([(p["x1"], p["T_K"]) for p in points[system]])
        fig, ax = plt.subplots(figsize=(7.6, 5.6))
        ax.scatter(experimental[:, 0], experimental[:, 1], color="black", s=40,
                   label="Experimental SLE (held out)", zorder=5)
        for variant in VARIANTS:
            curve = system_curves[(system_curves.heldout_system.eq(system)) &
                                  (system_curves.variant.eq(variant))]
            ax.plot(curve.x1, curve.GP_T_K, label=variant.replace("_", " "))
        ax.set(xlabel=f"Mole fraction of {FIXED}", ylabel="Liquidus temperature / K",
               title=system, xlim=(0, 1))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / f"{_slug(system)}_heldout_phase_comparison.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
        for component, ax in enumerate(axes):
            section = observations[(observations.system.eq(system)) &
                                   (observations.component_index.eq(component))]
            ax.scatter(section.x_i, section.gamma, color="black", s=38,
                       label="Inferred γ (held out)", zorder=5)
            for variant in VARIANTS:
                fitted = prediction_table[(prediction_table.heldout_system.eq(system)) &
                                          (prediction_table.variant.eq(variant)) &
                                          (prediction_table.data_role.eq("heldout")) &
                                          (prediction_table.component_index.eq(component))]
                ax.scatter(fitted.x_i, fitted.gamma_GP_at_measured_xT, s=42,
                           facecolors="none", label=variant.replace("_", " "))
            ax.set(title=FIXED if component == 0 else system.split(" + ", 1)[1],
                   xlabel="Solid component mole fraction, xᵢ", xlim=(0, 1.02))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7)
        axes[0].set_ylabel("Activity coefficient, γ")
        fig.suptitle(f"{system}\nPredictions at measured (x,T), system held out")
        fig.tight_layout()
        fig.savefig(figures / f"{_slug(system)}_heldout_activity_comparison.png", dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.6, 5.6))
        ax.scatter(experimental[:, 0], experimental[:, 1], color="black", s=40,
                   label="Experimental SLE (training)", zorder=5)
        for variant in VARIANTS:
            curve = all_data_curves[(all_data_curves.system.eq(system)) &
                                    (all_data_curves.variant.eq(variant))]
            ax.plot(curve.x1, curve.GP_T_K, label=variant.replace("_", " "))
        ax.set(xlabel=f"Mole fraction of {FIXED}", ylabel="Liquidus temperature / K",
               title=system, xlim=(0, 1))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / f"{_slug(system)}_all_data_phase_comparison.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
        for component, ax in enumerate(axes):
            section = observations[(observations.system.eq(system)) &
                                   (observations.component_index.eq(component))]
            ax.scatter(section.x_i, section.gamma, color="black", s=38,
                       label="Inferred γ (training)", zorder=5)
            for variant in VARIANTS:
                fitted = all_data_gamma[(all_data_gamma.system.eq(system)) &
                                        (all_data_gamma.variant.eq(variant)) &
                                        (all_data_gamma.component_index.eq(component))]
                ax.scatter(fitted.x_i, fitted.gamma_GP_at_measured_xT, s=42,
                           facecolors="none", label=variant.replace("_", " "))
            ax.set(title=FIXED if component == 0 else system.split(" + ", 1)[1],
                   xlabel="Solid component mole fraction, xᵢ", xlim=(0, 1.02))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7)
        axes[0].set_ylabel("Activity coefficient, γ")
        fig.suptitle(f"{system}\nPredictions at measured (x,T), all systems in training")
        fig.tight_layout()
        fig.savefig(figures / f"{_slug(system)}_all_data_activity_comparison.png", dpi=220)
        plt.close(fig)

    (output / "model_parameters_and_descriptors.json").write_text(json.dumps(records, indent=2))
    (output / "all_data_model_parameters_and_descriptors.json").write_text(
        json.dumps(all_data_records, indent=2))
    (output / "run_manifest.json").write_text(json.dumps({
        "source_workbooks": [str(MIXTURE_PATH.relative_to(ROOT)), str(PURE_PATH.relative_to(ROOT))],
        "fixed_component": FIXED,
        "variable_component": "one of four tetraalkylammonium chloride/bromide salts",
        "heldout_design": "Leave one chemical system out; descriptor selection and GP training use only the other three systems. Each partner appears in exactly one eligible system.",
        "all_data_design": "A separate four-system in-sample fit for every descriptor variant shows representation capacity; its metrics are not chemical-system generalization scores.",
        "model": "The same binary excess-Gibbs GP, SLE assumptions, pure properties, and analytic phase solver as diagnose_excess_gibbs_sle.py; chemistry kernel input is only the varying partner descriptor.",
        "optimizer": "Each GP uses three L-BFGS-B lengthscale starts (1.0, 0.3, 3.0) and retains the best converged marginal-likelihood solution; failures remain flagged.",
        "descriptor_variants": list(VARIANTS),
        "filtered_descriptor_caveat": "Training-only MI is computed from repeated SLE rows for three distinct partner chemicals; feature rankings are exploratory and not independent chemical-level evidence.",
        "property_caveat": "The tetraethylammonium bromide pure properties are quadratic estimates from its own SLE branch. That fold's held-out phase score is diagnostic, not independent system validation.",
        "uncertainty": "No measurement or pure-property uncertainty is propagated; optimizer failures are retained in metrics and model records.",
    }, indent=2))
    print(output)
    print(result_table.to_string(index=False))
    print("All-data fit metrics:")
    print(all_data_metrics.to_string(index=False))


if __name__ == "__main__":
    run()
