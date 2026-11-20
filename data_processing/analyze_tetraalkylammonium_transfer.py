"""Cross-system SLE activity-coefficient transfer analysis for tetraalkylammonium salts.

The TMACl/TEACl system is held out as a chemical system. Three experimental
points are acquired with the Abranches Code 11 ideal-first, maximum relative
posterior-uncertainty rule. The remaining measured points are evaluation only.
All other usable TMACl/tetraalkylammonium-halide systems train pooled,
independent component-position GPs, with and without component descriptors.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from data_processing.calculate_activity_coefficients import calculate_activity_coefficients
from encoders.component_descriptor_selection import select_component_descriptors
from models.abranches_sle_torch import AbranchesSLETorch
from models.component_descriptor_gp import ComponentDescriptorGP


PURE = ROOT / "data/input/pure_component_literature.xlsx"
MIXTURE = ROOT / "data/input/mixture_literature.xlsx"
TRAIN_SYSTEMS = [
    "tetramethylammonium chloride + tetrabutylammonium chloride",
    "tetramethylammonium chloride + tetrapropylammonium bromide",
    "tetramethylammonium chloride + tetrapropylammonium chloride",
]
HOLDOUT = "tetramethylammonium chloride + tetraethylammonium chloride"
UNPROCESSABLE = "tetramethylammonium chloride + tetraethylammonium bromide"
N_AL_POINTS = 3

DESCRIPTOR_NAMES = (
    [f"Morgan radius-2 bit {i}" for i in range(1024)]
    + ["Exact molecular weight / 500", "TPSA / 200", "H-bond donors / 10",
       "H-bond acceptors / 10", "Rotatable bonds / 20", "Formal charge / 2",
       "Heavy atoms / 50"]
)


def _descriptor(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    fp = AllChem.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True).GetFingerprint(mol)
    bits = np.zeros(1024, dtype=float)
    DataStructs.ConvertToNumpyArray(fp, bits)
    scalar = np.asarray([
        Descriptors.ExactMolWt(mol) / 500.0,
        Descriptors.TPSA(mol) / 200.0,
        rdMolDescriptors.CalcNumHBD(mol) / 10.0,
        rdMolDescriptors.CalcNumHBA(mol) / 10.0,
        rdMolDescriptors.CalcNumRotatableBonds(mol) / 20.0,
        Chem.GetFormalCharge(mol) / 2.0,
        Descriptors.HeavyAtomCount(mol) / 50.0,
    ])
    return np.r_[bits, scalar]


def _pure_property_lookup(path):
    melting = pd.read_excel(path, sheet_name="Melting Point").set_index("SMILES")
    fusion = pd.read_excel(path, sheet_name="Enthalpy of Fusion").set_index("SMILES")
    result = {}
    for smiles in set(melting.index) & set(fusion.index):
        if pd.isna(smiles) or not str(smiles).strip():
            continue
        tm, hf = melting.loc[smiles], fusion.loc[smiles]
        if pd.notna(tm["Value"]) and pd.notna(hf["Value"]):
            tm_value = float(tm["Value"])
            hf_value = float(hf["Value"])
            if str(tm["Value Unit"]).lower() in ("degc", "°c", "c"):
                tm_value += 273.15
            if str(hf["Value Unit"]).lower().replace(" ", "") in ("kj/mol", "kjmol-1"):
                hf_value *= 1000
            result[str(smiles).strip()] = (tm_value, hf_value)
    return result


def _sampled_eutectic_x(frame):
    points = frame.sort_values("x1")
    return float(points.iloc[int(np.argmin(points.T_K.to_numpy()))].x1)


def _fit_baseline(rows, endpoint_chemicals, temperature_range):
    models = []
    endpoints = np.linspace(*temperature_range, 100)
    for component in (0, 1):
        x_parts = []
        y_parts = []
        for name in endpoint_chemicals[component]:
            xi = 1.0
            x_parts.append(np.column_stack((np.full(100, xi), endpoints)))
            y_parts.append(np.ones(100))
        part = rows[rows["Solid Component Index (zero-based)"].eq(component)]
        if len(part):
            xi = part["Solid Component Mole Fraction"].to_numpy(float)
            x_parts.append(np.column_stack((xi, part["Temperature [K]"].to_numpy(float))))
            y_parts.append(part.gamma.to_numpy(float))
        x = np.vstack(x_parts)
        y = np.concatenate(y_parts)
        model = AbranchesSLETorch().fit(x, y, _scaler)
        models.append(model)
    return models


def _fit_holdout_al_and_select(experiment, pure, scaler, thermo, count):
    props = []
    for name, smiles in zip(experiment["Component Names (ordered; ; separated)"].iloc[0].split(";"),
                            experiment["Component SMILES (ordered; ; separated)"].iloc[0].split(";")):
        tm, hf = pure[smiles]
        props.append([name, tm, hf, 0.0, 0.0])
    ideal = thermo.compute_Tx_SLE_Ideal_Binary(props[0], props[1], x1_range=np.linspace(0, 1, 101))
    eutectic = int(np.argmin(ideal[:, 1]))
    index = int((len(ideal) - eutectic) / 2) if ideal[eutectic, 0] < 0.5 else int(eutectic / 2)
    selected = []
    available = experiment[(experiment.x1 > 0) & (experiment.x1 < 1)].copy().reset_index(drop=True)

    for iteration in range(count):
        if iteration == 0:
            target_x = float(ideal[index, 0])
        else:
            seen = pd.DataFrame(selected)
            selected_rows = experiment[experiment["Source Row"].isin(seen["Source Row"])]
            names = experiment["Component Names (ordered; ; separated)"].iloc[0].split(";")
            endpoint_chemicals = [[names[0]], [names[1]]]
            models = _fit_baseline(selected_rows, endpoint_chemicals,
                                   (float(ideal[:, 1].min()), float(ideal[:, 1].max())))
            def g1(x, t): return float(models[0].predict([[x, t]])[0][0])
            def g2(x, t): return float(models[1].predict([[1.0 - x, t]])[0][0])
            sle, _ = thermo.compute_Tx_SLE_Binary([g1, g2], props[0], props[1], x1_range=np.linspace(0, 1, 101))
            eut = int(np.argmin(sle[:, 1]))
            branch_curves = (sle[eut:, :], sle[:eut, :])
            acquis = []
            for component, curve in enumerate(branch_curves):
                x_query = curve[:, 0] if component == 0 else 1.0 - curve[:, 0]
                means, stds = models[component].predict(np.column_stack((x_query, curve[:, 1])))
                acquis.append((stds / np.maximum(means, 1e-12), curve))
            # First ensure both solid branches are represented; after that use
            # the same maximum relative posterior standard deviation criterion.
            acquired_indices = [int(x["Solid Component Index (zero-based)"]) for x in selected]
            if 0 not in acquired_indices:
                target_x = float(branch_curves[0][len(branch_curves[0]) // 2, 0])
            elif 1 not in acquired_indices:
                target_x = float(branch_curves[1][len(branch_curves[1]) // 2, 0])
            else:
                component = int(np.argmax([float(a[0].max()) for a in acquis]))
                curve = acquis[component][1]
                q = int(np.argmax(acquis[component][0]))
                target_x = float(curve[q, 0])
        remaining = available[~available["Source Row"].isin([r["Source Row"] for r in selected])]
        idx = int(np.argmin(np.abs(remaining.x1.to_numpy(float) - target_x)))
        record = remaining.iloc[idx].to_dict()
        record["acquisition_order"] = iteration + 1
        record["query_composition_x1"] = target_x
        selected.append(record)
    return pd.DataFrame(selected), ideal


def _training_rows(literature, included_systems, al_rows):
    rows = literature[literature["Mixture Name"].isin(included_systems)].copy()
    return pd.concat((rows, al_rows), ignore_index=True)


def _add_endpoints(training, pure, smiles_by_name, temp_range):
    records = []
    for component in (0, 1):
        names = sorted(training.loc[training["Solid Component Index (zero-based)"].eq(component),
                                   "Solid Component Name"].dropna().unique())
        for name in names:
            smiles = smiles_by_name[name]
            if smiles not in pure:
                continue
            tm, hf = pure[smiles]
            for t in np.linspace(*temp_range, 100):
                records.append({"Solid Component Index (zero-based)": component,
                                "Solid Component Name": name,
                                "Component SMILES": smiles,
                                "Solid Component Mole Fraction": 1.0,
                                "Temperature [K]": t, "gamma": 1.0,
                                "data_role": "virtual_pure_endpoint"})
    observed = training.copy()
    observed["Component SMILES"] = observed["Component SMILES (ordered; ; separated)"].str.split(";").str[0]
    observed.loc[observed["Solid Component Index (zero-based)"].eq(1), "Component SMILES"] = (
        observed.loc[observed["Solid Component Index (zero-based)"].eq(1),
                     "Component SMILES (ordered; ; separated)"].str.split(";").str[1])
    observed["data_role"] = "inferred_gamma_observation"
    return pd.concat((observed, pd.DataFrame(records)), ignore_index=True, sort=False)


def _fit_models(all_training, feature_selection, smiles_descriptors, scaler):
    baseline, descriptor_models, selection_records = {}, {}, {}
    for component in (0, 1):
        frame = all_training[all_training["Solid Component Index (zero-based)"].eq(component)]
        x = np.column_stack((frame["Solid Component Mole Fraction"].to_numpy(float),
                             frame["Temperature [K]"].to_numpy(float)))
        y = frame.gamma.to_numpy(float)
        # The x,T GP has no identity input. Identical virtual gamma=1 points
        # from different mixture records are duplicate constraints, not new
        # independent measurements. Deduplicate them for this baseline only;
        # descriptor GPs below retain one endpoint set per chemical.
        virtual = frame[frame.data_role.eq("virtual_pure_endpoint")].drop_duplicates(
            subset=["Solid Component Mole Fraction", "Temperature [K]", "gamma"])
        measured = frame[~frame.data_role.eq("virtual_pure_endpoint")]
        baseline_frame = pd.concat((measured, virtual), ignore_index=True)
        x_baseline = np.column_stack((baseline_frame["Solid Component Mole Fraction"].to_numpy(float),
                                      baseline_frame["Temperature [K]"].to_numpy(float)))
        baseline[component] = AbranchesSLETorch().fit(x_baseline, baseline_frame.gamma.to_numpy(float), scaler)
        if not feature_selection:
            continue
        desc = np.vstack([smiles_descriptors[s] for s in frame["Component SMILES"]])
        observed = frame.data_role.eq("inferred_gamma_observation").to_numpy()
        try:
            indices, record = select_component_descriptors(
                desc, y, observed, DESCRIPTOR_NAMES, variance_threshold=0.01,
                correlation_threshold=0.99, mi_threshold=1e-4,
                mi_scope="all_training", max_features=30)
        except ValueError as exc:
            indices, record = np.asarray([], dtype=int), {"selection_error": str(exc), "selected": []}
        selection_records[component] = {"indices": indices.tolist(), **record}
        if len(indices):
            descriptor_models[component] = ComponentDescriptorGP().fit(x, desc[:, indices], y)
    return baseline, descriptor_models, selection_records


def run():
    global _scaler
    torch.set_num_threads(1)
    from sklearn.preprocessing import MinMaxScaler
    now = datetime.now(ZoneInfo("America/New_York"))
    output = ROOT / "data/output" / now.strftime("%Y%m%d") / now.strftime("tetraalkylammonium_transfer_%H%M%S_%f")
    output.mkdir(parents=True)
    derived = output / "literature_activity_coefficients.csv"
    calculate_activity_coefficients(PURE, MIXTURE, derived)
    literature = pd.read_csv(derived)
    processable = literature[literature["Processing Status"].eq("calculated_inferred_gamma")].copy()
    system_names = set(processable["Mixture Name"])
    usable_train = [name for name in TRAIN_SYSTEMS if name in system_names]
    if HOLDOUT not in system_names:
        raise ValueError(f"Held-out mixture {HOLDOUT!r} did not produce inferred activity coefficients.")

    hold = processable[processable["Mixture Name"].eq(HOLDOUT)].copy()
    hold["x1"] = hold["Composition (ordered mole fractions; ; separated)"].str.split(";").str[0].astype(float)
    hold["T_K"] = hold["Temperature [K]"]
    # Scale all GPs to the same pooled input range, fixed from the available
    # design envelope and independent of held-out response values.
    temperatures = processable["Temperature [K]"].to_numpy(float)
    _scaler = MinMaxScaler(feature_range=(-1, 1)).fit(np.array([[0.0, temperatures.min()], [1.0, temperatures.max()]]))
    sys.path.insert(0, str(ROOT / "reference/ACAL/cbb5a5f/Code"))
    from lib import thermoAux as thermo
    acquired, ideal = _fit_holdout_al_and_select(hold, _pure_property_lookup(PURE), _scaler, thermo, N_AL_POINTS)

    included = usable_train + [HOLDOUT]
    training = _training_rows(processable, usable_train, acquired)
    # Exclude every non-acquired holdout response from fitting and filtering.
    training["data_role"] = "inferred_gamma_observation"
    smiles_by_name = {}
    for _, row in processable.iterrows():
        names = str(row["Component Names (ordered; ; separated)"]).split(";")
        smiles = str(row["Component SMILES (ordered; ; separated)"]).split(";")
        for name, smi in zip(names, smiles):
            smiles_by_name[name] = smi
    pure = _pure_property_lookup(PURE)
    t_range = (float(processable["Temperature [K]"].min()), float(processable["Temperature [K]"].max()))
    fit_data = _add_endpoints(training, pure, smiles_by_name, t_range)
    descriptors = {s: _descriptor(s) for s in set(smiles_by_name.values()) if s and s != "nan"}
    baseline, descriptor_models, selections = _fit_models(fit_data, True, descriptors, _scaler)

    acquired.to_csv(output / "heldout_active_learning_points.csv", index=False)
    hold[~hold["Source Row"].isin(acquired["Source Row"])].to_csv(output / "heldout_evaluation_points.csv", index=False)
    fit_data.to_csv(output / "model_training_data_with_endpoint_constraints.csv", index=False)
    (output / "component_descriptor_selection.json").write_text(json.dumps(selections, indent=2))
    (output / "model_parameters.json").write_text(json.dumps({
        "baseline_xT": {f"component_{i+1}": m.parameters_record() for i, m in baseline.items()},
        "descriptor_xT_smiles": {f"component_{i+1}": m.parameters_record() for i, m in descriptor_models.items()},
    }, indent=2))

    predicted_rows = []
    evaluation = hold[~hold["Source Row"].isin(acquired["Source Row"])].copy()
    for _, row in evaluation.iterrows():
        component = int(row["Solid Component Index (zero-based)"])
        xi = float(row["Solid Component Mole Fraction"])
        temp = float(row["Temperature [K]"])
        smiles = str(row["Component SMILES (ordered; ; separated)"]).split(";")[component]
        x = np.array([[xi, temp]])
        pred, std = baseline[component].predict(x)
        desc_pred, desc_std = (np.nan, np.nan)
        if component in descriptor_models:
            idx = selections[component]["indices"]
            desc_pred, desc_std = descriptor_models[component].predict(x, descriptors[smiles][idx].reshape(1, -1))
            desc_pred, desc_std = float(desc_pred[0]), float(desc_std[0])
        predicted_rows.append({"Mixture Name": row["Mixture Name"], "Source Row": row["Source Row"],
                               "component": component + 1, "chemical": row["Solid Component Name"],
                               "x_i": xi, "T_K": temp, "gamma_observed": float(row.gamma),
                               "ln_gamma_observed": float(row.ln_gamma),
                               "gamma_predicted_xT": float(pred[0]), "gamma_std_xT": float(std[0]),
                               "gamma_predicted_xT_descriptor": desc_pred,
                               "gamma_std_xT_descriptor": desc_std})
    pred_frame = pd.DataFrame(predicted_rows)
    pred_frame.to_csv(output / "heldout_predictions.csv", index=False)
    metrics = []
    for model_name, col in (("xT", "gamma_predicted_xT"), ("xT_plus_component_descriptor", "gamma_predicted_xT_descriptor")):
        for component, frame in pred_frame.groupby("component"):
            frame = frame.dropna(subset=[col])
            if not len(frame):
                continue
            residual = np.log(frame[col].to_numpy(float)) - frame.ln_gamma_observed.to_numpy(float)
            metrics.append({"model": model_name, "component": component, "n_heldout_points": len(frame),
                            "RMSE_ln_gamma": float(np.sqrt(np.mean(residual ** 2))),
                            "RMSE_gamma": float(np.sqrt(np.mean((frame[col] - frame.gamma_observed) ** 2)))})
    pd.DataFrame(metrics).to_csv(output / "heldout_metrics.csv", index=False)

    curve_rows = []
    names = hold["Component Names (ordered; ; separated)"].iloc[0].split(";")
    smiles_pair = hold["Component SMILES (ordered; ; separated)"].iloc[0].split(";")
    props = []
    for name, smi in zip(names, smiles_pair):
        tm, hf = pure[smi]
        props.append([name, tm, hf, 0.0, 0.0])
    xgrid = np.linspace(0, 1, 101)
    def make_gamma(component, use_descriptors):
        def gamma(x1, temperature):
            xi = x1 if component == 0 else 1.0 - x1
            model = descriptor_models.get(component) if use_descriptors else None
            if model is None:
                return float(baseline[component].predict([[xi, temperature]])[0][0])
            idx = selections[component]["indices"]
            return float(model.predict([[xi, temperature]], descriptors[smiles_pair[component]][idx].reshape(1, -1))[0][0])
        return gamma
    sle_base, _ = thermo.compute_Tx_SLE_Binary([make_gamma(0, False), make_gamma(1, False)], props[0], props[1], x1_range=xgrid)
    sle_desc, _ = thermo.compute_Tx_SLE_Binary([make_gamma(0, True), make_gamma(1, True)], props[0], props[1], x1_range=xgrid)
    ideal_df = pd.DataFrame({"x1": ideal[:, 0], "ideal_T_K": ideal[:, 1]})
    ideal_df.to_csv(output / "heldout_ideal_phase_diagram.csv", index=False)
    curves = pd.DataFrame({"x1": xgrid, "baseline_xT_T_K": sle_base[:, 1], "descriptor_xT_T_K": sle_desc[:, 1]})
    curves.to_csv(output / "heldout_phase_diagram_curves.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(hold.x1, hold.T_K, c="black", s=26, label="All literature SLE points")
    ax.scatter(acquired.x1, acquired.T_K, facecolors="none", edgecolors="tab:green", s=85, label="Three AL points used")
    ax.plot(ideal_df.x1, ideal_df.ideal_T_K, color="0.55", linestyle=":", label="Ideal SLE")
    ax.plot(curves.x1, curves.baseline_xT_T_K, color="tab:blue", label="Pooled GPyTorch [x,T]")
    ax.plot(curves.x1, curves.descriptor_xT_T_K, color="tab:purple", linestyle="--", label="Pooled descriptor GPyTorch")
    ax.set(xlabel=f"Mole fraction of {names[0]}", ylabel="Liquidus temperature / K", xlim=(0, 1),
           title="Held-out TMACl / TEACl")
    ax.grid(alpha=0.2); ax.legend(); fig.tight_layout()
    fig.savefig(output / "heldout_phase_diagram.png", dpi=220); plt.close(fig)

    # Training-system diagrams use the same pooled models and endpoint
    # constraints as the held-out comparison. All available experimental SLE
    # temperatures are shown, including an unassigned eutectic point that was
    # excluded from gamma-target fitting.
    training_output = output / "training_systems"
    training_output.mkdir()
    for system in usable_train:
        system_data = literature[literature["Mixture Name"].eq(system)].copy()
        system_data["x1"] = system_data["Composition (ordered mole fractions; ; separated)"].str.split(";").str[0].astype(float)
        system_data["T_K"] = system_data["Value"].astype(float)
        names_sys = system_data["Component Names (ordered; ; separated)"].iloc[0].split(";")
        smiles_sys = system_data["Component SMILES (ordered; ; separated)"].iloc[0].split(";")
        props_sys = []
        for name, smi in zip(names_sys, smiles_sys):
            tm, hf = pure[smi]
            props_sys.append([name, tm, hf, 0.0, 0.0])

        def system_gamma(component, use_descriptors):
            def gamma(x1, temperature):
                xi = x1 if component == 0 else 1.0 - x1
                model = descriptor_models.get(component) if use_descriptors else None
                if model is None:
                    return float(baseline[component].predict([[xi, temperature]])[0][0])
                idx = selections[component]["indices"]
                desc = descriptors[smiles_sys[component]][idx].reshape(1, -1)
                return float(model.predict([[xi, temperature]], desc)[0][0])
            return gamma

        sle_train_base, _ = thermo.compute_Tx_SLE_Binary(
            [system_gamma(0, False), system_gamma(1, False)], props_sys[0], props_sys[1], x1_range=xgrid)
        sle_train_desc, _ = thermo.compute_Tx_SLE_Binary(
            [system_gamma(0, True), system_gamma(1, True)], props_sys[0], props_sys[1], x1_range=xgrid)
        key = {
            "tetramethylammonium chloride + tetrabutylammonium chloride": "TMACl_TBACl",
            "tetramethylammonium chloride + tetrapropylammonium bromide": "TMACl_TPrBr",
            "tetramethylammonium chloride + tetrapropylammonium chloride": "TMACl_TPrCl",
        }.get(system, system.replace(" ", "_"))
        folder = training_output / key
        folder.mkdir()
        train_curves = pd.DataFrame({"x1": xgrid,
                                     "baseline_xT_T_K": sle_train_base[:, 1],
                                     "descriptor_xT_T_K": sle_train_desc[:, 1]})
        train_curves.to_csv(folder / "phase_diagram_curves.csv", index=False)
        system_data.to_csv(folder / "experimental_points.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(system_data.x1, system_data.T_K, c="black", s=28, label="Literature SLE points")
        unassigned = system_data[system_data["Processing Status"].eq("eutectic_point_unassigned")]
        if len(unassigned):
            ax.scatter(unassigned.x1, unassigned.T_K, marker="D", facecolors="none",
                       edgecolors="tab:orange", s=90, label="Eutectic point; no gamma target")
        ideal_sys = thermo.compute_Tx_SLE_Ideal_Binary(props_sys[0], props_sys[1], x1_range=xgrid)
        ax.plot(ideal_sys[:, 0], ideal_sys[:, 1], color="0.55", linestyle=":", label="Ideal SLE")
        ax.plot(xgrid, sle_train_base[:, 1], color="tab:blue", label="Pooled GPyTorch [x,T]")
        ax.plot(xgrid, sle_train_desc[:, 1], color="tab:purple", linestyle="--",
                label="Pooled descriptor GPyTorch")
        ax.set(xlabel=f"Mole fraction of {names_sys[0]}", ylabel="Liquidus temperature / K",
               xlim=(0, 1), title=" / ".join(names_sys))
        ax.grid(alpha=0.2); ax.legend(); fig.tight_layout()
        fig.savefig(folder / "phase_diagram.png", dpi=220)
        fig.savefig(folder / "phase_diagram.pdf")
        plt.close(fig)

    excluded = literature[literature["Mixture Name"].isin([UNPROCESSABLE])]
    excluded.to_csv(output / "excluded_mixture_rows.csv", index=False)
    eligibility_rows = []
    ta_pairs = sorted(set(literature["Mixture Name"].dropna()) & (set(TRAIN_SYSTEMS) | {HOLDOUT, UNPROCESSABLE}))
    for mixture in ta_pairs:
        group = literature[literature["Mixture Name"].eq(mixture)]
        statuses = group["Processing Status"].value_counts().to_dict()
        if mixture == HOLDOUT:
            role = "heldout; three AL points used, remaining points evaluated"
        elif mixture in usable_train:
            role = "training system"
        else:
            role = "excluded from GP fitting"
        if statuses.get("missing_component_smiles", 0):
            reason = "Missing component SMILES in mixture workbook; corresponding pure properties also unavailable."
        elif statuses.get("unresolved_eutectic_branch", 0):
            reason = "Sampled minimum lies at a composition boundary; solid-branch assignment is unresolved."
        elif statuses.get("calculated_inferred_gamma", 0):
            reason = "Pure properties present; inferred activity-coefficient targets available."
        else:
            reason = "No rows produced inferred activity coefficients."
        eligibility_rows.append({"Mixture Name": mixture, "Role": role,
                                 "source_rows": len(group),
                                 "inferred_gamma_rows": statuses.get("calculated_inferred_gamma", 0),
                                 "eutectic_point_unassigned_rows": statuses.get("eutectic_point_unassigned", 0),
                                 "unresolved_branch_rows": statuses.get("unresolved_eutectic_branch", 0),
                                 "missing_smiles_rows": statuses.get("missing_component_smiles", 0),
                                 "reason": reason})
    pd.DataFrame(eligibility_rows).to_csv(output / "mixture_eligibility.csv", index=False)
    (output / "run_manifest.json").write_text(json.dumps({
        "training_systems": usable_train, "heldout_system": HOLDOUT,
        "heldout_AL_point_count": len(acquired), "heldout_evaluation_point_count": len(evaluation),
        "excluded_system": UNPROCESSABLE,
        "excluded_reason": "No second-component SMILES in mixture workbook, so no matching pure-property lookup or descriptor can be established.",
        "other_nontraining_systems": [name for name in TRAIN_SYSTEMS if name not in usable_train],
        "other_nontraining_reason": "No inferred gamma rows were available because the sampled eutectic minimum is at the composition boundary, leaving the solid branch unresolved.",
        "selection_method": "Abranches Code 11 ideal first point, then maximum relative posterior standard deviation on the current predicted SLE; three points total.",
        "target": "ln(activity coefficient) inferred from literature SLE using sampled eutectic branch assignment and constant fusion enthalpy.",
        "gp_inputs": "component mole fraction and temperature; descriptor model adds only that component's own RDKit Morgan radius-2 1024-bit fingerprint and seven scalar descriptors.",
        "filtering": "Variance threshold 0.01; absolute-correlation threshold 0.99; mutual information threshold 1e-4; no fallback descriptor.",
        "input_data": {"pure_properties": str(PURE.relative_to(ROOT)), "mixture_data": str(MIXTURE.relative_to(ROOT))},
        "notes": "Pure-property and mixture Value Source cells are blank in supplied workbooks. The derived gamma targets are inferred, not measured. No uncertainty-weighted GP likelihood is applied. The TMACl/TBACl system is not included in fitting because the sampled minimum is at the edge of its measured composition range; assigning a solid branch would require an unsupported assumption.",
    }, indent=2))
    print(output)
    print(pd.DataFrame(metrics).to_string(index=False))
    print("AL points:")
    print(acquired[["acquisition_order", "x1", "T_K", "Solid Component Name"]].to_string(index=False))
    print("Descriptors:")
    print(json.dumps({str(k + 1): len(v.get("selected", [])) for k, v in selections.items()}))


if __name__ == "__main__":
    run()
