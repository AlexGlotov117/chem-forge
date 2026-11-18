"""Fit ActivityCoefficientGP to the derived literature SLE observations."""

from datetime import datetime
from pathlib import Path
import json

import numpy as np
import pandas as pd

from data_processing.calculate_activity_coefficients import calculate_activity_coefficients
from models.activityCoefficientGP import (
    ActivityCoefficientGP,
    IndependentActivityCoefficientGP,
)


def run_activity_coefficient_gp(pure_path, mixture_path, output_root,
                                num_epochs=1000, learning_rate=0.01,
                                held_out_mixtures=None,
                                endpoint_temperatures=5,
                                independent_tasks=False):
    run_time = datetime.now().astimezone()
    run_dir = Path(output_root) / run_time.strftime("%Y%m%d") / run_time.strftime("run_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    derived_path = run_dir / "literature_activity_coefficients.csv"
    calculate_activity_coefficients(pure_path, mixture_path, derived_path)

    data = pd.read_csv(derived_path)
    usable = data[data["Processing Status"] == "calculated_inferred_gamma"].copy()
    if usable.empty:
        raise ValueError(
            "No activity coefficients could be calculated. Check pure properties, units, and SLE rows."
        )

    if held_out_mixtures is None:
        held_out_mixtures = [
            "potassium chloride + lithium chloride",
            "tetramethylammonium chloride + tetrabutylammonium chloride",
        ]
    available_mixtures = set(usable["Mixture Name"])
    missing_holdouts = set(held_out_mixtures) - available_mixtures
    if missing_holdouts:
        raise ValueError(f"Requested holdout mixtures not available: {sorted(missing_holdouts)}")
    usable["Evaluation Split"] = np.where(
        usable["Mixture Name"].isin(held_out_mixtures), "held_out_system", "training"
    )
    train = usable[usable["Evaluation Split"] == "training"].copy()
    if train.empty:
        raise ValueError("No training mixtures remain after assigning held-out systems.")

    def prepare(frame):
        smiles = [str(value).split(";") for value in frame["Component SMILES (ordered; ; separated)"]]
        compositions = np.asarray([
        [float(value) for value in str(row).split(";")]
            for row in frame["Composition (ordered mole fractions; ; separated)"]
        ])
        temperatures = frame["Temperature [K]"].to_numpy(dtype=float)
        targets = np.full((len(frame), 2), np.nan)
        for row_index, (_, row) in enumerate(frame.iterrows()):
            targets[row_index, int(row["Solid Component Index (zero-based)"])] = float(row["gamma"])
        return smiles, compositions, temperatures, targets

    train_smiles, train_compositions, train_temperatures, train_targets = prepare(train)
    all_smiles, all_compositions, all_temperatures, _ = prepare(usable)

    # Pure-component endpoint constraints: gamma_i = 1 at x_i = 1 for
    # multiple temperatures, generated only for training chemical systems.
    anchor_smiles, anchor_compositions, anchor_temperatures, anchor_targets = [], [], [], []
    anchor_records = []
    for mixture_name, group in train.groupby("Mixture Name"):
        ordered_smiles = str(group.iloc[0]["Component SMILES (ordered; ; separated)"]).split(";")
        temperatures_for_system = group["Temperature [K]"].to_numpy(dtype=float)
        temperature_grid = np.linspace(
            float(temperatures_for_system.min()),
            float(temperatures_for_system.max()),
            max(2, int(endpoint_temperatures)),
        )
        for component_index in range(2):
            for temperature in temperature_grid:
                composition = np.zeros(2, dtype=float)
                composition[component_index] = 1.0
                target = np.full(2, np.nan)
                target[component_index] = 1.0
                anchor_smiles.append(ordered_smiles)
                anchor_compositions.append(composition)
                anchor_temperatures.append(temperature)
                anchor_targets.append(target)
                anchor_records.append({
                    "Mixture Name": mixture_name,
                    "Component SMILES (ordered; ; separated)": ";".join(ordered_smiles),
                    "Composition (ordered mole fractions; ; separated)": ";".join(map(str, composition)),
                    "Temperature [K]": temperature,
                    "Gamma anchor component index": component_index,
                    "gamma": 1.0,
                    "Data Type": "pure_component_endpoint_constraint",
                })

    if anchor_smiles:
        train_smiles.extend(anchor_smiles)
        train_compositions = np.vstack((train_compositions, np.asarray(anchor_compositions)))
        train_temperatures = np.concatenate((train_temperatures, np.asarray(anchor_temperatures)))
        train_targets = np.vstack((train_targets, np.asarray(anchor_targets)))

    training_records = train.copy()
    training_records["Data Type"] = "literature_SLE_inferred"
    anchor_frame = pd.DataFrame(anchor_records)
    training_records = pd.concat([training_records, anchor_frame], ignore_index=True, sort=False)

    model_class = IndependentActivityCoefficientGP if independent_tasks else ActivityCoefficientGP
    model = model_class(num_epochs=num_epochs, learning_rate=learning_rate)
    model.fit(train_smiles, train_compositions, train_temperatures, train_targets)
    gamma_mean, gamma_variance = model.predict(all_smiles, all_compositions, all_temperatures)

    predictions = usable.copy().reset_index(drop=True)
    for index in range(2):
        predictions[f"Predicted gamma component {index + 1}"] = gamma_mean[:, index]
        predictions[f"Predicted gamma variance component {index + 1}"] = gamma_variance[:, index]
    predictions.to_csv(run_dir / "gp_predictions.csv", index=False)
    training_records.to_csv(run_dir / "gp_training_data.csv", index=False)
    metric_rows = []
    for split_name, split_frame in predictions.groupby("Evaluation Split"):
        for component_index in range(2):
            observed = split_frame[
                split_frame["Solid Component Index (zero-based)"] == component_index
            ]
            if observed.empty:
                continue
            residual = (
                observed[f"Predicted gamma component {component_index + 1}"]
                - observed["gamma"]
            ).to_numpy(dtype=float)
            metric_rows.append({
                "Evaluation Split": split_name,
                "Mixture Name": "ALL" if split_name == "training" else "ALL_HELD_OUT",
                "Component Index (zero-based)": component_index,
                "N": len(residual),
                "MAE gamma": float(np.mean(np.abs(residual))),
                "RMSE gamma": float(np.sqrt(np.mean(residual ** 2))),
            })
            for mixture_name, group in observed.groupby("Mixture Name"):
                residual = (
                    group[f"Predicted gamma component {component_index + 1}"]
                    - group["gamma"]
                ).to_numpy(dtype=float)
                metric_rows.append({
                    "Evaluation Split": split_name,
                    "Mixture Name": mixture_name,
                    "Component Index (zero-based)": component_index,
                    "N": len(residual),
                    "MAE gamma": float(np.mean(np.abs(residual))),
                    "RMSE gamma": float(np.sqrt(np.mean(residual ** 2))),
                })
    pd.DataFrame(metric_rows).to_csv(run_dir / "holdout_metrics.csv", index=False)
    (run_dir / "run_config.json").write_text(json.dumps({
        "model": "IndependentActivityCoefficientGP" if independent_tasks else "ActivityCoefficientGP",
        "task_covariance": "independent single-task GPs" if independent_tasks else "correlated multi-task GP",
        "target": "ln(gamma), inferred from literature SLE",
        "temperature_unit": "K",
        "composition_basis": "mole fraction",
        "component_order": "ordered component columns in mixture_literature.xlsx",
        "branch_assignment_rule": "component with larger mole fraction; ties assigned to component 1",
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "training_rows": len(train),
        "endpoint_anchor_rows": len(anchor_records),
        "endpoint_temperatures_per_component_per_training_mixture": max(2, int(endpoint_temperatures)),
        "training_mixtures": sorted(set(train["Mixture Name"])),
        "held_out_mixtures": sorted(held_out_mixtures),
        "excluded_rows": int(len(data) - len(usable)),
        "timestamp": run_time.isoformat(),
        "uncertainty_note": "GP predictive variance; inferred-target uncertainty is retained in source CSV but not yet used as heteroscedastic GP noise.",
    }, indent=2), encoding="utf-8")
    return run_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--independent-tasks", action="store_true",
                        help="Fit a separate single-task GP for each component output.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result_dir = run_activity_coefficient_gp(
        root / "data/input/pure_component_literature.xlsx",
        root / "data/input/mixture_literature.xlsx",
        root / "data/output",
        independent_tasks=args.independent_tasks,
    )
    print(f"Results written to {result_dir}")
