"""Compare Abranches-style, chemistry-conditioned GP, and NRTL predictions.

Evaluation holds out compositions within each eligible binary system. Abranches
and NRTL are fit separately to each system; the chemistry-conditioned GP pools
the training observations across systems and adds selected SMILES descriptors.
This evaluates interpolation in known systems and is distinct from a held-out
chemical-system transfer study.
"""

from datetime import datetime
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from data_processing.calculate_activity_coefficients import calculate_activity_coefficients
from models.abranchesGP import AbranchesActivityCoefficientGP, ChemistryConditionedAbranchesGP
from models.nrtl import fit_nrtl, nrtl_log_gamma


def _parse(frame):
    smiles = [str(value).split(";") for value in frame["Component SMILES (ordered; ; separated)"]]
    compositions = np.asarray([
        [float(item) for item in str(value).split(";")]
        for value in frame["Composition (ordered mole fractions; ; separated)"]
    ])
    temperatures = frame["Temperature [K]"].to_numpy(dtype=float)
    targets = np.full((len(frame), 2), np.nan)
    for row_index, (_, row) in enumerate(frame.iterrows()):
        targets[row_index, int(row["Solid Component Index (zero-based)"])] = float(row["gamma"])
    return smiles, compositions, temperatures, targets


def _virtual_points(frames_by_system, endpoint_temperatures):
    smiles, compositions, temperatures, targets = [], [], [], []
    for _, frame in frames_by_system:
        ordered_smiles = str(frame.iloc[0]["Component SMILES (ordered; ; separated)"]).split(";")
        t = frame["Temperature [K]"].to_numpy(dtype=float)
        grid = np.linspace(t.min(), t.max(), max(2, int(endpoint_temperatures)))
        for component in range(2):
            for temperature in grid:
                x = np.zeros(2, dtype=float)
                x[component] = 1.0
                y = np.full(2, np.nan)
                y[component] = 1.0
                smiles.append(ordered_smiles)
                compositions.append(x)
                temperatures.append(temperature)
                targets.append(y)
    return smiles, np.asarray(compositions), np.asarray(temperatures), np.asarray(targets)


def _split_eligible(data, holdout_fraction, seed):
    train_indices, test_indices = [], []
    rng = np.random.default_rng(seed)
    skipped = {}
    for system, group in data.groupby("Mixture Name", sort=True):
        group = group.sort_values("Composition (ordered mole fractions; ; separated)")
        count = len(group)
        if count < 4:
            skipped[system] = "fewer than four calculated SLE activity coefficients"
            continue
        n_test = max(1, int(round(count * holdout_fraction)))
        n_test = min(n_test, count - 3)
        test = set(rng.choice(group.index.to_numpy(), size=n_test, replace=False))
        train_indices.extend(index for index in group.index if index not in test)
        test_indices.extend(sorted(test))
    return data.loc[train_indices].copy(), data.loc[test_indices].copy(), skipped


def run_activity_coefficient_comparison(
    pure_path,
    mixture_path,
    output_root,
    num_epochs=150,
    learning_rate=0.01,
    endpoint_temperatures=5,
    holdout_fraction=0.2,
    seed=42,
    nrtl_alpha=0.3,
):
    run_time = datetime.now().astimezone()
    run_dir = Path(output_root) / run_time.strftime("%Y%m%d") / run_time.strftime("comparison_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    # Exact GPs here are small; limiting BLAS/PyTorch thread fan-out avoids
    # large per-epoch scheduling overhead on typical research workstations.
    torch.set_num_threads(1)
    derived_path = run_dir / "literature_activity_coefficients.csv"
    calculate_activity_coefficients(pure_path, mixture_path, derived_path)
    derived = pd.read_csv(derived_path)
    usable = derived[derived["Processing Status"] == "calculated_inferred_gamma"].copy()
    if usable.empty:
        raise ValueError("No inferred activity coefficients are available for comparison.")

    train, test, skipped = _split_eligible(usable, holdout_fraction, seed)
    if train.empty or test.empty:
        raise ValueError("The within-mixture split produced no training or held-out rows.")
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    train["Evaluation Split"] = "training"
    test["Evaluation Split"] = "held_out_composition"

    train_smiles, train_x, train_t, train_y = _parse(train)
    all_train_systems = [(system, group) for system, group in train.groupby("Mixture Name", sort=True)]
    anchor_smiles, anchor_x, anchor_t, anchor_y = _virtual_points(all_train_systems, endpoint_temperatures)

    # Matched pooled ablation: same observations and virtual endpoints as the
    # chemistry GP, with only [x1, T] inputs and no chemical descriptors.
    pooled_xt_models = []
    pooled_xt_train_x = np.column_stack((train_x[:, 0], train_t))
    pooled_xt_anchor_x = np.column_stack((anchor_x[:, 0], anchor_t))
    for component in range(2):
        observed_mask = np.isfinite(train_y[:, component])
        anchor_mask = np.isfinite(anchor_y[:, component])
        pooled_model = AbranchesActivityCoefficientGP(
            num_epochs=num_epochs, learning_rate=learning_rate, seed=seed + component
        )
        pooled_model.fit(
            pooled_xt_train_x[observed_mask], train_y[observed_mask, component],
            virtual_points=pooled_xt_anchor_x[anchor_mask],
        )
        pooled_xt_models.append(pooled_model)

    # The chemistry GP is pooled across systems. Its feature selection sees
    # training targets only; virtual pure endpoints are added after encoding.
    chemistry_model = ChemistryConditionedAbranchesGP(
        num_epochs=num_epochs, learning_rate=learning_rate, seed=seed
    )
    print(f"Fitting pooled chemistry-conditioned GP on {len(train)} SLE rows across {train['Mixture Name'].nunique()} systems.")
    chemistry_model.fit(
        train_smiles, train_x, train_t, train_y,
        virtual_points=(anchor_smiles, anchor_x, anchor_t, anchor_y),
    )

    prediction_rows, curve_rows, metric_rows, nrtl_parameters = [], [], [], []
    for system, train_group in train.groupby("Mixture Name", sort=True):
        print(f"Fitting per-system GP/NRTL comparisons: {system}")
        test_group = test[test["Mixture Name"] == system].copy()
        if test_group.empty:
            continue
        sys_train_smiles, sys_train_x, sys_train_t, sys_train_y = _parse(train_group)
        sys_test_smiles, sys_test_x, sys_test_t, sys_test_y = _parse(test_group)
        component_smiles = sys_train_smiles[0]

        # Fit an independent Abranches-style GP per component to the same
        # system-local observations and pure endpoint constraints.
        local_anchors = _virtual_points([(system, train_group)], endpoint_temperatures)
        abranches_predictions = np.full((len(test_group), 2), np.nan)
        abranches_curves = []
        for component in range(2):
            y = sys_train_y[:, component].copy()
            valid = np.isfinite(y)
            component_x = np.column_stack((sys_train_x[:, 0], sys_train_t))
            v_smiles, v_comp, v_temp, v_targets = local_anchors
            virtual_x = np.column_stack((v_comp[:, 0], v_temp))
            virtual_mask = np.isfinite(v_targets[:, component])
            gp = AbranchesActivityCoefficientGP(
                num_epochs=num_epochs, learning_rate=learning_rate, seed=seed + component
            )
            gp.fit(
                component_x[valid], y[valid],
                virtual_points=virtual_x[virtual_mask],
            )
            abranches_predictions[:, component], _ = gp.predict(
                np.column_stack((sys_test_x[:, 0], sys_test_t))
            )
            abranches_curves.append(gp)

        nrtl_gamma = np.full((len(test_group), 2), np.nan)
        nrtl_params = None
        try:
            nrtl_params = fit_nrtl(
                sys_train_x[:, 0], sys_train_t, sys_train_y, alpha=nrtl_alpha
            )
            pred1, pred2 = nrtl_log_gamma(
                sys_test_x[:, 0], sys_test_t,
                nrtl_params["a12_J_per_mol"], nrtl_params["a21_J_per_mol"],
                nrtl_params["alpha"],
            )
            nrtl_gamma = np.exp(np.column_stack((pred1, pred2)))
            nrtl_parameters.append({"Mixture Name": system, **nrtl_params, "status": "fit"})
        except (ValueError, RuntimeError) as exc:
            nrtl_parameters.append({"Mixture Name": system, "status": "not_fit", "reason": str(exc)})

        chemistry_predictions, _ = chemistry_model.predict(
            sys_test_smiles, sys_test_x, sys_test_t
        )
        pooled_xt_predictions = np.column_stack([
            model.predict(np.column_stack((sys_test_x[:, 0], sys_test_t)))[0]
            for model in pooled_xt_models
        ])
        for model_name, pred in (
            ("Abranches_GP", abranches_predictions),
            ("Pooled_xT_GP", pooled_xt_predictions),
            ("Chemistry_conditioned_GP", chemistry_predictions),
            ("NRTL", nrtl_gamma),
        ):
            for row_i, (_, source_row) in enumerate(test_group.iterrows()):
                component = int(source_row["Solid Component Index (zero-based)"])
                prediction_rows.append({
                    **source_row.to_dict(),
                    "Model": model_name,
                    "Predicted gamma": float(pred[row_i, component]),
                    "Residual gamma": float(pred[row_i, component] - source_row["gamma"]),
                })
                metric_rows.append({
                    "Mixture Name": system,
                    "Model": model_name,
                    "Component Index (zero-based)": component,
                    "Observed gamma": float(source_row["gamma"]),
                    "Predicted gamma": float(pred[row_i, component]),
                })

        # Draw both component curves over the observed domain at one common
        # representative temperature; measured holdout points stay visible.
        observed_x1 = np.concatenate((sys_train_x[:, 0], sys_test_x[:, 0]))
        x1_grid = np.linspace(max(0.01, observed_x1.min()), min(0.99, observed_x1.max()), 120)
        t_ref = float(np.median(sys_train_t))
        grid_comp = np.column_stack((x1_grid, 1.0 - x1_grid))
        grid_t = np.full(len(x1_grid), t_ref)
        grid_smiles = [component_smiles] * len(x1_grid)
        chemistry_curve, chemistry_curve_std = chemistry_model.predict(grid_smiles, grid_comp, grid_t)
        pooled_xt_curve_values = [
            model.predict(np.column_stack((x1_grid, grid_t)))
            for model in pooled_xt_models
        ]
        pooled_xt_curve = np.column_stack([value[0] for value in pooled_xt_curve_values])
        pooled_xt_curve_std = np.column_stack([value[1] for value in pooled_xt_curve_values])
        nrtl_curve = np.full((len(x1_grid), 2), np.nan)
        if nrtl_params is not None:
            n1, n2 = nrtl_log_gamma(
                x1_grid, grid_t, nrtl_params["a12_J_per_mol"],
                nrtl_params["a21_J_per_mol"], nrtl_params["alpha"],
            )
            nrtl_curve = np.exp(np.column_stack((n1, n2)))
        abranches_mean_std = [
            gp.predict(np.column_stack((x1_grid, grid_t)))
            for gp in abranches_curves
        ]
        abranches_curve = np.column_stack([value[0] for value in abranches_mean_std])
        abranches_curve_std = np.column_stack([value[1] for value in abranches_mean_std])
        for i, x1 in enumerate(x1_grid):
            for component in range(2):
                curve_rows.append({
                    "Mixture Name": system,
                    "Component Index (zero-based)": component,
                    "Component SMILES": component_smiles[component],
                    "x1": x1,
                    "Temperature [K]": t_ref,
                    "Abranches_GP gamma": abranches_curve[i, component],
                    "Abranches_GP gamma std": abranches_curve_std[i, component],
                    "Pooled_xT_GP gamma": pooled_xt_curve[i, component],
                    "Pooled_xT_GP gamma std": pooled_xt_curve_std[i, component],
                    "Chemistry_conditioned_GP gamma": chemistry_curve[i, component],
                    "Chemistry_conditioned_GP gamma std": chemistry_curve_std[i, component],
                    "NRTL gamma": nrtl_curve[i, component],
                })

    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(run_dir / "heldout_predictions.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(run_dir / "comparison_curves.csv", index=False)
    pd.DataFrame(nrtl_parameters).to_csv(run_dir / "nrtl_parameters.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    summary = []
    for (system, model_name), group in metrics.groupby(["Mixture Name", "Model"]):
        error = group["Predicted gamma"] - group["Observed gamma"]
        summary.append({
            "Mixture Name": system,
            "Model": model_name,
            "N held-out points": len(group),
            "MAE gamma": float(np.mean(np.abs(error))),
            "RMSE gamma": float(np.sqrt(np.mean(error ** 2))),
        })
    pd.DataFrame(summary).to_csv(run_dir / "heldout_metrics.csv", index=False)
    train.to_csv(run_dir / "training_observations.csv", index=False)
    test.to_csv(run_dir / "heldout_observations.csv", index=False)
    (run_dir / "run_config.json").write_text(json.dumps({
        "evaluation": "within-mixture held-out compositions; deterministic random split",
        "split_seed": seed,
        "holdout_fraction_requested": holdout_fraction,
        "training_systems": sorted(train["Mixture Name"].unique().tolist()),
        "held_out_systems": [],
        "systems_skipped": skipped,
        "Abranches_GP": "independent per-component GP; inputs [x1, T]; ln(gamma); zero mean; RQ kernel; MinMax [-1,1]; learned Gaussian likelihood; endpoint gamma=1 anchors",
        "Pooled_xT_GP": "matched chemistry ablation: same pooled training SLE rows and virtual endpoints as Chemistry_conditioned_GP, with only [x1,T] inputs",
        "Chemistry_conditioned_GP": "same GP family/training rows/virtual endpoints as Pooled_xT_GP with variance/collinearity/mutual-information-selected SMILES descriptors added to [x1,T]",
        "NRTL": "binary NRTL, alpha fixed; interaction energies fit per mixture on training ln(gamma) observations",
        "endpoint_temperatures_per_component_per_training_mixture": max(2, int(endpoint_temperatures)),
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "nrtl_alpha": nrtl_alpha,
        "target": "literature-SLE-inferred gamma; not a direct measurement",
        "branch_assignment": "component-rich side of the sampled interior SLE minimum; unresolved systems excluded upstream",
        "temperature_unit": "K",
        "composition_basis": "ordered mole fractions",
        "curve_temperature": "median temperature of each system's training observations",
        "Abranches_reference": "Abranches et al., AIChE Journal, DOI 10.1002/aic.18141; GPyTorch port with learned Gaussian likelihood and RQ kernel",
        "timestamp": run_time.isoformat(),
        "caveat": "GP likelihood uncertainty and inferred-target uncertainty are not combined; virtual pure-endpoint constraints are treated as exact observations.",
    }, indent=2), encoding="utf-8")

    from data_processing.plot_activity_coefficient_comparison import plot_comparison
    plot_comparison(run_dir)
    return run_dir


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = run_activity_coefficient_comparison(
        root / "data/input/pure_component_literature.xlsx",
        root / "data/input/mixture_literature.xlsx",
        root / "data/output",
    )
    print(f"Results written to {result}")
