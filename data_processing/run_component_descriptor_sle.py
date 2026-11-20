"""Compare the baseline SLE GPs with component-only SMILES descriptors.

The source run supplies Abranches' exact AL selections, branch labels, and
pure-endpoint constraints. Two new GPs are fit independently by ordered
component position, pooling each position across the three binary systems.
Each GP receives only [x_i, T, descriptors(SMILES_i)].
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import sys

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from models.component_descriptor_gp import ComponentDescriptorGP
from encoders.component_descriptor_selection import select_component_descriptors


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "data/output/20261118/abranches_sle_145740_838630"
SYSTEM_NAMES = {
    "ChCl_Urea": ["ChCl", "Urea"],
    "Thymol_Menthol": ["Thymol", "Menthol"],
    "Thymol_TOPO": ["Thymol", "TOPO"],
}
SMILES = {
    "ChCl": "[Cl-].C[N+](C)(C)CCO",
    "Urea": "NC(N)=O",
    "Thymol": "CC(C)c1ccc(C)cc1O",
    "Menthol": "C[C@@H]1CC[C@H]([C@@H](C1)O)C(C)C",
    "TOPO": "CCCCCCCCP(=O)(CCCCCCCC)CCCCCCCC",
}
DESCRIPTOR_NAMES = (
    [f"Morgan radius-2 bit {i}" for i in range(1024)]
    + ["Exact molecular weight / 500", "TPSA / 200", "H-bond donors / 10",
       "H-bond acceptors / 10", "Rotatable bonds / 20", "Formal charge / 2",
       "Heavy atoms / 50"]
)


def molecular_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    generator = AllChem.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    fingerprint = generator.GetFingerprint(mol)
    fp = np.zeros(1024, dtype=float)
    Chem.DataStructs.ConvertToNumpyArray(fingerprint, fp)
    properties = np.asarray([
        Descriptors.ExactMolWt(mol) / 500.0,
        Descriptors.TPSA(mol) / 200.0,
        rdMolDescriptors.CalcNumHBD(mol) / 10.0,
        rdMolDescriptors.CalcNumHBA(mol) / 10.0,
        rdMolDescriptors.CalcNumRotatableBonds(mol) / 20.0,
        Chem.GetFormalCharge(mol) / 2.0,
        Descriptors.HeavyAtomCount(mol) / 50.0,
    ])
    return np.concatenate((fp, properties))


def _latest_training_file(system_dir, component):
    candidates = sorted(system_dir.glob(f"training_iteration_*_component_{component + 1}.csv"))
    if not candidates:
        raise FileNotFoundError(f"No component {component + 1} training data in {system_dir}")
    return candidates[-1]


def _fit_component_models(baseline_dir, variance_threshold, correlation_threshold,
                          mi_threshold, mi_scope, max_features):
    descriptors = {name: molecular_descriptors(SMILES[name]) for name in SMILES}
    training = {0: [], 1: []}
    for system_key, names in SYSTEM_NAMES.items():
        system_dir = baseline_dir / system_key
        if not system_dir.exists():
            raise FileNotFoundError(f"Missing baseline system directory: {system_dir}")
        for component, name in enumerate(names):
            frame = pd.read_csv(_latest_training_file(system_dir, component))
            xi = frame.x1.to_numpy(dtype=float) if component == 0 else 1.0 - frame.x1.to_numpy(dtype=float)
            features = np.repeat(descriptors[name][None, :], len(frame), axis=0)
            training[component].append({
                "system": system_key,
                "name": name,
                "x": np.column_stack((xi, frame.T_K.to_numpy(dtype=float))),
                "features": features,
                "gamma": frame.gamma.to_numpy(dtype=float),
                "observed": frame.kind.eq("SLE_inferred").to_numpy(),
            })

    models = {}
    selections = {}
    for component in (0, 1):
        x = np.vstack([item["x"] for item in training[component]])
        features = np.vstack([item["features"] for item in training[component]])
        gamma = np.concatenate([item["gamma"] for item in training[component]])
        observed = np.concatenate([item["observed"] for item in training[component]])
        indices, record = select_component_descriptors(
            features, gamma, observed, DESCRIPTOR_NAMES,
            variance_threshold=variance_threshold,
            correlation_threshold=correlation_threshold,
            mi_threshold=mi_threshold,
            mi_scope=mi_scope,
            max_features=max_features,
        )
        if not len(indices):
            raise ValueError(f"Component {component + 1} has no descriptor above MI threshold {mi_threshold}; no model fitted.")
        model = ComponentDescriptorGP().fit(x, features[:, indices], gamma)
        models[component] = model
        selections[component] = {"indices": indices, "record": record}
    return models, descriptors, selections


def _gamma(models, descriptors, selections, component, x1, temperature, name):
    xi = x1 if component == 0 else 1.0 - x1
    x = np.asarray([[xi, temperature]], dtype=float)
    feature = descriptors[name][selections[component]["indices"]].reshape(1, -1)
    return float(models[component].predict(x, feature)[0][0])


def _plot_system(folder, curve, experimental, selected, names, descriptor_title):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.scatter(experimental.x1, experimental.T_K, c="black", marker="D", s=30,
               label="Experimental points / pure endpoints", zorder=5)
    ax.scatter(selected.x1, selected.T_K, facecolors="none", edgecolors="tab:green",
               marker="o", s=85, linewidths=1.8, label="AL points used", zorder=6)
    for point in selected.itertuples():
        ax.annotate(str(point.acquisition_order), (point.x1, point.T_K),
                    xytext=(4, 5), textcoords="offset points", color="tab:green", fontsize=8)
    ax.plot(curve.x1, curve.NRTL_T_K, "k--", label="NRTL fit (Abranches Code 11)")
    ax.plot(curve.x1, curve.Abranches_GPflow_T_K, color="tab:red", linewidth=2,
            label="Abranches GPflow fit")
    ax.plot(curve.x1, curve.Our_GPyTorch_T_K, color="tab:blue", linestyle="-.",
            label="Baseline GPyTorch ([x,T])")
    ax.plot(curve.x1, curve.ComponentDescriptorGP_T_K, color="tab:purple", linewidth=2,
            label="Component descriptor GPyTorch")
    ax.set(xlim=(0, 1), xlabel=f"Mole fraction of {names[0]}",
           ylabel="Liquidus temperature / K", title=f"{' / '.join(names)}\n{descriptor_title}")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "phase_diagram_component_descriptors.png", dpi=240)
    fig.savefig(folder / "phase_diagram_component_descriptors.pdf")
    plt.close(fig)


def run(baseline_dir=DEFAULT_BASELINE, variance_threshold=0.01,
        correlation_threshold=0.99, mi_threshold=1e-4,
        mi_scope="all_training", max_features=30):
    baseline_dir = Path(baseline_dir).resolve()
    if not (baseline_dir / "run_manifest.json").exists():
        raise FileNotFoundError(f"Baseline run manifest not found: {baseline_dir}")
    torch.set_num_threads(1)
    models, descriptors, selections = _fit_component_models(
        baseline_dir, variance_threshold, correlation_threshold,
        mi_threshold, mi_scope, max_features,
    )
    now = datetime.now(ZoneInfo("America/New_York"))
    output = ROOT / "data/output" / now.strftime("%Y%m%d") / now.strftime("component_descriptor_gp_filtered_%H%M%S_%f")
    output.mkdir(parents=True)
    sys.path.insert(0, str(ROOT / "reference/ACAL/cbb5a5f/Code"))
    from lib import thermoAux as thermo

    model_records = {}
    for component, model in models.items():
        model_records[f"component_{component + 1}"] = model.parameters_record()
    (output / "gpytorch_parameters.json").write_text(json.dumps(model_records, indent=2))

    descriptor_rows = []
    for name, smi in SMILES.items():
        mol = Chem.MolFromSmiles(smi)
        descriptor_rows.append({"Chemical": name, "SMILES": Chem.MolToSmiles(mol, canonical=True)})
    (output / "chemical_smiles.json").write_text(json.dumps(descriptor_rows, indent=2))
    pd.DataFrame({"Feature index": np.arange(len(DESCRIPTOR_NAMES)),
                  "Descriptor": DESCRIPTOR_NAMES}).to_csv(output / "descriptor_features.csv", index=False)
    for component in (0, 1):
        record = selections[component]["record"]
        (output / f"component_{component + 1}_feature_selection.json").write_text(json.dumps(record, indent=2))
        pd.DataFrame(record["selected"]).to_csv(
            output / f"component_{component + 1}_selected_descriptors.csv", index=False,
        )

    metric_rows = []
    for system_key, names in SYSTEM_NAMES.items():
        source = baseline_dir / system_key
        folder = output / system_key
        folder.mkdir()
        baseline_curve = pd.read_csv(source / "phase_diagram.csv")
        experiment = pd.read_csv(source / "experimental.csv")
        selected = pd.read_csv(source / "acquisition_history.csv")
        config = json.loads((source / "system_config.json").read_text())
        properties = config["pure_properties"]
        x1_grid = baseline_curve.x1.to_numpy(dtype=float)
        desc_sle, _ = thermo.compute_Tx_SLE_Binary(
            [lambda x, t, c=0, chem=names[0]: _gamma(models, descriptors, selections, c, x, t, chem),
             lambda x, t, c=1, chem=names[1]: _gamma(models, descriptors, selections, c, x, t, chem)],
            properties[0], properties[1], x1_range=x1_grid,
        )
        curve = baseline_curve.rename(columns={
            "Abranches_GPflow_T_K": "Abranches_GPflow_T_K",
            "Our_GPyTorch_T_K": "Our_GPyTorch_T_K",
            "NRTL_T_K": "NRTL_T_K",
        }).copy()
        curve["ComponentDescriptorGP_T_K"] = desc_sle[:, 1]
        curve.to_csv(folder / "phase_diagram.csv", index=False)
        experiment.to_csv(folder / "experimental_points.csv", index=False)
        selected.to_csv(folder / "active_learning_points_used.csv", index=False)
        _plot_system(folder, curve, experiment, selected, names,
                     "filtered component descriptors; pooled across systems")

        for label, pred in (("Abranches_GPflow_T_K", curve.Abranches_GPflow_T_K),
                            ("Baseline_GPyTorch_T_K", curve.Our_GPyTorch_T_K),
                            ("ComponentDescriptorGP_T_K", curve.ComponentDescriptorGP_T_K)):
            interior = (experiment.x1 > 0) & (experiment.x1 < 1)
            residual = np.interp(experiment.loc[interior, "x1"], curve.x1, pred) - experiment.loc[interior, "T_K"]
            metric_rows.append({"Mixture": " / ".join(names), "Model": label,
                                "n_experimental_interior_points": int(interior.sum()),
                                "RMSE_temperature_K_diagnostic": float(np.sqrt(np.mean(residual ** 2))) if len(residual) else np.nan})

    pd.DataFrame(metric_rows).to_csv(output / "temperature_metrics_diagnostic.csv", index=False)
    summary = {
        "baseline_run": str(baseline_dir.relative_to(ROOT)),
        "baseline_revision": "Abranches ACAL cbb5a5f; AL points and per-system training arrays reused verbatim from saved GPyTorch baseline run",
        "model_design": "Two independent exact GPyTorch RQ + White + learned Gaussian likelihood models, one per ordered component position. Each is pooled over the three systems and sees only its own component mole fraction, temperature, and own SMILES descriptors. Partner identity is excluded.",
        "training_data": "Final saved component training arrays from each baseline system, including exactly the baseline selected AL observations and the 100 gamma=1 pure-endpoint constraints per branch.",
        "activity_coefficient_target": "log(gamma); predictions exponentiated without lognormal mean correction, matching baseline convention.",
        "descriptors": {
            "fingerprint": "Morgan/ECFP4 radius 2, 1024 binary bits, chirality enabled",
            "continuous": ["ExactMolWt / 500", "TPSA / 200", "H-bond donors / 10", "H-bond acceptors / 10", "rotatable bonds / 20", "formal charge / 2", "heavy atom count / 50"],
            "selection": "Variance and absolute correlation filters on unique training chemicals, then mutual-information filtering on the specified training rows. No fallback descriptor.",
            "scaling": "MinMax to [-1,1] per selected feature; descriptor block divided by sqrt(number selected) to keep its RMS scale comparable as a block to [x_i,T].",
        },
        "filter_configuration": {"variance_threshold": variance_threshold,
                                 "correlation_threshold": correlation_threshold,
                                 "mi_threshold": mi_threshold, "mi_scope": mi_scope,
                                 "max_features": max_features},
        "feature_selection": {f"component_{i + 1}": selections[i]["record"] for i in (0, 1)},
        "smiles": SMILES,
        "nrtl_and_abranches_curves": "Copied from the same baseline run for direct visual comparison.",
        "uncertainty": "Plots show point predictions; source experiment does not provide uncertainties.",
        "components": {f"component_{i + 1}": models[i].parameters_record() for i in (0, 1)},
        "status": "complete" if all(models[i].optimization.success for i in (0, 1)) else "complete_with_optimizer_warning",
    }
    (output / "run_manifest.json").write_text(json.dumps(summary, indent=2))
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--variance-threshold", type=float, default=0.01)
    parser.add_argument("--correlation-threshold", type=float, default=0.99)
    parser.add_argument("--mi-threshold", type=float, default=1e-4)
    parser.add_argument("--mi-scope", choices=["all_training", "acquired_only"], default="all_training")
    parser.add_argument("--max-features", type=int, default=30)
    args = parser.parse_args()
    print(run(args.baseline_dir, args.variance_threshold, args.correlation_threshold,
              args.mi_threshold, args.mi_scope, args.max_features))
