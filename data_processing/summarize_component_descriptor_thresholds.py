"""Collect phase-diagram diagnostics from component descriptor threshold runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(run_dirs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, features, configurations = [], [], []
    for run_dir in map(Path, run_dirs):
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        config = manifest["filter_configuration"]
        record = {"run": run_dir.name, **config, "status": manifest["status"]}
        for component in (1, 2):
            selection = manifest["feature_selection"][f"component_{component}"]
            record[f"component_{component}_selected_count"] = len(selection["selected"])
            record[f"component_{component}_after_variance"] = selection["after_variance"]
            record[f"component_{component}_after_collinearity"] = selection["after_collinearity"]
            record[f"component_{component}_optimizer_success"] = manifest["components"][f"component_{component}"]["optimizer_success"]
            for selected in selection["selected"]:
                features.append({"run": run_dir.name, "component": component, **selected})
        configurations.append(record)
        for system_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            curve = pd.read_csv(system_dir / "phase_diagram.csv")
            experimental = pd.read_csv(system_dir / "experimental_points.csv")
            selected = pd.read_csv(system_dir / "active_learning_points_used.csv")
            interior = (experimental.x1 > 0) & (experimental.x1 < 1)
            unselected = interior & ~np.any(np.isclose(
                experimental.x1.to_numpy()[:, None], selected.x1.to_numpy()[None, :],
            ), axis=1)
            for subset_name, mask in (("all_interior", interior), ("unselected_AL_pool", unselected)):
                observed = experimental.loc[mask, "T_K"].to_numpy()
                x1 = experimental.loc[mask, "x1"].to_numpy()
                for model in ("ComponentDescriptorGP_T_K", "Our_GPyTorch_T_K",
                              "Abranches_GPflow_T_K", "NRTL_T_K"):
                    predicted = np.interp(x1, curve.x1, curve[model])
                    metrics.append({"run": run_dir.name, **config,
                                    "system": system_dir.name, "subset": subset_name,
                                    "n": len(observed), "model": model,
                                    "RMSE_K": float(np.sqrt(np.mean((predicted - observed) ** 2)))})
    pd.DataFrame(configurations).to_csv(output_dir / "configurations.csv", index=False)
    pd.DataFrame(features).to_csv(output_dir / "selected_descriptors.csv", index=False)
    pd.DataFrame(metrics).to_csv(output_dir / "temperature_metrics.csv", index=False)
    (output_dir / "run_manifest.json").write_text(json.dumps({
        "input_runs": [str(Path(path).resolve()) for path in run_dirs],
        "comparison": "Same Abranches AL point selections and experimental points in every input run. Unselected AL pool metrics exclude the acquired points, but do not represent a held-out chemical system.",
        "mi_scope": "All training rows, including virtual pure-component gamma=1 endpoints; no unselected experimental target was used for feature selection.",
    }, indent=2))
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    print(summarize(args.run_dirs, args.output_dir))
