"""Plot observed inferred and GP-predicted gamma against composition."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import pandas as pd


def plot_run(run_dir, output_path=None):
    run_dir = Path(run_dir)
    data = pd.read_csv(run_dir / "gp_predictions.csv")
    required = {
        "Component SMILES (ordered; ; separated)",
        "Composition (ordered mole fractions; ; separated)",
        "Solid Component Index (zero-based)", "gamma",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Prediction CSV is missing columns: {sorted(missing)}")

    systems = data["Component SMILES (ordered; ; separated)"].astype(str).unique()
    fig, axes = plt.subplots(len(systems), 1, figsize=(8, 4 * len(systems)), squeeze=False)
    for ax, system in zip(axes[:, 0], systems):
        group = data[data["Component SMILES (ordered; ; separated)"].astype(str) == system]
        smiles = system.split(";")
        for component_index in range(2):
            x_values = group["Composition (ordered mole fractions; ; separated)"].map(
                lambda value: float(str(value).split(";")[component_index])
            )
            observed = group["Solid Component Index (zero-based)"].astype(int) == component_index
            label = f"{smiles[component_index]} (component {component_index + 1})"
            ax.scatter(x_values[observed], group.loc[observed, "gamma"], label=f"Inferred {label}")
            ax.scatter(x_values, group[f"Predicted gamma component {component_index + 1}"],
                       marker="x", label=f"GP {label}")
        ax.set_xlabel("Mole fraction in listed component order")
        ax.set_ylabel("Activity coefficient, γ")
        ax.set_title(system.replace(";", " + "))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    output_path = Path(output_path) if output_path else run_dir / "activity_coefficients_vs_composition.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="Date/run folder produced by run_activity_coefficient_gp.py")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(plot_run(args.run_dir, args.output))
