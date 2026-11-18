"""Plot held-out gamma observations and the three model comparison curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


MODEL_COLUMNS = {
    "Abranches_GP": ("Abranches_GP gamma", "Abranches GP"),
    "Pooled_xT_GP": ("Pooled_xT_GP gamma", "Pooled x,T GP"),
    "Chemistry_conditioned_GP": (
        "Chemistry_conditioned_GP gamma", "Chemistry GP"
    ),
    "NRTL": ("NRTL gamma", "NRTL"),
}


def plot_comparison(run_dir, output_path=None):
    run_dir = Path(run_dir)
    curves = pd.read_csv(run_dir / "comparison_curves.csv")
    train = pd.read_csv(run_dir / "training_observations.csv")
    heldout = pd.read_csv(run_dir / "heldout_observations.csv")
    systems = sorted(curves["Mixture Name"].unique())
    fig, axes = plt.subplots(
        len(systems), 2, figsize=(12, max(4, 3.8 * len(systems))),
        squeeze=False, sharey=False,
    )
    colors = {
        "Abranches GP": "tab:blue",
        "Pooled x,T GP": "tab:purple",
        "Chemistry GP": "tab:orange",
        "NRTL": "tab:green",
    }
    for row, system in enumerate(systems):
        sys_curve = curves[curves["Mixture Name"] == system]
        sys_train = train[train["Mixture Name"] == system]
        sys_test = heldout[heldout["Mixture Name"] == system]
        for component in range(2):
            ax = axes[row, component]
            component_curve = sys_curve[sys_curve["Component Index (zero-based)"] == component]
            # Each panel uses the mole fraction of the plotted component.
            x_curve = component_curve["x1"] if component == 0 else 1.0 - component_curve["x1"]
            for key, (column, label) in MODEL_COLUMNS.items():
                line, = ax.plot(x_curve, component_curve[column], label=label, color=colors[label])
                std_column = f"{column} std"
                if std_column in component_curve:
                    std = component_curve[std_column].to_numpy(dtype=float)
                    mean = component_curve[column].to_numpy(dtype=float)
                    ax.fill_between(
                        x_curve, (mean - 1.96 * std).clip(min=0), mean + 1.96 * std,
                        color=line.get_color(), alpha=0.12, linewidth=0,
                    )
            for frame, marker, label in (
                (sys_train, "o", "Training SLE-inferred"),
                (sys_test, "s", "Held-out SLE-inferred"),
            ):
                selected = frame[frame["Solid Component Index (zero-based)"].astype(int) == component]
                if selected.empty:
                    continue
                x_values = selected["Composition (ordered mole fractions; ; separated)"].map(
                    lambda value: float(str(value).split(";")[component])
                )
                ax.scatter(x_values, selected["gamma"], marker=marker, label=label, zorder=4)
            component_name = str(component_curve.iloc[0]["Component SMILES"])
            ax.set_title(f"{system}\ncomponent {component + 1}: {component_name}")
            ax.set_xlabel(f"Mole fraction x{component + 1}")
            ax.set_ylabel("Activity coefficient, γ")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle("Within-mixture composition holdout; bands show approximate 95% GP intervals", y=1.002)
    fig.tight_layout()
    output_path = Path(output_path) if output_path else run_dir / "nrtl_abranches_chemistry_gp_comparison.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    predictions = pd.read_csv(run_dir / "heldout_predictions.csv")
    fig, ax = plt.subplots(figsize=(6, 6))
    limits = [
        min(predictions["gamma"].min(), predictions["Predicted gamma"].min()),
        max(predictions["gamma"].max(), predictions["Predicted gamma"].max()),
    ]
    ax.plot(limits, limits, color="black", linestyle="--", linewidth=1)
    for model, group in predictions.groupby("Model"):
        ax.scatter(group["gamma"], group["Predicted gamma"], label=model, alpha=0.8)
    ax.set_xlabel("Held-out inferred γ")
    ax.set_ylabel("Predicted γ")
    ax.set_title("Held-out composition predictions")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "heldout_parity.png", dpi=180)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(plot_comparison(args.run_dir))
