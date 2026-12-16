"""Compare the unconstrained shared gamma GP with an excess-Gibbs GP.

This is a diagnostic model, not a replacement for the Abranches-style fit.
It uses the same eligible systems, inferred targets, pure properties, held-out
system, descriptor filter, and measured-temperature observations.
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

from data_processing.calculate_activity_coefficients import R_GAS
from data_processing.run_expanded_shared_identity_sle import (
    HOLDOUT, MIXTURE_PATH, PURE_PATH, X_GRID, prepare, _slug,
)
from encoders.role_aware_smiles import describe_smiles, select_role_descriptors
from models.excess_gibbs_sle_torch import ExcessGibbsSLEGP, rk_basis


def _pair_data(frame, descriptors, selected):
    xs, components, pairs = [], [], []
    for row in frame.itertuples():
        solid, partner = row.solid_smiles, row.partner_smiles
        ordered = sorted((solid, partner))
        is_first = int(solid != ordered[0])
        xs.append(row.x_i if is_first == 0 else 1.0 - row.x_i)
        components.append(is_first)
        pairs.append(np.r_[descriptors[ordered[0]][selected], descriptors[ordered[1]][selected]])
    return rk_basis(xs, components), np.asarray(pairs)


class _Branch:
    def __init__(self, model, descriptors, selected, solid, partner):
        self.model = model
        self.ordered = sorted((solid, partner))
        self.component = int(solid != self.ordered[0])
        self.pair = np.r_[descriptors[self.ordered[0]][selected],
                          descriptors[self.ordered[1]][selected]]

    def ln_gamma(self, xi, temperature):
        xi = np.asarray(xi, dtype=float).reshape(-1)
        temperature = np.broadcast_to(temperature, xi.shape).reshape(-1)
        x = xi if self.component == 0 else 1.0 - xi
        basis = rk_basis(x, np.full(len(x), self.component))
        pair = np.tile(self.pair, (len(x), 1))
        return self.model.predict_ln_gamma(basis, temperature, pair)

    def predict(self, query):
        query = np.asarray(query, dtype=float).reshape(-1, 2)
        return np.exp(self.ln_gamma(query[:, 0], query[:, 1])), None


def _analytic_phase(x_grid, properties, branches):
    """Solve the affine-in-1/T SLE equation; flag missing physical roots."""
    branch_temperatures = np.full((2, len(x_grid)), np.nan)
    for component in (0, 1):
        xi = x_grid if component == 0 else 1.0 - x_grid
        tm = properties[component]["Tm_K"]
        hfus = properties[component]["Hfus_J_per_mol"]
        interior = (xi > 0.0) & (xi < 1.0)
        ln1 = branches[component].ln_gamma(xi[interior], 400.0)
        ln2 = branches[component].ln_gamma(xi[interior], 800.0)
        inv1, inv2 = 1.0 / 400.0, 1.0 / 800.0
        b = (ln1 - ln2) / (inv1 - inv2)
        a = ln1 - b * inv1
        c = np.log(xi[interior]) + a - hfus / (R_GAS * tm)
        d = b + hfus / R_GAS
        # Positive d and negative c give one solid-to-liquid transition on
        # heating. Other sign patterns have no stable simple-liquidus root.
        valid = (d > 0.0) & (c < 0.0)
        roots = np.full(len(c), np.nan)
        roots[valid] = -d[valid] / c[valid]
        branch_temperatures[component, interior] = roots
        branch_temperatures[component, xi == 1.0] = tm
    phase = np.fmax(branch_temperatures[0], branch_temperatures[1])
    phase[0] = properties[1]["Tm_K"]
    phase[-1] = properties[0]["Tm_K"]
    return phase, branch_temperatures


def run():
    torch.set_num_threads(1)
    (_, points, observations, eligibility, property_table, _, _, _, _, properties) = prepare()
    eligible = set(eligibility.loc[eligibility.phase_eligible, "system"])
    observations = observations[observations.system.isin(eligible)].copy()
    timestamp = datetime.now(ZoneInfo("America/New_York"))
    output = ROOT / "data/output" / timestamp.strftime("%Y%m%d") / timestamp.strftime(
        "excess_gibbs_spike_diagnostic_%H%M%S_%f")
    figures = output / "figures"
    figures.mkdir(parents=True)
    observation_results, metrics, records = [], [], {}
    for mode, train in (("heldout_evaluation", observations[observations.system.ne(HOLDOUT)]),
                        ("all_data_in_sample", observations)):
        molecules = sorted(set(train.solid_smiles) | set(train.partner_smiles))
        descriptors = {smiles: describe_smiles(smiles) for smiles in molecules}
        selected, selection = select_role_descriptors(train, descriptors)
        basis, pairs = _pair_data(train, descriptors, selected)
        model = ExcessGibbsSLEGP().fit(basis, train.T_K.to_numpy(float), pairs,
                                       train.ln_gamma.to_numpy(float))
        records[mode] = {"model": model.record(), "descriptor_selection": selection,
                         "selected_feature_indices": selected.tolist()}
        targets = [HOLDOUT] if mode == "heldout_evaluation" else sorted(eligible)
        for system in targets:
            part = observations[observations.system.eq(system)]
            names = [properties[system][i]["component_name"] for i in (0, 1)]
            smiles = [part[part.component_index.eq(i)].solid_smiles.iloc[0] for i in (0, 1)]
            if any(smile not in descriptors for smile in smiles):
                continue
            branches = {i: _Branch(model, descriptors, selected, smiles[i], smiles[1-i])
                        for i in (0, 1)}
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
            for i, ax in enumerate(axes):
                section = part[part.component_index.eq(i)]
                predicted = branches[i].predict(np.column_stack((section.x_i, section.T_K)))[0]
                for (_, row), estimate in zip(section.iterrows(), predicted):
                    observation_results.append({"mode": mode, "system": system,
                                                "Source Row": row["Source Row"],
                                                "component_index": i,
                                                "gamma_inferred": row.gamma,
                                                "gamma_GP_at_measured_xT": estimate,
                                                "ln_gamma_residual": np.log(estimate) - row.ln_gamma})
                ax.scatter(section.x_i, section.gamma,
                           color="tab:red" if mode == "heldout_evaluation" else "black",
                           s=35, label="Inferred γ" + (" (held out)" if mode == "heldout_evaluation" else ""))
                ax.scatter(section.x_i, predicted, facecolors="none", edgecolors="tab:blue",
                           s=80, label="Excess-Gibbs GP at measured (x,T)")
                for temperature in sorted(section.T_K.agg(["min", "max"]).unique()):
                    x = np.linspace(0, 1, 201)
                    ax.plot(x, np.exp(branches[i].ln_gamma(x, temperature)),
                            label=f"{temperature:g} K")
                ax.set(title=names[i], xlabel="Solid component mole fraction, xᵢ", xlim=(0, 1.02))
                ax.grid(alpha=0.2)
                ax.legend(fontsize=7)
            axes[0].set_ylabel("Activity coefficient, γ")
            fig.suptitle(f"{system}\n{mode}: thermodynamically consistent GP")
            fig.tight_layout()
            fig.savefig(figures / f"{_slug(system)}_{mode}_activity.png", dpi=220)
            plt.close(fig)

            phase, roots = _analytic_phase(X_GRID, properties[system], branches)
            curve = pd.DataFrame({"system": system, "mode": mode, "x1": X_GRID,
                                  "GP_T_K": phase, "solid_1_root_K": roots[0],
                                  "solid_2_root_K": roots[1]})
            curve.to_csv(output / f"{_slug(system)}_{mode}_phase_curve.csv", index=False)
            experimental = np.asarray([(p["x1"], p["T_K"]) for p in points[system]])
            fig, ax = plt.subplots(figsize=(7.4, 5.4))
            ax.scatter(experimental[:, 0], experimental[:, 1], color="black", s=38,
                       label="Experimental SLE" + (" (held out)" if mode == "heldout_evaluation" else ""))
            ax.plot(X_GRID, roots[0], "--", color="tab:blue", alpha=0.55, label="Solid 1 equilibrium")
            ax.plot(X_GRID, roots[1], "--", color="tab:purple", alpha=0.55, label="Solid 2 equilibrium")
            ax.plot(X_GRID, phase, color="tab:green", linewidth=2, label="Excess-Gibbs GP liquidus")
            ax.set(xlabel=f"Mole fraction of {names[0]}", ylabel="Temperature / K", xlim=(0, 1),
                   title=f"{system}\n{mode}")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(figures / f"{_slug(system)}_{mode}_phase.png", dpi=220)
            plt.close(fig)
            finite = np.isfinite(phase)
            interpolated = np.interp(experimental[:, 0], X_GRID[finite], phase[finite]) if finite.sum() >= 2 else np.full(len(experimental), np.nan)
            metrics.append({"mode": mode, "system": system,
                            "optimizer_success": bool(model.optimization.success),
                            "RMSE_T_K": float(np.sqrt(np.mean((interpolated - experimental[:, 1]) ** 2))),
                            "n_finite_phase_grid": int(finite.sum()),
                            "max_adjacent_jump_K": float(np.nanmax(np.abs(np.diff(phase))))})
    pd.DataFrame(observation_results).to_csv(output / "gamma_predictions_at_experimental_xT.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "phase_fit_metrics.csv", index=False)
    property_table.to_csv(output / "selected_pure_properties.csv", index=False)
    (output / "model_parameters_and_descriptors.json").write_text(json.dumps(records, indent=2))
    (output / "run_manifest.json").write_text(json.dumps({
        "mixture_source": str(MIXTURE_PATH.relative_to(ROOT)),
        "pure_literature_source": str(PURE_PATH.relative_to(ROOT)),
        "model": "Shared binary excess-Gibbs GP, two Redlich-Kister terms affine in inverse temperature; log gamma is the partial molar derivative of one common gE/RT surface.",
        "identity_encoding": "Canonical SMILES are sorted within each binary pair; x and the solid component index are transformed to that canonical order. Pair descriptors use the same training-only variance, collinearity, and mutual-information filter as the previous shared model.",
        "pure_endpoint": "gamma_i=1 at x_i=1 for every temperature by construction; no virtual endpoint observations are needed.",
        "assumption": "Constant excess enthalpy and entropy over each system's temperature interval. Simple pure-component solids; fusion enthalpy constant; no heat-capacity correction.",
        "heldout_system": HOLDOUT,
        "holdout_rule": "All held-out SLE targets are excluded from the heldout model and descriptor selection; its pure properties remain independent literature inputs.",
        "comparison": "The previous shared Abranches-style GP run is retained separately; this run is a diagnostic of the unconstrained-gamma spike mechanism.",
        "phase_solver": "Analytic linear-in-inverse-temperature root; only solid-to-liquid transitions on heating are accepted. Individual solid roots are reported alongside their upper envelope.",
        "uncertainty": "Pure-property uncertainty is not propagated. The likelihood noise is learned; it is not interpreted as measurement uncertainty.",
    }, indent=2))
    print(output)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    run()
