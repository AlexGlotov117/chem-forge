"""Plot pooled x,T GP activity-coefficient and SLE fits by temperature error.

The same scenario uncertainty is propagated independently from each mixture
SLE temperature and pure-component melting temperature into ln(gamma), with
fusion enthalpy treated as exact. The GP is refit at each sigma_T and produces
latent-posterior 95% intervals for activity coefficients.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
import gpytorch

from data_processing.analyze_tetraalkylammonium_transfer import _pure_property_lookup
from models.abranches_sle_torch import AbranchesSLETorch, ExactSLEGP
from models.uncertainty_aware_sle_gp import UncertaintyAwareSLETorch

TEMPERATURE_UNCERTAINTIES_K = (20.0, 30.0, 40.0, 50.0)
CONFIDENCE_Z = 1.959963984540054
PURE_TM_SAMPLES = 200
PURE_TM_RANDOM_SEED = 20261119
R_GAS = 8.314462618


def _target_sigma_ln_gamma(frame, sigma_t, pure_tm_only=False):
    h_fus = frame["Pure Enthalpy of Fusion [J/mol]"].to_numpy(float)
    melting_temperature = frame["Pure Melting Point [K]"].to_numpy(float)
    pure_tm_term = h_fus / (R_GAS * melting_temperature ** 2) * sigma_t
    if pure_tm_only:
        return pure_tm_term
    mixture_temperature = frame["Temperature [K]"].to_numpy(float)
    mixture_term = h_fus / (R_GAS * mixture_temperature ** 2) * sigma_t
    return np.hypot(mixture_term, pure_tm_term)


def _load_and_deduplicate_training(source):
    data = pd.read_csv(source / "model_training_data_with_endpoint_constraints.csv")
    endpoint_mask = data["data_role"].eq("virtual_pure_endpoint")
    endpoints = data[endpoint_mask].drop_duplicates(
        subset=["Solid Component Index (zero-based)", "Solid Component Mole Fraction",
                "Temperature [K]", "gamma"])
    return pd.concat((data[~endpoint_mask], endpoints), ignore_index=True)


def _fit_models(training, scaler, sigma_t, pure_tm_only=False):
    models, parameter_record = {}, {}
    for component in (0, 1):
        frame = training[training["Solid Component Index (zero-based)"].eq(component)]
        x = np.column_stack((frame["Solid Component Mole Fraction"].to_numpy(float),
                             frame["Temperature [K]"].to_numpy(float)))
        gamma = frame["gamma"].to_numpy(float)
        measured = frame["data_role"].eq("inferred_gamma_observation").to_numpy()
        variance = np.full(len(frame), 1e-6, dtype=float)
        if measured.any():
            sigma_ln = _target_sigma_ln_gamma(frame.loc[measured], sigma_t, pure_tm_only)
            variance[measured] = np.maximum(sigma_ln ** 2, 1e-6)
        model = UncertaintyAwareSLETorch().fit(x, gamma, scaler, variance)
        models[component] = model
        parameter_record[f"component_{component + 1}"] = model.parameters_record()
    return models, parameter_record


def _fit_expected_gamma_models(training, scaler, parameter_path):
    """Rebuild fixed posterior-mean GPs from the recorded 20 K fit."""
    parameter_record = json.loads(Path(parameter_path).read_text())[
        "sigma_T_20_K"]
    models = {}
    for component in (0, 1):
        frame = training[training["Solid Component Index (zero-based)"].eq(component)]
        x = np.column_stack((frame["Solid Component Mole Fraction"].to_numpy(float),
                             frame["Temperature [K]"].to_numpy(float)))
        train_x = torch.as_tensor(scaler.transform(x), dtype=torch.float64)
        train_y = torch.as_tensor(np.log(frame["gamma"].to_numpy(float)), dtype=torch.float64)
        measured = frame["data_role"].eq("inferred_gamma_observation").to_numpy()
        variance = np.full(len(frame), 1e-6, dtype=float)
        if measured.any():
            sigma_ln = _target_sigma_ln_gamma(frame.loc[measured], 20.0)
            variance[measured] = np.maximum(sigma_ln ** 2, 1e-6)
        likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
            noise=torch.as_tensor(variance, dtype=torch.float64),
            learn_additional_noise=True).double()
        model = ExactSLEGP(train_x, train_y, likelihood).double()
        values = parameter_record[f"component_{component + 1}"]
        model.rq.outputscale = values["rq_variance"]
        model.rq.base_kernel.lengthscale = values["lengthscale"]
        model.rq.base_kernel.alpha = values["rq_alpha"]
        white_variance = max(float(values["white_variance"]), 1e-12)
        model.white.initialize(raw_variance=model.white.raw_variance_constraint.inverse_transform(
            torch.tensor(white_variance, dtype=torch.float64)))
        likelihood.second_noise_covar.noise = values["additional_likelihood_variance"]
        model.eval()
        fitted = AbranchesSLETorch()
        fitted.scaler = scaler
        fitted.model = model
        models[component] = fitted
    return models


def _component_fit_plot(system, system_observations, models, sigma_t, model_sle, folder,
                        pure_tm_only=False):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    output_rows = []
    gamma_plot_max = 2.25
    slug = "TMACl_TPrBr" if "tetrapropylammonium bromide" in system else "TMACl_TPrCl"
    prior_branch_path = (ROOT / "data/output/20261119/temperature_uncertainty_training_plots_104815_219471" /
                         f"sigma_{int(sigma_t)}K" / slug / "activity_coefficient_branch_curve.csv")
    prior_branch = pd.read_csv(prior_branch_path) if prior_branch_path.exists() else pd.DataFrame()
    for component, ax in enumerate(axes):
        data = system_observations[
            system_observations["Solid Component Index (zero-based)"].eq(component)
        ].sort_values("Solid Component Mole Fraction").copy()
        if data.empty:
            ax.set_visible(False)
            continue
        x = np.column_stack((data["Solid Component Mole Fraction"].to_numpy(float),
                             data["Temperature [K]"].to_numpy(float)))
        gamma_mean, gamma_std, ln_mean, ln_std = models[component].predict(x)
        sigma_target = _target_sigma_ln_gamma(data, sigma_t, pure_tm_only)
        observed = data["gamma"].to_numpy(float)
        observed_ln = data["ln_gamma"].to_numpy(float)
        observed_low = np.exp(observed_ln - CONFIDENCE_Z * sigma_target)
        observed_high = np.exp(observed_ln + CONFIDENCE_Z * sigma_target)
        gp_low = np.exp(ln_mean - CONFIDENCE_Z * ln_std)
        gp_high = np.exp(ln_mean + CONFIDENCE_Z * ln_std)
        x_i = data["Solid Component Mole Fraction"].to_numpy(float)
        observed_low_plot = np.maximum(observed_low, 0.0)
        observed_high_plot = np.minimum(observed_high, gamma_plot_max)
        ax.errorbar(x_i, observed,
                    yerr=np.vstack((observed - observed_low_plot,
                                    observed_high_plot - observed)),
                    fmt="o", color="0.35", ecolor="0.55", capsize=3,
                    label="Inferred γ; propagated T 95% interval", zorder=4)
        if np.any(observed_high > gamma_plot_max):
            mask = observed_high > gamma_plot_max
            ax.scatter(x_i[mask], np.full(mask.sum(), gamma_plot_max), marker="^",
                       color="0.35", s=35, label="Target interval continues above axis", zorder=6)
        ax.errorbar(x_i, gamma_mean,
                    yerr=np.vstack((gamma_mean - np.maximum(gp_low, 0.0),
                                    np.minimum(gp_high, gamma_plot_max) - gamma_mean)),
                    fmt="s", color="tab:blue", ecolor="tab:blue", capsize=3, ms=4,
                    label="GP at measured (x,T) ± 95% interval", zorder=5)
        if np.any(gp_high > gamma_plot_max):
            mask = gp_high > gamma_plot_max
            ax.scatter(x_i[mask], np.full(mask.sum(), gamma_plot_max), marker="^",
                       color="tab:blue", s=35, label="GP interval continues above axis", zorder=7)

        # Follow the GP's predicted SLE branch so the activity-coefficient fit
        # is extended continuously from the eutectic to the pure-component end.
        eutectic_index = int(np.argmin(model_sle[:, 1]))
        branch = model_sle[eutectic_index:, :] if component == 0 else model_sle[:eutectic_index + 1, :]
        branch_x = branch[:, 0] if component == 0 else 1.0 - branch[:, 0]
        order = np.argsort(branch_x)
        branch_x = branch_x[order]
        branch_t = branch[order, 1]
        branch_inputs = np.column_stack((branch_x, branch_t))
        branch_mean, _, branch_ln_mean, branch_ln_std = models[component].predict(branch_inputs)
        branch_low = np.exp(branch_ln_mean - CONFIDENCE_Z * branch_ln_std)
        branch_high = np.exp(branch_ln_mean + CONFIDENCE_Z * branch_ln_std)
        branch_low_plot = np.maximum(branch_low, 0.0)
        branch_high_plot = np.minimum(branch_high, gamma_plot_max)
        ax.fill_between(branch_x, branch_low_plot, branch_high_plot,
                        color="tab:blue", alpha=0.2,
                        label="GP latent 95% interval along predicted SLE branch", zorder=2)
        ax.plot(branch_x, branch_mean, color="tab:blue", linewidth=2,
                label="GP mean along predicted SLE branch", zorder=3)
        prior_component = prior_branch[
            (prior_branch.get("component", pd.Series(dtype=float)) == component + 1) &
            prior_branch.get("prediction_type", pd.Series(dtype=str)).eq("along_predicted_SLE_branch")
        ]
        if not prior_component.empty:
            ax.plot(prior_component["x_i"], prior_component["gamma_GP_mean"],
                    color="tab:orange", linestyle="--", linewidth=1.6,
                    label="Prior γ fit (binary + pure T uncertainty)", zorder=3)
        if np.any(branch_high > gamma_plot_max):
            mask = branch_high > gamma_plot_max
            ax.scatter(branch_x[mask], np.full(mask.sum(), gamma_plot_max), marker="^",
                       color="tab:blue", s=35, label="Branch interval continues above axis", zorder=7)
        ax.plot([1.0], [1.0], marker="*", markersize=13, color="tab:red",
                markeredgecolor="black", linestyle="none",
                label="Pure-component ground truth (xᵢ=1, γᵢ=1)", zorder=8)
        ax.set(title=f"Component {component + 1}: {data['Solid Component Name'].iloc[0]}",
               xlabel="Component mole fraction, xᵢ")
        ax.set_ylim(0.0, gamma_plot_max)
        ax.set_xlim(left=0.0, right=1.04)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
        for idx, (_, row) in enumerate(data.iterrows()):
            output_rows.append({
                "Mixture Name": system, "sigma_temperature_K": sigma_t,
                "component": component + 1, "chemical": row["Solid Component Name"],
                "Source Row": row["Source Row"], "x_i": row["Solid Component Mole Fraction"],
                "T_K": row["Temperature [K]"], "gamma_inferred": observed[idx],
                "sigma_ln_gamma_target": sigma_target[idx],
                "gamma_target_95_low": observed_low[idx], "gamma_target_95_high": observed_high[idx],
                "gamma_GP_mean": gamma_mean[idx], "gamma_GP_95_low": gp_low[idx],
                "gamma_GP_95_high": gp_high[idx], "ln_gamma_GP_mean": ln_mean[idx],
                "ln_gamma_GP_std": ln_std[idx], "prediction_type": "at_observed_input",
            })
        for idx in range(len(branch_x)):
            output_rows.append({
                "Mixture Name": system, "sigma_temperature_K": sigma_t,
                "component": component + 1, "chemical": data["Solid Component Name"].iloc[0],
                "Source Row": np.nan, "x_i": branch_x[idx], "T_K": branch_t[idx],
                "gamma_inferred": np.nan, "sigma_ln_gamma_target": np.nan,
                "gamma_target_95_low": np.nan, "gamma_target_95_high": np.nan,
                "gamma_GP_mean": branch_mean[idx], "gamma_GP_95_low": branch_low[idx],
                "gamma_GP_95_high": branch_high[idx], "ln_gamma_GP_mean": branch_ln_mean[idx],
                "ln_gamma_GP_std": branch_ln_std[idx], "prediction_type": "along_predicted_SLE_branch",
            })
    axes[0].set_ylabel("Activity coefficient, γ")
    sigma_label = "σTm" if pure_tm_only else "σT"
    fig.suptitle(f"{system}\nActivity-coefficient fit; {sigma_label} = {int(sigma_t)} K")
    fig.text(0.5, 0.01,
             ("Blue curve and band follow the GP-predicted SLE branch to xᵢ=1; blue squares are predictions at measured (xᵢ,T). Target intervals propagate pure melting-temperature uncertainty only." if pure_tm_only else "Blue curve and band follow the GP-predicted SLE branch to xᵢ=1; blue squares are predictions at measured (xᵢ,T). Target intervals propagate binary and pure melting-temperature uncertainty.") + " Error bars are clipped at γ=2.25 where marked with triangles.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(folder / "activity_coefficient_fit.png", dpi=220)
    fig.savefig(folder / "activity_coefficient_fit.pdf")
    plt.close(fig)
    pd.DataFrame([row for row in output_rows if row["prediction_type"] == "along_predicted_SLE_branch"]).to_csv(
        folder / "activity_coefficient_branch_curve.csv", index=False)
    return output_rows


def _solve_component_branch(x_i, melting_samples, hfus, temperature_grid,
                            gamma_temperature_curve):
    """Vectorized bracketed solve for one component and composition."""
    count = len(melting_samples)
    gas_constant = 8.31446  # same value used by the Abranches thermo helper
    lower = np.full(count, temperature_grid[0])
    upper = np.minimum(melting_samples + 250.0, temperature_grid[-1])

    def residual(temperature):
        gamma = np.maximum(np.interp(temperature, temperature_grid, gamma_temperature_curve), 1e-12)
        return np.log(float(x_i) * gamma) - (hfus / gas_constant) * (
            1.0 / melting_samples - 1.0 / temperature)

    residual_low = residual(lower)
    residual_high = residual(upper)
    bracketed = np.isfinite(residual_low) & np.isfinite(residual_high) & (
        residual_low * residual_high <= 0.0)
    for _ in range(60):
        midpoint = 0.5 * (lower + upper)
        residual_mid = residual(midpoint)
        go_lower = residual_mid * residual_low > 0.0
        lower[bracketed & go_lower] = midpoint[bracketed & go_lower]
        residual_low[bracketed & go_lower] = residual_mid[bracketed & go_lower]
        upper[bracketed & ~go_lower] = midpoint[bracketed & ~go_lower]
        residual_high[bracketed & ~go_lower] = residual_mid[bracketed & ~go_lower]
    solution = 0.5 * (lower + upper)
    solution[~bracketed] = np.nan
    return solution


def _phase_curves_for_tm_samples(x_grid, properties, models, tm_samples):
    """Compute SLE curves while holding Hfus and expected gamma fixed."""
    sample_count = tm_samples.shape[0]
    branch_1 = np.full((sample_count, len(x_grid)), np.nan)
    branch_2 = np.full_like(branch_1, np.nan)
    branch_1[:, -1] = tm_samples[:, 0]
    branch_2[:, 0] = tm_samples[:, 1]

    # Precompute expected gamma on an (x_i,T) grid once per component, then
    # interpolate during the Monte Carlo SLE solves. This avoids repeated GP
    # posterior evaluations while keeping gamma deterministic in the sweep.
    temperature_grid = np.linspace(100.0, max(600.0, float(np.nanmax(tm_samples)) + 100.0), 201)
    interior_x = x_grid[1:-1]
    gamma_curves = []
    for component in (0, 1):
        component_x = interior_x if component == 0 else 1.0 - interior_x
        query_x = np.repeat(component_x, len(temperature_grid))
        query_t = np.tile(temperature_grid, len(component_x))
        query = np.column_stack((query_x, query_t))
        gamma_parts = [models[component].predict(query[start:start + 2048])[0]
                       for start in range(0, len(query), 2048)]
        gamma = np.concatenate(gamma_parts)
        gamma_curves.append(np.asarray(gamma).reshape(len(component_x), len(temperature_grid)))

    for index in range(len(x_grid) - 2, 0, -1):
        branch_1[:, index] = _solve_component_branch(
            x_grid[index], tm_samples[:, 0], properties[0][2], temperature_grid,
            gamma_curves[0][index - 1])

    for index in range(1, len(x_grid) - 1):
        branch_2[:, index] = _solve_component_branch(
            1.0 - x_grid[index], tm_samples[:, 1], properties[1][2], temperature_grid,
            gamma_curves[1][index - 1])

    output = np.full_like(branch_1, np.nan)
    for sample in range(sample_count):
        valid = np.isfinite(branch_1[sample]) & np.isfinite(branch_2[sample])
        if not valid.any():
            continue
        crossing = int(np.nanargmin(np.abs(branch_1[sample] - branch_2[sample])))
        output[sample, :crossing] = branch_2[sample, :crossing]
        output[sample, crossing:] = branch_1[sample, crossing:]
    return output


def _phase_plot(system, raw_points, names, smiles, pure, expected_gamma_models, thermo,
                sigma_t, folder, rng, pure_tm_only=False):
    properties = []
    for name, smi in zip(names, smiles):
        tm, hfus = pure[smi]
        properties.append([name, tm, hfus, 0.0, 0.0])
    x_grid = np.linspace(0.0, 1.0, 51)

    tm_mean = np.asarray([properties[0][1], properties[1][1]], dtype=float)
    tm_samples = tm_mean + sigma_t * rng.standard_normal((PURE_TM_SAMPLES, 2))
    sample_curves = _phase_curves_for_tm_samples(
        x_grid, properties, expected_gamma_models, tm_samples)
    model_sle = np.column_stack((
        x_grid,
        np.nanmean(sample_curves, axis=0),
    ))
    central_curve = _phase_curves_for_tm_samples(
        x_grid, properties, expected_gamma_models, tm_mean.reshape(1, 2))[0]
    lower_curve, upper_curve = np.nanquantile(sample_curves, [0.025, 0.975], axis=0)
    ideal_sle = thermo.compute_Tx_SLE_Ideal_Binary(
        properties[0], properties[1], x1_range=x_grid)
    curve = pd.DataFrame({"x1": x_grid, "GP_T_mean_K": model_sle[:, 1],
                          "GP_T_95_low_K": lower_curve, "GP_T_95_high_K": upper_curve,
                          "GP_T_central_Tm_K": central_curve,
                          "ideal_T_K": ideal_sle[:, 1]})
    curve.to_csv(folder / "phase_diagram_curves.csv", index=False)
    points = raw_points.copy()
    points["x1"] = points["Composition (ordered mole fractions; ; separated)"].str.split(";").str[0].astype(float)
    points["T_K"] = points["Value"].astype(float)
    points.to_csv(folder / "experimental_points.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.scatter(points.x1, points.T_K, color="black", s=32, label="Literature SLE points", zorder=4)
    unassigned = points[points["Processing Status"].eq("eutectic_point_unassigned")]
    if len(unassigned):
        ax.scatter(unassigned.x1, unassigned.T_K, facecolors="none", edgecolors="tab:orange",
                   marker="D", s=88, label="Eutectic point; no γ target", zorder=5)
    ax.plot(ideal_sle[:, 0], ideal_sle[:, 1], color="0.5", linestyle=":", label="Ideal SLE")
    ax.fill_between(x_grid, lower_curve, upper_curve, color="tab:blue", alpha=0.2,
                    label="Pure melting-temperature variability (95%)")
    ax.plot(x_grid, model_sle[:, 1], color="tab:blue", linewidth=2,
            label="Expected GP γ; mean SLE curve")
    ax.plot(x_grid, central_curve, color="tab:blue", linewidth=1, linestyle="--",
            label="Central pure melting temperatures")
    slug = "TMACl_TPrBr" if "tetrapropylammonium bromide" in system else "TMACl_TPrCl"
    prior_curve_path = (ROOT / "data/output/20261119/temperature_uncertainty_training_plots_104815_219471" /
                        f"sigma_{int(sigma_t)}K" / slug / "phase_diagram_curves.csv")
    if prior_curve_path.exists():
        prior_curve = pd.read_csv(prior_curve_path)
        ax.plot(prior_curve["x1"], prior_curve["GP_T_K"], color="tab:orange",
                linestyle="--", linewidth=1.6,
                label="Prior GP fit (binary + pure T uncertainty)")
    ax.set(xlabel=f"Mole fraction of {names[0]}", ylabel="Liquidus temperature / K",
           xlim=(0, 1), title=f"{system}; pure-component σTm = {int(sigma_t)} K")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "phase_diagram.png", dpi=220)
    fig.savefig(folder / "phase_diagram.pdf")
    plt.close(fig)
    pd.DataFrame({
        "sample": np.repeat(np.arange(PURE_TM_SAMPLES), len(x_grid)),
        "x1": np.tile(x_grid, PURE_TM_SAMPLES),
        "T_K": sample_curves.reshape(-1),
        "Tm_component_1_sample_K": np.repeat(tm_samples[:, 0], len(x_grid)),
        "Tm_component_2_sample_K": np.repeat(tm_samples[:, 1], len(x_grid)),
    }).to_csv(folder / "phase_diagram_tm_samples.csv", index=False)
    return model_sle


def run(source_run, phase_only=False, pure_tm_only=False, expected_gamma_parameters=None):
    torch.set_num_threads(1)
    source = Path(source_run).resolve()
    manifest = json.loads((source / "run_manifest.json").read_text())
    systems = manifest["training_systems"]
    training = _load_and_deduplicate_training(source)
    derived = pd.read_csv(source / "literature_activity_coefficients.csv")
    processable = derived[derived["Processing Status"].eq("calculated_inferred_gamma")]
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(np.asarray([
        [0.0, processable["Temperature [K]"].min()],
        [1.0, processable["Temperature [K]"].max()],
    ]))
    pure = _pure_property_lookup(ROOT / "data/input/pure_component_literature.xlsx")
    if pure_tm_only:
        expected_gamma_models = None
    elif expected_gamma_parameters is None:
        expected_gamma_parameters = ROOT / "data/output/20261119/temperature_uncertainty_training_plots_104815_219471/model_parameters.json"
        expected_gamma_models = _fit_expected_gamma_models(
            training, scaler, expected_gamma_parameters)
    else:
        expected_gamma_models = _fit_expected_gamma_models(
            training, scaler, expected_gamma_parameters)
    sys.path.insert(0, str(ROOT / "reference/ACAL/cbb5a5f/Code"))
    from lib import thermoAux as thermo

    now = datetime.now(ZoneInfo("America/New_York"))
    output_prefix = ("pure_tm_phase_diagrams" if phase_only else
                     "pure_tm_only_uncertainty_training_plots" if pure_tm_only else
                     "temperature_uncertainty_training_plots")
    output = ROOT / "data/output" / now.strftime("%Y%m%d") / now.strftime(f"{output_prefix}_%H%M%S_%f")
    output.mkdir(parents=True)
    all_activity_predictions = []
    all_parameters = {}

    for sigma_t in TEMPERATURE_UNCERTAINTIES_K:
        if not phase_only:
            print(f"Fitting uncertainty-weighted activity-coefficient GPs for σT={int(sigma_t)} K...", flush=True)
            models, parameters = _fit_models(training, scaler, sigma_t, pure_tm_only)
            all_parameters[f"sigma_T_{int(sigma_t)}_K"] = parameters
        sigma_folder = output / f"sigma_{int(sigma_t)}K"
        sigma_folder.mkdir()
        for system_index, system in enumerate(systems):
            slug = "TMACl_TPrBr" if "tetrapropylammonium bromide" in system else "TMACl_TPrCl"
            folder = sigma_folder / slug
            folder.mkdir()
            observed = training[
                training["data_role"].eq("inferred_gamma_observation") &
                training["Mixture Name"].eq(system)
            ].copy()
            raw = derived[derived["Mixture Name"].eq(system)].copy()
            names = raw["Component Names (ordered; ; separated)"].iloc[0].split(";")
            smiles = raw["Component SMILES (ordered; ; separated)"].iloc[0].split(";")
            print(f"Computing pure-Tm-only phase sweep: σTm={int(sigma_t)} K, {slug}...", flush=True)
            phase_gamma_models = models if pure_tm_only and not phase_only else expected_gamma_models
            model_sle = _phase_plot(system, raw, names, smiles, pure, phase_gamma_models,
                                    thermo, sigma_t, folder,
                                    np.random.default_rng(PURE_TM_RANDOM_SEED + system_index),
                                    pure_tm_only)
            if not phase_only:
                all_activity_predictions.extend(
                    _component_fit_plot(system, observed, models, sigma_t, model_sle, folder,
                                        pure_tm_only))

    if not phase_only:
        pd.DataFrame(all_activity_predictions).to_csv(output / "activity_coefficient_fits_all.csv", index=False)
        (output / "model_parameters.json").write_text(json.dumps(all_parameters, indent=2))
    (output / "run_manifest.json").write_text(json.dumps({
        "source_run": str(source.relative_to(ROOT)),
        "training_systems": systems,
        "temperature_standard_uncertainties_K": TEMPERATURE_UNCERTAINTIES_K,
        "target_uncertainty": ("Not varied in this phase-only run; gamma targets are fixed at their central inferred values." if phase_only else "Only pure melting-temperature uncertainty is propagated into ln(gamma): sigma_ln_gamma = Hfus/(R*Tm^2)*sigma_Tm. Binary SLE temperature is held at its reported central value; fusion enthalpy is exact." if pure_tm_only else "Independent binary SLE-temperature and pure melting-temperature errors, each using the scenario sigma_T: sigma_ln_gamma^2 = [Hfus/(R*T^2)*sigma_T]^2 + [Hfus/(R*Tm^2)*sigma_T]^2. Hfus uncertainty is zero."),
        "pure_melting_point_uncertainty_handling": "The scenario sigma_T is assigned to pure melting temperature. Any Value Uncertainty already recorded in the pure-property input is not combined again.",
        "phase_diagram_uncertainty": f"Only pure-component melting temperatures are sampled, independently from Normal(reported Tm, sigma_T), using {PURE_TM_SAMPLES} seeded draws per scenario. Fusion enthalpies are exact and activity coefficients are fixed at the posterior mean of {('the corresponding pure-Tm-only GPyTorch fit' if pure_tm_only else 'the previously fitted sigma_T=20 K GPyTorch model')}. The band is the pointwise 2.5th-97.5th percentile across resulting SLE curves.",
        "phase_diagram_random_seed": PURE_TM_RANDOM_SEED,
        "phase_diagram_monte_carlo_samples": PURE_TM_SAMPLES,
        "phase_diagram_expected_gamma_parameters": (None if pure_tm_only else str(Path(expected_gamma_parameters).resolve().relative_to(ROOT))),
        "phase_diagram_expected_gamma_fit": ("Each phase diagram uses the matching sigma_T pure-Tm-only GP fit's posterior mean; no activity-coefficient posterior samples or intervals are propagated." if pure_tm_only else "The recorded sigma_T=20 K fit is used only for its posterior mean; no activity-coefficient posterior samples or intervals are propagated into the phase diagrams."),
        "comparison_overlay": ("Orange dashed curves show the corresponding earlier combined binary SLE-temperature plus pure melting-temperature uncertainty fits, at the same sigma scenario." if pure_tm_only else None),
        "GP": ("Phase curves use the fixed posterior mean of the previously fitted sigma_T=20 K independent GPyTorch component GPs; no activity-coefficient uncertainty is propagated." if phase_only else "Independent pooled component-position GPs; inputs are component mole fraction and reported central SLE temperature. Fixed heteroscedastic ln(gamma) likelihood, learned additional noise, RQ + White kernel."),
        "intervals": ("Phase diagrams show the pointwise 95% interval from pure-component melting-temperature sampling only; gamma and fusion enthalpy are held fixed." if phase_only else "Activity plots show propagated target 95% intervals and latent GP posterior 95% intervals in gamma space. Phase diagrams show variability from pure-component melting temperatures only; gamma and fusion enthalpy are held fixed."),
        "training_scope": "Both full training systems plus the three acquired TMACl/TEACl points used in the source run. All plotted training-system activity-coefficient observations are included in fitting.",
        "limitation": "The GP temperature coordinate remains the reported central binary SLE temperature; input-temperature uncertainty and systematic pure-property source offsets are not modeled.",
    }, indent=2))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", default="data/output/20261119/tetraalkylammonium_transfer_092945_553059")
    parser.add_argument("--expected-gamma-parameters",
                        default="data/output/20261119/temperature_uncertainty_training_plots_104815_219471/model_parameters.json")
    parser.add_argument("--phase-only", action="store_true",
                        help="Generate only phase diagrams and Tm Monte Carlo CSVs; skip refitting uncertainty-weighted GPs and activity plots.")
    parser.add_argument("--pure-tm-only", action="store_true",
                        help="Propagate pure melting-temperature uncertainty only into gamma targets, then regenerate activity fits and Tm-only phase diagrams.")
    args = parser.parse_args()
    if args.phase_only and args.pure_tm_only:
        parser.error("--phase-only and --pure-tm-only cannot be combined.")
    run(args.source_run, phase_only=args.phase_only, pure_tm_only=args.pure_tm_only,
        expected_gamma_parameters=args.expected_gamma_parameters)
