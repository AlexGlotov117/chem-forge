"""Convert literature pure-component and binary SLE data to inferred gamma.

The calculation assumes each SLE observation is in equilibrium with the
explicitly named pure-component solid and uses the ideal heat-capacity form
of the solid-liquid equilibrium equation. The resulting activity coefficient
is inferred, not directly measured.
"""

from pathlib import Path
import math

import numpy as np
import pandas as pd


R_GAS = 8.314462618  # J mol-1 K-1


def _to_kelvin(value, unit):
    value = float(value)
    unit = str(unit).strip().lower()
    if unit in {"k", "kelvin"}:
        return value
    if unit in {"degc", "°c", "c", "celsius"}:
        return value + 273.15
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def _to_j_per_mol(value, unit):
    value = float(value)
    unit = str(unit).strip().lower().replace(" ", "")
    if unit in {"j/mol", "jmol-1", "jmol^-1"}:
        return value
    if unit in {"kj/mol", "kjmol-1", "kjmol^-1"}:
        return value * 1000.0
    raise ValueError(f"Unsupported enthalpy unit: {unit!r}")


def _read_pure_properties(path):
    melting = pd.read_excel(path, sheet_name="Melting Point")
    fusion = pd.read_excel(path, sheet_name="Enthalpy of Fusion")
    required = {"Full Name", "Symbol", "SMILES", "Value",
                "Value Uncertainty", "Value Source"}
    for sheet_name, frame in (("Melting Point", melting), ("Enthalpy of Fusion", fusion)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{sheet_name} sheet is missing columns: {sorted(missing)}")

    def unit_columns(frame):
        value_unit = "Value Unit" if "Value Unit" in frame.columns else "Unit"
        uncertainty_unit = (
            "Uncertainty Unit" if "Uncertainty Unit" in frame.columns else "Unit.1"
        )
        missing = {value_unit, uncertainty_unit} - set(frame.columns)
        if missing:
            raise ValueError(f"Pure-property sheet is missing unit columns: {sorted(missing)}")
        return value_unit, uncertainty_unit

    def index_property(frame, converter):
        output = {}
        value_unit_column, uncertainty_unit_column = unit_columns(frame)
        for _, row in frame.iterrows():
            smiles = str(row["SMILES"]).strip()
            if not smiles or smiles.lower() == "nan":
                continue
            try:
                value = converter(row["Value"], row[value_unit_column])
                uncertainty = converter(row["Value Uncertainty"], row[uncertainty_unit_column])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value) and value > 0:
                output[smiles] = {
                    "value": value,
                    "uncertainty": abs(uncertainty) if np.isfinite(uncertainty) else np.nan,
                    "source": row["Value Source"],
                }
        return output

    return index_property(melting, _to_kelvin), index_property(fusion, _to_j_per_mol)


def calculate_activity_coefficients(pure_components_path, mixture_path, output_path):
    """Create a derived CSV, preserving source rows and recording exclusions."""
    melting, fusion = _read_pure_properties(pure_components_path)
    data = pd.read_excel(mixture_path, sheet_name="SLE Temperature")
    required = {
        "Mixture Name", "Component Names (ordered; ; separated)",
        "Component Symbols (ordered; ; separated)",
        "Component SMILES (ordered; ; separated)",
        "Composition (ordered mole fractions; ; separated)", "Composition Basis",
        "Value", "Value Unit", "Value Uncertainty", "Uncertainty Unit",
        "Value Source",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"SLE Temperature sheet is missing columns: {sorted(missing)}")

    # Use the interior minimum of each SLE curve as its eutectic composition.
    # The component-rich side of the eutectic is the corresponding pure-solid
    # liquidus branch. Systems whose minimum is at a sampled boundary remain
    # unresolved instead of receiving an assumed branch label.
    eutectic_by_system = {}
    for mixture_name, group in data.groupby("Mixture Name", dropna=True):
        points = []
        for source_index, row in group.iterrows():
            try:
                x1 = float(str(row["Composition (ordered mole fractions; ; separated)"]).split(";")[0])
                temperature = _to_kelvin(row["Value"], row["Value Unit"])
                points.append((source_index, x1, temperature))
            except (TypeError, ValueError):
                continue
        points.sort(key=lambda item: item[1])
        if len(points) >= 3:
            minimum_index = int(np.argmin([point[2] for point in points]))
            if 0 < minimum_index < len(points) - 1:
                eutectic_by_system[mixture_name] = points[minimum_index][1]

    records = []
    for row_number, row in data.iterrows():
        record = row.to_dict()
        record["Source Row"] = row_number + 2
        try:
            names = [x.strip() for x in str(row["Component Names (ordered; ; separated)"]).split(";")]
            symbols = [x.strip() for x in str(row["Component Symbols (ordered; ; separated)"]).split(";")]
            smiles = [x.strip() for x in str(row["Component SMILES (ordered; ; separated)"]).split(";")]
            fractions = [float(x.strip()) for x in str(row["Composition (ordered mole fractions; ; separated)"]).split(";")]
            if not (len(names) == len(symbols) == len(smiles) == len(fractions) == 2):
                raise ValueError("MVP requires exactly two ordered components.")
            if not np.isclose(sum(fractions), 1.0, atol=1e-6) or min(fractions) < 0:
                raise ValueError("Mole fractions must be nonnegative and sum to 1.")
            if str(row["Composition Basis"]).strip().lower() != "mole_fraction":
                raise ValueError("Composition Basis must be 'mole_fraction'.")
            if any(not item for item in smiles):
                record["Processing Status"] = "missing_component_smiles"
                record["Processing Note"] = "A mixture component has no SMILES in the source workbook."
                records.append(record)
                continue
            eutectic_x1 = eutectic_by_system.get(row["Mixture Name"])
            if eutectic_x1 is None:
                record["Processing Status"] = "unresolved_eutectic_branch"
                record["Processing Note"] = "The sampled SLE minimum is at a composition boundary; branch assignment is unresolved."
                records.append(record)
                continue
            if np.isclose(fractions[0], eutectic_x1, atol=1e-10):
                record["Processing Status"] = "eutectic_point_unassigned"
                record["Processing Note"] = "The eutectic point is shared by both solid branches and was not assigned to either GP target."
                records.append(record)
                continue
            t_kelvin = _to_kelvin(row["Value"], row["Value Unit"])
            t_unc = abs(float(row["Value Uncertainty"]))
            pure_values = [(melting.get(component), fusion.get(component)) for component in smiles]
            if any(tm is None or hfus is None for tm, hfus in pure_values):
                record["Processing Status"] = "missing_pure_property"
                record["Processing Note"] = "At least one component lacks a melting point or enthalpy of fusion; mixture excluded."
                records.append(record)
                continue
            component_index = 0 if fractions[0] > eutectic_x1 else 1
            x_i = fractions[component_index]
            tm, hfus = pure_values[component_index]
            if x_i <= 0 or t_kelvin <= 0 or tm["value"] <= 0:
                raise ValueError("Temperature and branch-component mole fraction must be positive.")
            ln_gamma = hfus["value"] / R_GAS * (1.0 / tm["value"] - 1.0 / t_kelvin) - math.log(x_i)
            gamma = math.exp(ln_gamma)
            terms = []
            if np.isfinite(hfus["uncertainty"]):
                terms.append(((1.0 / tm["value"] - 1.0 / t_kelvin) / R_GAS * hfus["uncertainty"]) ** 2)
            if np.isfinite(tm["uncertainty"]):
                terms.append((hfus["value"] / (R_GAS * tm["value"] ** 2) * tm["uncertainty"]) ** 2)
            if np.isfinite(t_unc):
                terms.append((hfus["value"] / (R_GAS * t_kelvin ** 2) * t_unc) ** 2)
            ln_gamma_unc = math.sqrt(sum(terms)) if terms else np.nan
            record.update({
                "Solid Component Name": names[component_index],
                "Solid Component Symbol": symbols[component_index],
                "Solid Component Index (zero-based)": component_index,
                "Solid Component Mole Fraction": x_i,
                "Temperature [K]": t_kelvin,
                "gamma": gamma,
                "ln_gamma": ln_gamma,
                "gamma Uncertainty (first-order)": gamma * ln_gamma_unc if np.isfinite(ln_gamma_unc) else np.nan,
                "ln_gamma Uncertainty": ln_gamma_unc,
                "Pure Melting Point [K]": tm["value"],
                "Pure Melting Point Uncertainty [K]": tm["uncertainty"],
                "Pure Enthalpy of Fusion [J/mol]": hfus["value"],
                "Pure Enthalpy of Fusion Uncertainty [J/mol]": hfus["uncertainty"],
                "Pure Property Sources": f"Tm={tm['source']}; Hfus={hfus['source']}",
                "Estimated Eutectic Mole Fraction Component 1": eutectic_x1,
                "Branch Assignment Rule": "component 1 solid for x1 > estimated eutectic x1; component 2 solid for x1 < estimated eutectic x1",
                "Processing Status": "calculated_inferred_gamma",
                "Processing Note": "Inferred from SLE using branch side of sampled interior minimum; constant fusion enthalpy, no heat-capacity correction.",
            })
        except (ValueError, TypeError, OverflowError) as exc:
            record["Processing Status"] = "invalid_input"
            record["Processing Note"] = str(exc)
        records.append(record)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False)
    return output


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    calculate_activity_coefficients(
        root / "data/input/pure_component_literature.xlsx",
        root / "data/input/mixture_literature.xlsx",
        root / "data/output/activity_coefficient_training_data.csv",
    )
