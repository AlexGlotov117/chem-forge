"""Build a traceable workbook with one averaged row per pure-property identity.

The source workbook is read-only. Distinct literature records for the same
chemical and property are converted to K or kJ/mol and averaged. Exact
duplicate rows are counted in the audit sheet but do not receive extra weight.
For multi-source means, source-reported uncertainties are not averaged; the
between-source sample standard deviation is recorded separately as descriptive
spread, not measurement uncertainty.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_processing.calculate_activity_coefficients import _to_j_per_mol, _to_kelvin


PROPERTY_SHEETS = {
    "Melting Point": (_to_kelvin, "K"),
    "Enthalpy of Fusion": (lambda value, unit: _to_j_per_mol(value, unit) / 1000.0, "kJ/mol"),
}


def _unit_columns(frame):
    value_unit = "Value Unit" if "Value Unit" in frame.columns else "Unit"
    uncertainty_unit = (
        "Uncertainty Unit" if "Uncertainty Unit" in frame.columns else "Unit.1"
    )
    missing = {value_unit, uncertainty_unit} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing unit columns: {sorted(missing)}")
    return value_unit, uncertainty_unit


def _convert_optional(value, unit, converter):
    if pd.isna(value) or str(value).strip() in {"", "-", "—"}:
        return np.nan
    try:
        return float(converter(value, unit))
    except (TypeError, ValueError):
        return np.nan


def _metadata_value(frame, column):
    if column not in frame.columns:
        return ""
    values = [str(value).strip() for value in frame[column]
              if pd.notna(value) and str(value).strip() not in {"", "nan", "-"}]
    unique = list(dict.fromkeys(values))
    if len(unique) > 1:
        raise ValueError(f"Conflicting {column} values in one chemical group: {unique}")
    return unique[0] if unique else ""


def _build_property_sheet(source, sheet_name, converter, canonical_unit):
    frame = pd.read_excel(source, sheet_name=sheet_name)
    required = {"Full Name", "Symbol", "SMILES", "Value", "Value Uncertainty", "Value Source"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{sheet_name} is missing columns: {sorted(missing)}")
    value_unit_column, uncertainty_unit_column = _unit_columns(frame)
    working = frame.copy()
    working["_canonical_value"] = [
        _convert_optional(value, unit, converter)
        for value, unit in zip(working["Value"], working[value_unit_column])
    ]
    working["_canonical_uncertainty"] = [
        _convert_optional(value, unit, converter)
        for value, unit in zip(working["Value Uncertainty"], working[uncertainty_unit_column])
    ]
    working["_name_key"] = working["Full Name"].astype(str).str.strip().str.casefold()

    consolidated = []
    source_records = []
    for _, row in working.iterrows():
        source_records.append({
            "Property Sheet": sheet_name,
            "Full Name": str(row["Full Name"]).strip(),
            "Symbol": row["Symbol"],
            "SMILES": row["SMILES"],
            "Original Value": row["Value"],
            "Original Value Unit": row[value_unit_column],
            "Original Value Uncertainty": row["Value Uncertainty"],
            "Original Uncertainty Unit": row[uncertainty_unit_column],
            "Value Converted to Canonical Unit": row["_canonical_value"],
            "Uncertainty Converted to Canonical Unit": row["_canonical_uncertainty"],
            "Canonical Unit": canonical_unit,
            "Value Source": row["Value Source"],
        })

    for name_key, group in working.groupby("_name_key", sort=True, dropna=False):
        numeric_group = group[group["_canonical_value"].notna()].copy()
        if numeric_group.empty:
            display_name = str(group["Full Name"].iloc[0]).strip()
            symbol = _metadata_value(group, "Symbol")
            smiles = _metadata_value(group, "SMILES")
            source_names = list(dict.fromkeys(
                str(value).strip() for value in group["Value Source"]
                if pd.notna(value) and str(value).strip()
            ))
            record_lines = ["No numerical value — {}".format(source)
                            for source in source_names]
            consolidated.append({
                "Full Name": display_name,
                "Symbol": symbol,
                "SMILES": smiles,
                "Value": np.nan,
                "Unit": canonical_unit,
                "Value Uncertainty": np.nan,
                "Unit.1": "",
                "Value Source": " | ".join(source_names),
                "Aggregation Method": "No numerical literature value; source notes retained",
                "Distinct Literature Records": 0,
                "Original Spreadsheet Rows": int(len(group)),
                "Between-Source Sample SD": np.nan,
                "Between-Source SD Unit": "",
                "Uncertainty Note": "No numeric property value is available.",
                "Contributing Records": "\n".join(record_lines),
            })
            continue
        # Exact repeated spreadsheet rows must not weight a source twice.
        dedupe_columns = ["_canonical_value", "_canonical_uncertainty", "Value Source"]
        unique = numeric_group.drop_duplicates(subset=dedupe_columns, keep="first")
        display_name = str(unique["Full Name"].iloc[0]).strip()
        symbol = _metadata_value(unique, "Symbol")
        smiles = _metadata_value(unique, "SMILES")
        if not smiles:
            raise ValueError(f"No SMILES recorded for {display_name!r} in {sheet_name}.")
        values = unique["_canonical_value"].to_numpy(float)
        mean_value = float(np.mean(values))
        between_source_sd = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
        multi_source = len(unique) > 1

        record_lines = []
        source_names = []
        for _, row in unique.iterrows():
            source_text = str(row["Value Source"]).strip() if pd.notna(row["Value Source"]) else "Source not supplied"
            raw_value = "{} {}".format(row["Value"], row[value_unit_column])
            raw_uncertainty = row["Value Uncertainty"]
            if pd.notna(raw_uncertainty) and str(raw_uncertainty).strip() not in {"", "-", "—"}:
                raw_value += " ± {} {}".format(raw_uncertainty, row[uncertainty_unit_column])
            record_lines.append("{} — {}".format(raw_value, source_text))
            source_names.append(source_text)
        if multi_source:
            # Leave source-specific measurement uncertainty blank: an average
            # of reported uncertainties is not the uncertainty of this mean.
            value_uncertainty = np.nan
            uncertainty_unit = ""
            aggregation_method = "Arithmetic mean across distinct literature records"
            uncertainty_note = (
                "Blank: source uncertainties were not averaged. Between-source SD is "
                "descriptive and is not a measurement uncertainty."
            )
        else:
            value_uncertainty = unique["_canonical_uncertainty"].iloc[0]
            uncertainty_unit = canonical_unit if np.isfinite(value_uncertainty) else ""
            aggregation_method = "Single distinct literature record; value retained"
            uncertainty_note = "Retained from the source when reported."

        consolidated.append({
            "Full Name": display_name,
            "Symbol": symbol,
            "SMILES": smiles,
            "Value": mean_value,
            "Unit": canonical_unit,
            "Value Uncertainty": value_uncertainty,
            "Unit.1": uncertainty_unit,
            "Value Source": " | ".join(source_names),
            "Aggregation Method": aggregation_method,
            "Distinct Literature Records": int(len(unique)),
            "Original Spreadsheet Rows": int(len(group)),
            "Between-Source Sample SD": between_source_sd,
            "Between-Source SD Unit": canonical_unit if multi_source else "",
            "Uncertainty Note": uncertainty_note,
            "Contributing Records": "\n".join(record_lines),
        })

    return pd.DataFrame(consolidated), pd.DataFrame(source_records)


def build_averaged_workbook(source, output):
    property_outputs = {}
    source_records = []
    summary = []
    for sheet_name, (converter, canonical_unit) in PROPERTY_SHEETS.items():
        aggregated, records = _build_property_sheet(
            source, sheet_name, converter, canonical_unit)
        property_outputs[sheet_name] = aggregated
        source_records.append(records)
        for _, row in aggregated.iterrows():
            summary.append({
                "Property Sheet": sheet_name,
                "Full Name": row["Full Name"],
                "Value": row["Value"],
                "Unit": row["Unit"],
                "Distinct Literature Records": row["Distinct Literature Records"],
                "Between-Source Sample SD": row["Between-Source Sample SD"],
                "Between-Source SD Unit": row["Between-Source SD Unit"],
                "Value Source": row["Value Source"],
            })
    all_records = pd.concat(source_records, ignore_index=True)
    summary_frame = pd.DataFrame(summary)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, aggregated in property_outputs.items():
            aggregated.to_excel(writer, sheet_name=sheet_name, index=False)
        all_records.to_excel(writer, sheet_name="Original Source Records", index=False)
        summary_frame.to_excel(writer, sheet_name="Aggregation Summary", index=False)
    return property_outputs, summary_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT / "data/input/pure_component_literature.xlsx")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/input/pure_component_literature_averaged.xlsx")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    property_outputs, summary = build_averaged_workbook(args.source, args.output)
    print("Wrote", args.output)
    for sheet_name, frame in property_outputs.items():
        print(sheet_name, "components:", len(frame),
              "averaged from multiple records:",
              int(frame["Distinct Literature Records"].gt(1).sum()))
    print("Source records:", len(pd.read_excel(args.output, sheet_name="Original Source Records")))


if __name__ == "__main__":
    main()
