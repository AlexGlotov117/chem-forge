"""Populate literature input templates from the JANNAF training workbook.

The source workbook is read-only. Literature-source fields in the destination
templates are intentionally left blank when the source does not provide them.
"""

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


def _clean_number(value):
    if pd.isna(value) or str(value).strip() in {"", "—", "-", "–"}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def populate_templates(source_path, pure_template_path, mixture_template_path):
    source_path = Path(source_path)
    pure_input = pd.read_excel(source_path, sheet_name="Pure Input")
    binary_input = pd.read_excel(source_path, sheet_name="Binary Input")

    pure_names = pure_input.set_index("Full Name", drop=False)
    required_components = set(binary_input["Chemical (1)"].dropna()) | set(
        binary_input["Chemical (2)"].dropna()
    )
    pure_rows = pure_input[pure_input["Full Name"].isin(required_components)]

    pure_book = load_workbook(pure_template_path)
    melting = pure_book["Melting Point"]
    fusion = pure_book["Enthalpy of Fusion"]
    for sheet in (melting, fusion):
        if sheet.max_row > 1:
            sheet.delete_rows(2, sheet.max_row - 1)
    for _, row in pure_rows.iterrows():
        name = str(row["Full Name"]).strip()
        smiles = str(row["SMILES"]).strip()
        melting.append([
            name, row.get("Symbol"), smiles,
            _clean_number(row.get("Melting Temperature [K]")), "K",
            _clean_number(row.get("Melting Temperature STDEV [K]")), "K", None,
        ])
        fusion.append([
            name, row.get("Symbol"), smiles,
            _clean_number(row.get("Enthalpy of Fusion [kJ/mol]")), "kJ/mol",
            _clean_number(row.get("Enthalpy of Fusion STDEV [kJ/mol]")), "kJ/mol", None,
        ])
    pure_book.save(pure_template_path)

    mixture_book = load_workbook(mixture_template_path)
    sheet = mixture_book["SLE Temperature"]
    if sheet.max_row > 1:
        sheet.delete_rows(2, sheet.max_row - 1)
    for _, row in binary_input.iterrows():
        name_1 = str(row["Chemical (1)"]).strip()
        name_2 = str(row["Chemical (2)"]).strip()
        pure_1 = pure_names.loc[name_1] if name_1 in pure_names.index else None
        pure_2 = pure_names.loc[name_2] if name_2 in pure_names.index else None
        smiles_1 = str(pure_1["SMILES"]).strip() if pure_1 is not None else ""
        smiles_2 = str(pure_2["SMILES"]).strip() if pure_2 is not None else ""
        symbols = [
            str(pure_1["Symbol"]).strip() if pure_1 is not None and pd.notna(pure_1["Symbol"]) else "",
            str(pure_2["Symbol"]).strip() if pure_2 is not None and pd.notna(pure_2["Symbol"]) else "",
        ]
        x1 = _clean_number(row["Composition (1)"])
        x2 = _clean_number(row["Composition (2)"])
        temp = _clean_number(row["Temperature"])
        sheet.append([
            f"{name_1} + {name_2}", f"{name_1};{name_2}", ";".join(symbols),
            f"{smiles_1};{smiles_2}", f"{x1};{x2}", "mole_fraction",
            temp, str(row["Temperature Unit"]).strip(), None,
            str(row["Temperature Unit"]).strip(), None,
        ])
    mixture_book.save(mixture_template_path)
    return len(pure_rows), len(binary_input), sorted(required_components - set(pure_rows["Full Name"]))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = populate_templates(
        root / "data/input/pureComponents_2026DecJANNAF_training_actual.xlsx",
        root / "data/input/pure_component_literature.xlsx",
        root / "data/input/mixture_literature.xlsx",
    )
    print(f"Imported {result[0]} pure components and {result[1]} SLE rows.")
    if result[2]:
        print("Components without pure-property rows:", ", ".join(result[2]))
