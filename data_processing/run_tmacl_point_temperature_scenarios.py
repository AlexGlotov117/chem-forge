"""Run the two user-requested TMACl training-point and temperature scenarios."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_processing.analyze_component_specific_partner_gp import run


if __name__ == "__main__":
    run(omit_first_two_teacl=True, include_tmacl_temperature=True,
        scenario_label="omit_TEACl_first_two_xT_SMILES")
    run(omit_first_two_teacl=True, include_tmacl_temperature=False,
        scenario_label="omit_TEACl_first_two_x_SMILES")
