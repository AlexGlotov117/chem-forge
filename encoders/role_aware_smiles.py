"""SMILES descriptors ordered by the solid branch, independent of workbook order."""

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from sklearn.preprocessing import MinMaxScaler

from encoders.component_descriptor_selection import select_component_descriptors


FEATURE_NAMES = (
    [f"Morgan radius-2 bit {index}" for index in range(1024)]
    + ["Exact molecular weight / 500", "TPSA / 200", "H-bond donors / 10",
       "H-bond acceptors / 10", "Rotatable bonds / 20", "Formal charge / 2",
       "Heavy atoms / 50"]
)


def canonical_smiles(smiles):
    molecule = Chem.MolFromSmiles(str(smiles).strip())
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(molecule, canonical=True)


def describe_smiles(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    fingerprint = AllChem.GetMorganGenerator(
        radius=2, fpSize=1024, includeChirality=True).GetFingerprint(molecule)
    bits = np.zeros(1024, dtype=float)
    DataStructs.ConvertToNumpyArray(fingerprint, bits)
    scalar = np.asarray([
        Descriptors.ExactMolWt(molecule) / 500.0,
        Descriptors.TPSA(molecule) / 200.0,
        rdMolDescriptors.CalcNumHBD(molecule) / 10.0,
        rdMolDescriptors.CalcNumHBA(molecule) / 10.0,
        rdMolDescriptors.CalcNumRotatableBonds(molecule) / 20.0,
        Chem.GetFormalCharge(molecule) / 2.0,
        Descriptors.HeavyAtomCount(molecule) / 50.0,
    ])
    return np.r_[bits, scalar]


def select_role_descriptors(training, descriptors, max_features=8):
    """Select one feature set for either chemical role using training targets only."""
    role_descriptors = np.vstack([
        descriptors[smiles]
        for solid, partner in zip(training["solid_smiles"], training["partner_smiles"])
        for smiles in (solid, partner)
    ])
    targets = np.repeat(training["gamma"].to_numpy(float), 2)
    chosen, record = select_component_descriptors(
        role_descriptors, targets, np.ones(len(targets), dtype=bool), FEATURE_NAMES,
        variance_threshold=0.01, correlation_threshold=0.99,
        mi_threshold=1e-4, mi_scope="acquired_only", max_features=max_features)
    if not len(chosen):
        raise ValueError("No descriptors passed variance, collinearity, and mutual-information filters.")
    record["selection_rows"] = "Each observed training target is paired with both the solid and partner descriptor vectors; no virtual endpoints or held-out targets enter selection."
    record["same_features_for_both_roles"] = True
    return chosen, record


def encode_rows(frame, descriptors, chosen):
    solid = np.vstack([descriptors[smiles][chosen] for smiles in frame["solid_smiles"]])
    partner = np.vstack([descriptors[smiles][chosen] for smiles in frame["partner_smiles"]])
    x_i = frame["x_i"].to_numpy(float)
    # At x_i=1 the partner is absent. This makes one set of pure endpoints per
    # solid chemical valid across every mixture containing that chemical.
    partner *= (1.0 - x_i[:, None])
    return np.column_stack((x_i, frame["T_K"].to_numpy(float), solid, partner))


class RoleAwareScaler:
    """Scale x,T as before and give the descriptor block unit RMS scale."""

    def fit(self, values):
        values = np.asarray(values, dtype=float)
        self.base = MinMaxScaler(feature_range=(-1, 1)).fit(values[:, :2])
        self.chemistry = MinMaxScaler(feature_range=(-1, 1)).fit(values[:, 2:])
        self.chemistry_width = values.shape[1] - 2
        return self

    def transform(self, values):
        values = np.asarray(values, dtype=float)
        return np.column_stack((self.base.transform(values[:, :2]),
                                self.chemistry.transform(values[:, 2:]) /
                                np.sqrt(self.chemistry_width)))
