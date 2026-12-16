"""One fixed partner descriptor for primary-compound SLE GPs."""
from functools import lru_cache
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors


@lru_cache(maxsize=None)
def partner_molar_mass(smiles):
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f'Invalid partner SMILES: {smiles!r}')
    # Average formula-unit molar mass: all disconnected fragments/counterions included.
    return float(Descriptors.MolWt(molecule))


def descriptor_record():
    return {'name': 'partner_molar_mass', 'units': 'g/mol', 'implementation': 'RDKit Descriptors.MolWt',
            'rdkit_version': rdBase.rdkitVersion, 'source': 'Recorded partner_smiles; all fragments included',
            'selection': 'Fixed a priori, no target-based descriptor selection',
            'limitations': 'One scalar cannot uniquely encode chemistry; isomers and near-equal masses may be indistinguishable.'}
