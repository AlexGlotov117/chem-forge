"""A predeclared scalar partner descriptor; no target-based selection."""
from functools import lru_cache
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen


@lru_cache(maxsize=None)
def partner_refractivity(smiles):
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f'Invalid partner SMILES: {smiles!r}')
    return float(Crippen.MolMR(molecule))


def descriptor_record():
    return {
        'name': 'Wildman-Crippen calculated molar refractivity',
        'units': 'cm^3/mol (calculated descriptor, not a measurement)',
        'implementation': 'rdkit.Chem.Crippen.MolMR, default implicit-H handling',
        'rdkit_version': rdBase.rdkitVersion,
        'source': 'Recorded complete partner SMILES, including counterions',
        'selection': 'Fixed before fitting; no evaluation-target-based descriptor selection',
        'rationale': 'Scalar structural size/polarizability proxy; chemistry organizes sharing',
        'limitations': 'Fragment-additive approximation, especially limited for salts; not a measured interaction parameter. Scalar collisions and missing hydrogen-bond specificity remain possible.',
        'documentation': 'https://www.rdkit.org/docs/source/rdkit.Chem.Crippen.html',
    }
