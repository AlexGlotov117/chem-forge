"""Freeze existing observation and chemical-system roles for hybrid GP--NRTL.

This exporter fits no model, reassigns no branch, and creates no new split.
All paths are anchored to Eutectics rather than the desktop working directory.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'data/output/20261203/hybrid_gp_nrtl/01_temperature_gp'
LOCAL=ROOT/'data/output/20261203/fixed_property_code11_nrtl/inputs'
TRANSFER=ROOT/'data/output/20261201/mixture_generalization_191815'
SPARSE=ROOT/'data/output/20261125/sle_gp_stages_073903_404443/training_data.csv'
NOISE=ROOT/'data/output/20261202/source_only_uncertainty_comparison/inputs/retained_mixture_uncertainty_policy.csv'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_write(path,text):
    """Idempotent output creation; a changed frozen export needs another folder."""
    if path.exists() and path.read_text(encoding='utf-8')!=text:
        raise ValueError('Existing frozen input differs; use a new output directory: '+str(path))
    if not path.exists():path.write_text(text,encoding='utf-8')


def csv_write(path,frame):
    frozen_write(path,frame.to_csv(index=False))


def prepare(output):
    base=Path(output).resolve()
    if ROOT not in base.parents:raise ValueError('Hybrid outputs must stay inside Eutectics')
    folder=base/'inputs';folder.mkdir(parents=True,exist_ok=True)
    files=[LOCAL/'retained_observations.csv',LOCAL/'fixed_pure_properties.csv',LOCAL/'excluded_minima.csv',
        TRANSFER/'protocol.json',TRANSFER/'inputs/mixture_quality_and_split.csv',SPARSE,NOISE,
        ROOT/'data/input/mixture_literature.xlsx',ROOT/'data/input/pure_component_literature.xlsx',
        ROOT/'data/input/pure_component_literature_averaged.xlsx']
    hashes={str(path.relative_to(ROOT)):digest(path) for path in files}
    protocol=json.loads((TRANSFER/'protocol.json').read_text())
    observations=pd.read_csv(LOCAL/'retained_observations.csv')
    pure=pd.read_csv(LOCAL/'fixed_pure_properties.csv')
    excluded=pd.read_csv(LOCAL/'excluded_minima.csv')
    roles=pd.read_csv(TRANSFER/'inputs/mixture_quality_and_split.csv')
    selection=pd.read_csv(SPARSE)
    noise=pd.read_csv(NOISE)
    for frame in [observations,excluded,noise]:frame['source_row']=frame.source_row.astype(int)
    observations['component_index']=observations.component_index.astype(int)
    keys=['system','source_row','component_index']
    if observations.duplicated(keys).any():raise ValueError('Duplicate observation identity')
    if roles.system.duplicated().any():raise ValueError('Duplicate system role')
    rolemap=dict(zip(roles.system,roles.role))
    if not set(observations.system)<=set(rolemap):raise ValueError('Unknown chemical-system role')
    for field,value in [('train','train'),('validation','validation'),('primary_test','primary_test'),
            ('cold_component_challenge','cold_component_challenge'),('conditional_property_challenge','conditional_property_challenge'),
            ('legacy_external_challenge','legacy_external_challenge')]:
        if set(protocol.get(field,[]))!=set(roles[roles.role.eq(value)].system):
            raise ValueError('Frozen protocol/role-table mismatch: '+field)
    chosen=selection[selection.data_role.eq('training_observation')].copy()
    chosen['source_row']=chosen['Source Row'].astype(int);chosen['component_index']=chosen.component_index.astype(int)
    selected=set(zip(chosen.system,chosen.source_row,chosen.component_index))
    observations['role']=observations.system.map(rolemap)
    observations['sparse_train']=[tuple(row) in selected for row in observations[keys].itertuples(index=False,name=None)]
    observations['sparse_composition_role']=np.where(observations.sparse_train,'training_composition','heldout_composition')
    observations['stage1_use']=observations.role.isin(['train','validation'])
    observations['stage1_cohort']=observations.role.map({'train':'development_train','validation':'development_validation'}).fillna('not_in_stage1')
    observations['stage1_sparse_fit']=observations.stage1_use&observations.sparse_train
    observations['stage1_composition_test']=observations.stage1_use&~observations.sparse_train
    observations['stage2_training']=observations.role.eq('train')
    observations['stage2_validation']=observations.role.eq('validation')
    observations['stage2_primary_test']=observations.role.eq('primary_test')
    if observations.role.eq('legacy_external_challenge').any():raise ValueError('Reserved legacy holdout entered retained local observations')
    if observations.heldout_system.astype(bool).any():raise ValueError('A reserved legacy holdout is marked for local fitting')
    if set(zip(observations.system,observations.source_row))&set(zip(excluded.system,excluded.source_row)):
        raise ValueError('Excluded minimum entered retained observations')
    if len(observations)!=253 or observations.system.nunique()!=30 or int(observations.sparse_train.sum())!=120:
        raise ValueError('Retained/sparse observation contract changed')
    branch_counts=observations.groupby(['system','component_index']).sparse_train.sum()
    if not branch_counts.eq(2).all():raise ValueError('Historical two-point branch selection changed')
    noise=noise.merge(observations[keys+['role','stage1_use']],on=['system','source_row'],how='inner',validate='one_to_one')
    noise=noise.rename(columns={'component_index':'component_index'})
    if len(noise)!=len(observations):raise ValueError('Uncertainty metadata coverage differs')
    lookup=observations.set_index(['system','source_row']).T_K
    expected=np.array([lookup.loc[(row.system,row.source_row)] for row in noise.itertuples()])
    if not np.allclose(noise.T_K.to_numpy(),expected,rtol=0,atol=1e-6):raise ValueError('Observation temperature/source uncertainty mismatch')
    # These are distinct: missing source SD stays NaN, while propagation keeps that
    # input conditional and therefore uses a zero perturbation magnitude.
    noise['physical_source_sd_K']=noise.reported_model_sd_K
    noise['physical_sd_available']=noise.reported_model_sd_K.notna()
    noise['conditional_perturbation_sd_K']=noise.reported_model_sd_K.fillna(0.)
    noise['numerical_temperature_tolerance_K']=.1
    noise['additional_assumed_sd_K']=0.
    noise['fitting_scale_with_numerical_tolerance_K']=np.sqrt(noise.conditional_perturbation_sd_K**2+.1**2)
    noise['numerical_tolerance_is_physical_uncertainty']=False
    noise['numerical_tolerance_is_sampled']=False
    noise['missing_source_policy']='No physical variance assigned; conditionally fixed during source propagation'
    # Drop old comparison weights and old artificial-noise scales to prevent
    # accidental reuse by a new likelihood; their originals remain immutable.
    drop=['old_fitting_scale_K','source_only_vs_old_relative_weight','source_only_fitting_scale_K']
    noise=noise.drop(columns=[c for c in drop if c in noise])
    counts=observations.groupby('system').agg(retained_observations=('source_row','size'),sparse_training_observations=('sparse_train','sum'))
    roles=roles.merge(counts,on='system',how='left',validate='one_to_one')
    for c in ['retained_observations','sparse_training_observations']:roles[c]=roles[c].fillna(0).astype(int)
    roles['retained_composition_test_observations']=roles.retained_observations-roles.sparse_training_observations
    roles['stage1_use']=roles.role.isin(['train','validation'])
    roles['retained_in_local_observation_export']=roles.retained_observations.gt(0)
    roles['stage2_training']=roles.role.eq('train');roles['stage2_validation']=roles.role.eq('validation');roles['stage2_primary_test']=roles.role.eq('primary_test')
    excluded['role']=excluded.system.map(rolemap);excluded['used_in_fit']=False
    excluded['solid_assignment']='unassigned; no direct gamma label'
    rolecounts=[]
    for role,g in observations.groupby('role',sort=True):
        rolecounts.append(dict(role=role,mixtures=int(g.system.nunique()),retained_observations=len(g),sparse_training_observations=int(g.sparse_train.sum()),composition_heldout_observations=int((~g.sparse_train).sum())))
    metadata=dict(study_date_local='2026-12-03',export_version=1,
        authoritative_frozen_protocol=str((TRANSFER/'protocol.json').relative_to(ROOT)),
        prior_protocol_sha256=hashes[str((TRANSFER/'protocol.json').relative_to(ROOT))],source_hashes=hashes,
        observation_identity=keys,component_order='x1 is stored component-1 mole fraction; component_index 0 uses x_i=x1, index 1 uses x_i=1-x1',
        retained_observations=len(observations),retained_mixtures=int(observations.system.nunique()),pure_compounds=len(pure),excluded_minima=len(excluded),
        sparse_training_observations=int(observations.sparse_train.sum()),composition_heldout_observations=int((~observations.sparse_train).sum()),role_counts=rolecounts,
        stage1=dict(mixtures=int(observations[observations.stage1_use].system.nunique()),retained_observations=int(observations.stage1_use.sum()),sparse_fit_observations=int(observations.stage1_sparse_fit.sum()),composition_test_observations=int(observations.stage1_composition_test.sum()),
            training_system_role='14 frozen training mixtures:119 retained rows,56 sparse train,63 composition-heldout',
            validation_system_role='3 frozen validation mixtures:25 retained rows,12 sparse train,13 composition-heldout',
            caution='A local sparse fit within a validation or test mixture consumes target-mixture labels and is not zero-shot transfer'),
        stage2=dict(training_systems=protocol['train'],validation_systems=protocol['validation'],primary_test_systems=protocol['primary_test'],
            fit_data='Use every retained row of the14 training mixtures (119); validation25 rows only for model selection; primary34 rows untouched until configuration locked',
            final_refit='After locking configuration, training+validation refit is allowed before one final matched retrospective primary evaluation'),
        reserved_legacy_system=protocol['legacy_external_challenge'],legacy_system_observations_in_export=0,
        no_new_branch_assignment=True,minima_used_in_fitting=False,
        sparse_selection='Preserved original two points nearest observed branch-composition midpoint; exact Source Row matches, not newly selected by model outcomes',
        leakage_caveat='Historical branch assignments and eligibility used full data; selected x coverage is retrospective/transductive. Outer systems were historically examined; this is not a pristine prospective blind test.',
        source_uncertainty='Only supplied source pure-property spreads and reported mixture scales; missing source SD remains unassigned and conditionally fixed. Preserve shared compound draws across mixtures/methods.',
        reported_temperature_proxy='u(T)<1K represented as Gaussian SD=1K; other reported numeric uncertainty has unspecified coverage and retains earlier SD interpretation',
        numerical_temperature_tolerance_K=.1,numerical_tolerance_is_physical_uncertainty=False,numerical_tolerance_is_sampled=False,additional_assumed_mixture_sd_K=0.,
        pure_property_provenance='Some supplied fusion estimates are SLE-derived; source fields and citations unchanged. Given properties do not establish independent measurements.',
        older_transfer_minimum_policy='Older transfer study included training-only unknown minima; this export preserves latest30 minimum exclusions, so old scores are contextual unless recomputed on this row contract',
        target_temperature_leakage='Direct GP(x,T) and hybrid GP(T) must solve SLE for unknown prediction T; actual heldout T cannot be used as a prediction feature or root-selection guide',
        exports=['observations.csv','pure_properties.csv','source_uncertainty.csv','frozen_roles.csv','excluded_minima.csv','metadata.json'])
    csv_write(folder/'observations.csv',observations.sort_values(['system','source_row']))
    # Keep the selected source property values and provenance exactly as exported.
    frozen_write(folder/'pure_properties.csv',(LOCAL/'fixed_pure_properties.csv').read_text(encoding='utf-8'))
    csv_write(folder/'source_uncertainty.csv',noise.sort_values(['system','source_row']))
    csv_write(folder/'frozen_roles.csv',roles.sort_values('system'))
    csv_write(folder/'excluded_minima.csv',excluded.sort_values(['system','source_row']))
    if {str(path.relative_to(ROOT)):digest(path) for path in files}!=hashes:raise ValueError('A protected source changed during export')
    metadata['protected_sources_unchanged']=True
    frozen_write(folder/'metadata.json',json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:metadata[k] for k in ['retained_observations','retained_mixtures','pure_compounds','excluded_minima','sparse_training_observations','composition_heldout_observations','role_counts']},indent=2),flush=True)
    print('FROZEN INPUTS',folder,flush=True)
    return metadata


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT,help='Stage output directory; inputs/ is created beneath it')
    args=parser.parse_args();prepare(args.output)


if __name__=='__main__':main()
