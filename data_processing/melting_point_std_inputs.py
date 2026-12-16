"""Read supported multi-record melting-point SDs without altering workbooks."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import norm, qmc

ROOT = Path(__file__).resolve().parents[1]
AVERAGED = ROOT/'data/input/pure_component_literature_averaged.xlsx'
RAW = ROOT/'data/input/pure_component_literature.xlsx'


def temperature_delta_kelvin(value, unit):
    value = float(value)
    if str(unit).strip().casefold() not in {'k','kelvin','c','degc','°c','celsius'}:
        raise ValueError('Unsupported temperature-difference unit: '+str(unit))
    return value  # A Celsius interval equals a kelvin interval; no 273.15 offset.


def catalog(averaged=AVERAGED, raw=RAW):
    table = pd.read_excel(averaged, sheet_name='Melting Point')
    original = pd.read_excel(raw, sheet_name='Melting Point')
    records = []
    for index, row in table.iterrows():
        name = str(row['Full Name']).strip()
        sources = original[original['Full Name'].astype(str).str.strip().str.casefold().eq(name.casefold())]
        numeric = pd.to_numeric(sources['Value'], errors='coerce').notna()
        source_count = sources.loc[numeric, 'Value Source'].dropna().astype(str).str.strip().nunique()
        count = int(row['Distinct Literature Records'])
        sd = pd.to_numeric(pd.Series([row['Between-Source Sample SD']]), errors='coerce').iloc[0]
        mean = pd.to_numeric(pd.Series([row['Value']]), errors='coerce').iloc[0]
        reason = 'eligible_multi_record_literature_spread'
        if count < 2 or source_count < 2:
            reason = 'excluded_single_or_no_numeric_source_record'
        elif not np.isfinite(sd):
            reason = 'excluded_no_recorded_sample_SD'
        elif sd < 0:
            reason = 'excluded_invalid_negative_SD'
        elif not np.isfinite(mean) or mean <= 0:
            reason = 'excluded_invalid_mean'
        try:
            sd_K = temperature_delta_kelvin(sd, row['Between-Source SD Unit']) if np.isfinite(sd) else np.nan
        except ValueError:
            sd_K, reason = np.nan, 'excluded_unsupported_SD_unit'
        records.append({'component_name':name, 'name_key':name.casefold(),
            'SMILES':row['SMILES'], 'literature_mean_Tm_K':float(mean) if np.isfinite(mean) else np.nan,
            'recorded_between_source_SD_K':sd_K,
            'Tm_std_K':sd_K if reason=='eligible_multi_record_literature_spread' else np.nan,
            'eligible':reason=='eligible_multi_record_literature_spread', 'status':reason,
            'n_distinct_literature_records':count, 'n_distinct_numeric_source_strings':int(source_count),
            'source_workbook':str(Path(averaged).relative_to(ROOT)), 'source_sheet':'Melting Point',
            'source_excel_row':index+2, 'mean_cell':'D'+str(index+2),
            'sd_cell':'L'+str(index+2), 'record_count_cell':'J'+str(index+2),
            'source_citations':row['Value Source'],
            'interpretation':'Between-source sample spread, not measurement SD or standard error of the mean'})
    return pd.DataFrame(records)


def attach(properties, source_catalog):
    lookup = source_catalog.set_index('name_key').to_dict('index')
    rows = []
    for _, prop in properties.iterrows():
        item = prop.to_dict()
        source = lookup.get(str(prop.component_name).strip().casefold())
        item.update(Tm_std_K=np.nan, Tm_std_applied=False, Tm_std_status='excluded_no_catalog_entry')
        if source:
            item.update(n_Tm_literature_records=source['n_distinct_literature_records'],
                        Tm_SD_source_cell=source['sd_cell'], Tm_SD_source_workbook=source['source_workbook'])
            item['Tm_std_status'] = source['status']
            if source['eligible']:
                if prop.Tm_source_type != 'literature':
                    item['Tm_std_status'] = 'excluded_selected_Tm_is_not_literature'
                elif not np.isclose(prop.Tm_K, source['literature_mean_Tm_K'], rtol=0, atol=1e-6):
                    item['Tm_std_status'] = 'excluded_selected_mean_differs_from_SD_catalog_mean'
                else:
                    item.update(Tm_std_K=source['Tm_std_K'], Tm_std_applied=True,
                                Tm_std_status='applied_between_source_property_spread')
        rows.append(item)
    return pd.DataFrame(rows)


def draws(attached_properties, count=512, seed=20261130):
    eligible = attached_properties[attached_properties.Tm_std_applied].drop_duplicates('component_name').sort_values('component_name')
    normal_scores = norm.ppf(qmc.LatinHypercube(d=len(eligible), seed=seed).random(count))
    values, metadata = {}, []
    for column, (_, row) in enumerate(eligible.iterrows()):
        mean, sd = float(row.Tm_K), float(row.Tm_std_K)
        log_variance = np.log1p((sd/mean)**2)
        samples = np.exp(np.log(mean)-.5*log_variance+np.sqrt(log_variance)*normal_scores[:,column])
        values[row.component_name] = samples
        metadata.append({'component_name':row.component_name, 'assigned_mean_K':mean,
            'assigned_SD_K':sd, 'sample_mean_K':float(samples.mean()), 'sample_SD_K':float(samples.std(ddof=1)),
            'relative_SD':sd/mean, 'distribution':'Lognormal matched to recorded arithmetic mean and SD',
            'role':'Shared across every partner/model/budget for this compound; other compounds independently sampled'})
    return values, pd.DataFrame(metadata)


def source_hashes():
    return {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (RAW,AVERAGED)}


def annotate_inferred_targets(observations, properties):
    from models.melting_point_uncertainty import inverse_temperature_moments
    from data_processing.calculate_activity_coefficients import R_GAS
    lookup={(row.system,int(row.component_index)):row._asdict() for row in properties.itertuples(index=False)}
    result=[]
    for _,row in observations.iterrows():
        record=row.to_dict()
        prop=lookup[(row.system,int(row.component_index))]
        record.update(Tm_K=prop['Tm_K'],Tm_std_K=prop['Tm_std_K'],
            Tm_std_applied=prop['Tm_std_applied'],Tm_std_status=prop['Tm_std_status'],
            ln_gamma_Tm_SD=np.nan,ln_gamma_Tm_SD_first_order=np.nan,
            ln_gamma_Tm_marginal_mean_shift=np.nan,Tm_covariance_group='')
        if prop['Tm_std_applied']:
            inverse_mean,inverse_sd=inverse_temperature_moments(prop['Tm_K'],prop['Tm_std_K'])
            factor=prop['Hfus_J_per_mol']/R_GAS
            record.update(ln_gamma_Tm_SD=factor*inverse_sd,
                ln_gamma_Tm_SD_first_order=factor*prop['Tm_std_K']/prop['Tm_K']**2,
                ln_gamma_Tm_marginal_mean_shift=factor*inverse_mean,
                Tm_covariance_group=str(row.solid_smiles))
        record['uncertainty_interpretation']='Inferred activity target, not measured gamma; common pure-Tm literature spread shared across this covariance group'
        result.append(record)
    return pd.DataFrame(result)
