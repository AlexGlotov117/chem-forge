"""Supported literature Tm/Hfus spreads; source workbooks remain immutable."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, qmc
from data_processing import melting_point_std_inputs as tm
from data_processing.calculate_activity_coefficients import R_GAS
from models.pure_property_uncertainty import response_moments

ROOT, AVERAGED, RAW = tm.ROOT, tm.AVERAGED, tm.RAW


def energy_j_per_mol(value, unit):
    factors = {'j/mol': 1., 'kj/mol': 1000., 'cal/mol': 4.184, 'kcal/mol': 4184.}
    key = str(unit).strip().lower().replace(' ', '')
    if key not in factors:
        raise ValueError('Unsupported molar energy unit: '+str(unit))
    return float(value)*factors[key]


def fusion_catalog(averaged=AVERAGED, raw=RAW):
    table = pd.read_excel(averaged, sheet_name='Enthalpy of Fusion')
    original = pd.read_excel(raw, sheet_name='Enthalpy of Fusion')
    result = []
    for index, row in table.iterrows():
        name = str(row['Full Name']).strip()
        sources = original[original['Full Name'].astype(str).str.strip().str.casefold().eq(name.casefold())]
        numeric = pd.to_numeric(sources['Value'], errors='coerce').notna()
        citations = sources.loc[numeric, 'Value Source'].dropna().astype(str).str.strip()
        source_count = citations[citations.ne('')].nunique()
        count = int(row['Distinct Literature Records'])
        sd = pd.to_numeric(pd.Series([row['Between-Source Sample SD']]), errors='coerce').iloc[0]
        mean = pd.to_numeric(pd.Series([row['Value']]), errors='coerce').iloc[0]
        reason = 'eligible_multi_source_positive_spread'
        if count < 2 or source_count < 2:
            reason = 'excluded_single_or_no_numeric_source_record'
        elif not np.isfinite(sd):
            reason = 'excluded_no_recorded_sample_SD'
        elif sd <= 0:
            reason = 'excluded_no_positive_recorded_spread'
        elif not np.isfinite(mean) or mean <= 0:
            reason = 'excluded_invalid_mean'
        try:
            mean_j = energy_j_per_mol(mean, row['Unit'])
            sd_j = energy_j_per_mol(sd, row['Between-Source SD Unit']) if np.isfinite(sd) else np.nan
        except ValueError:
            mean_j, sd_j, reason = np.nan, np.nan, 'excluded_unsupported_unit'
        result.append(dict(component_name=name, name_key=name.casefold(), SMILES=row['SMILES'],
            literature_mean_Hfus_J_per_mol=mean_j, recorded_between_source_SD_J_per_mol=sd_j,
            Hfus_std_J_per_mol=sd_j if reason=='eligible_multi_source_positive_spread' else np.nan,
            eligible=reason=='eligible_multi_source_positive_spread', status=reason,
            n_distinct_literature_records=count, n_distinct_numeric_source_strings=int(source_count),
            source_workbook=str(Path(averaged).relative_to(ROOT)), source_sheet='Enthalpy of Fusion',
            source_excel_row=index+2, mean_cell='D'+str(index+2), sd_cell='L'+str(index+2),
            record_count_cell='J'+str(index+2), source_citations=row['Value Source'],
            interpretation='Descriptive between-source sample spread; includes source-derived estimates where recorded; not measurement SD or SEM'))
    return pd.DataFrame(result)


def attach(properties, tm_catalog, hf_catalog):
    result = tm.attach(properties, tm_catalog)
    lookup = hf_catalog.set_index('name_key').to_dict('index')
    records = []
    for _, row in result.iterrows():
        item = row.to_dict()
        item.update(Hfus_std_J_per_mol=np.nan, Hfus_std_applied=False, Hfus_std_status='excluded_no_catalog_entry')
        source = lookup.get(str(row.component_name).strip().casefold())
        if source:
            item.update(n_Hfus_literature_records=source['n_distinct_literature_records'],
                        Hfus_SD_source_cell=source['sd_cell'], Hfus_SD_source_workbook=source['source_workbook'])
            item['Hfus_std_status'] = source['status']
            if source['eligible']:
                if row.Hfus_source_type != 'literature':
                    item['Hfus_std_status'] = 'excluded_selected_Hfus_is_not_literature'
                elif not np.isclose(row.Hfus_J_per_mol, source['literature_mean_Hfus_J_per_mol'], rtol=0, atol=1e-6):
                    item['Hfus_std_status'] = 'excluded_selected_mean_differs_from_SD_catalog_mean'
                else:
                    item.update(Hfus_std_J_per_mol=source['Hfus_std_J_per_mol'], Hfus_std_applied=True,
                                Hfus_std_status='applied_between_source_property_spread')
        records.append(item)
    return pd.DataFrame(records)


def draws(properties, count=512):
    # Retain exactly the old Tm draw seed for comparison; independent Hfus RNG.
    sampled_tm, tm_metadata = tm.draws(properties, count=count, seed=20261130)
    eligible = properties[properties.Hfus_std_applied].drop_duplicates('component_name').sort_values('component_name')
    sampled_h, records = {}, []
    if len(eligible):
        scores = norm.ppf(qmc.LatinHypercube(d=len(eligible), seed=20261201).random(count))
        for column, (_, row) in enumerate(eligible.iterrows()):
            mean, sd = float(row.Hfus_J_per_mol), float(row.Hfus_std_J_per_mol)
            variance = np.log1p((sd/mean)**2)
            values = np.exp(np.log(mean)-variance/2+np.sqrt(variance)*scores[:, column])
            sampled_h[row.component_name] = values
            records.append(dict(component_name=row.component_name, assigned_mean_J_per_mol=mean,
                assigned_SD_J_per_mol=sd, sample_mean_J_per_mol=values.mean(),
                sample_SD_J_per_mol=values.std(ddof=1), distribution='Positive lognormal matched to arithmetic mean and SD',
                role='One shared Hfus draw per compound across partners/budgets; independent of Tm input'))
    return sampled_tm, sampled_h, tm_metadata, pd.DataFrame(records)


def annotate_targets(observations, properties, sampled_tm, sampled_h):
    lookup = {(r.system, int(r.component_index)): r._asdict() for r in properties.itertuples(index=False)}
    result, covariance_rows = [], []
    covariance = np.full((len(observations), len(observations)), np.nan)
    groups = {}
    for index, (_, row) in enumerate(observations.iterrows()):
        prop = lookup[(row.system, int(row.component_index))]
        active_t, active_h = bool(prop['Tm_std_applied']), bool(prop['Hfus_std_applied'])
        active = active_t or active_h
        m, h = float(prop['Tm_K']), float(prop['Hfus_J_per_mol'])
        st = float(prop['Tm_std_K']) if active_t else 0.
        sh = float(prop['Hfus_std_J_per_mol']) if active_h else 0.
        a, b, c = h/R_GAS if active_t else 0., (1/m-1/row.T_K)/R_GAS if active_h else 0., 1/R_GAS if active_t and active_h else 0.
        moments = response_moments(a, b, c, m, st, sh)
        first_t, first_h = (h/R_GAS*st/m**2)**2, ((1/m-1/row.T_K)/R_GAS*sh)**2
        item = row.to_dict()
        item.update(observation_index=index, Tm_K=m, Hfus_J_per_mol=h,
            Tm_std_K=prop['Tm_std_K'], Hfus_std_J_per_mol=prop['Hfus_std_J_per_mol'],
            Tm_std_applied=active_t, Hfus_std_applied=active_h,
            Tm_std_status=prop['Tm_std_status'], Hfus_std_status=prop['Hfus_std_status'],
            property_uncertainty_assigned=active,
            property_covariance_group=str(row.solid_smiles) if active else '',
            ln_gamma_Tm_variance_first_order=first_t if active_t else np.nan,
            ln_gamma_Hfus_variance_first_order=first_h if active_h else np.nan,
            ln_gamma_property_variance_first_order=first_t+first_h if active else np.nan,
            ln_gamma_Tm_variance=moments['Tm_variance'] if active_t else np.nan,
            ln_gamma_Hfus_variance=moments['Hfus_variance'] if active_h else np.nan,
            ln_gamma_interaction_variance=moments['interaction_variance'] if active_t and active_h else np.nan,
            ln_gamma_property_variance=moments['variance'] if active else np.nan,
            ln_gamma_property_SD=np.sqrt(moments['variance']) if active else np.nan,
            ln_gamma_property_mean_shift=moments['mean_shift'] if active else np.nan,
            gamma_property_variance_first_order=float(row.gamma)**2*(first_t+first_h) if active else np.nan,
            gamma_property_SD_first_order=abs(float(row.gamma))*np.sqrt(first_t+first_h) if active else np.nan,
            mixture_temperature_uncertainty_included=False,
            uncertainty_interpretation='Inferred pure-solid SLE gamma; property-source spread only; not mixture-temperature noise or GP predictive uncertainty')
        for label in ('ln_gamma', 'gamma'):
            for bound in ('lower_95', 'upper_95'):
                item[label+'_property_'+bound] = np.nan
        if active:
            tm_values = sampled_tm[prop['component_name']] if active_t else m
            hf_values = sampled_h[prop['component_name']] if active_h else h
            logs = hf_values/R_GAS*(1/tm_values-1/float(row.T_K))-np.log(float(row.x_i))
            low, high = np.quantile(logs, [.025, .975])
            item.update(ln_gamma_property_lower_95=low, ln_gamma_property_upper_95=high,
                        gamma_property_lower_95=float(np.exp(low)), gamma_property_upper_95=float(np.exp(high)))
            groups.setdefault(str(row.solid_smiles), []).append((index, a, b, c, m, st, sh))
        result.append(item)
        covariance_rows.append(dict(observation_index=index, system=row.system, component_index=row.component_index,
            source_row=row['Source Row'], solid_name=row.solid_name, solid_smiles=row.solid_smiles,
            property_uncertainty_assigned=active))
    active_indices = [v[0] for group in groups.values() for v in group]
    covariance[np.ix_(active_indices, active_indices)] = 0.
    for group in groups.values():
        indices = [v[0] for v in group]
        means = {v[4] for v in group}; sds_t = {v[5] for v in group}; sds_h = {v[6] for v in group}
        if len(means)!=1 or len(sds_t)!=1 or len(sds_h)!=1:
            raise ValueError('Inconsistent property distribution within shared compound covariance group')
        _, _, _, _, m, st, sh = group[0]
        shift = (st/m)**2/m
        vu = ((1+(st/m)**2)*st/m**2)**2
        a, b, c = (np.array([v[k] for v in group]) for k in (1, 2, 3))
        bh = b+c*shift
        covariance[np.ix_(indices, indices)] = np.outer(a,a)*vu+np.outer(bh,bh)*sh**2+np.outer(c,c)*vu*sh**2
    return pd.DataFrame(result), covariance, pd.DataFrame(covariance_rows)
