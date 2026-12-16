# Pure-component literature audit

Audited and updated both property sheets on 2026-11-23; removed disputed records on 2026-11-24.

## Changes

- Added the same ionic-pair SMILES to the property rows for all 15 compounds originally in the workbook. After the disputed records were removed, all 46 remaining rows for 14 compounds retain valid SMILES in the cation/anion salt representation used in mixture_literature.xlsx.
- Added only source-reported numerical uncertainties: the Coker et al. melting-temperature precision (±0.5 K), the NIST-assigned TEABr melting uncertainty (±2 K), the DSC uncertainties reported for TBA nitrate in Verevkin et al. (±0.5 K and ±0.2 kJ/mol), and the direct uncertainties reported by Pontes et al. for TMACl, TEACl, and TPrCl. The TBACl visual-method value carries the source's conservative 1.2 K method bound (“better than 1.2 K”).
- Corrected source attribution where a value had been assigned to the wrong paper. No remaining numeric values were changed; rows were not merged, and the mixture workbook was not edited.
- Marked the TEABr 633 K and TPrBr 583 K melting-temperature entries as thesis estimates (†), matching the source notation.
- Removed the tetrapentylammonium chloride records (295.15 K and 1.29704 kJ/mol) because their Coker source assignment appears inconsistent with the reported compound; NIST instead compiles its melting point as 300 K. [Coker et al. (1970)](https://doi.org/10.1021/ja00721a001), [NIST WebBook, tetrapentylammonium chloride](https://webbook.nist.gov/cgi/formula?ID=C4965177&Mask=4)
- Removed the Coker TBACl melting-point record (314.15 K) because it conflicts with NIST's 310 K compilation attributed to Coker. The separate 342.82 K visual-detection result remains. [NIST WebBook, TBACl](https://webbook.nist.gov/cgi/cbook.cgi?ID=C1112670&Mask=4)

## Source and interpretation findings

- Pontes et al. distinguish their own measurements from literature comparisons: TMACl 612.87 ± 6.16 K, TEACl 526.78 ± 1.03 K and 51.24 ± 0.02 kJ/mol, and TPrCl 503.07 ± 2.56 K and 66.58 ± 2.10 kJ/mol. The TMACl 693.15 K row is a CRC Handbook literature value, not a second measurement from Pontes et al.; the TPrCl literature value is a 416.15–418.15 K interval from Nakayama, not a single point. The workbook retains the entered 416.15 K as the interval's lower endpoint because the current schema has one numeric value cell. [Pontes et al. (2017), Table 4](https://doi.org/10.1016/j.fluid.2017.04.007)
- The TBA nitrate values 388.4 K and 14.3 kJ/mol are Verevkin et al.'s DSC measurements. The separate 389.3 K and 15.6 kJ/mol entries are cited from Nakayama et al. (1989), and 392.2 K is cited from Coker et al. (1970). The source cell now identifies each source separately. [Verevkin et al. (2012), Table 2](https://doi.org/10.1016/j.jct.2012.02.035), [Nakayama et al. (1989)](https://doi.org/10.1246/bcsj.62.985), [Coker et al. (1970)](https://doi.org/10.1021/ja00721a001)
- TMA nitrate's 683 K melting temperature is a legacy literature value cited to Le Roux (1953). Its 37.2 kJ/mol fusion enthalpy in the workbook is not measured: Verevkin et al. calculated it with a modified Walden relation after their DSC failed to measure fusion because of decomposition. The source field now says this explicitly. [Verevkin et al. (2012), Table 2 and discussion](https://doi.org/10.1016/j.jct.2012.02.035)
- Kollau's 633 K/13.9 kJ/mol TEABr and 583 K/7.3 kJ/mol TPrBr values are marked as estimates in the thesis (†), not direct measurements. The uncertainty cells remain blank because the thesis does not give numeric uncertainties for those estimates. [Kollau (2019), thesis, Table 5.2](https://research.tue.nl/files/127273627/20190522_CO_Kollau.pdf)
- NIST assigns ±2 K to the 447 K TEABr melting point; its listed 20.3 kJ/mol fusion enthalpy is attributed to Burns and Verrall (1974) without a numerical uncertainty. [NIST Chemistry WebBook, TEABr](https://webbook.nist.gov/cgi/cbook.cgi?ID=C71910&Mask=4)
- The TBACl value 342.82 K and 19.43 kJ/mol comes from Fernández et al. (2017): the melting temperature is visually detected and the fusion enthalpy is estimated from SLE data. The enthalpy uncertainty is not numerically stated in that source, so it remains blank. [Fernández et al. (2017), Table 1 and methods](https://doi.org/10.1016/j.fluid.2017.03.015)
- Coker et al. report their melting temperatures in °C and fusion enthalpies in kcal/mol; workbook SI conversions retain the entered digits, which do not imply additional measurement precision. The paper reports ±0.5°C melting-point accuracy but does not state a numeric uncertainty for the listed fusion enthalpies. [Coker et al. (1970)](https://doi.org/10.1021/ja00721a001)
- The Coker TBACl melting-point record was removed due to its discrepancy with NIST. The separate 342.82 K Fernández value and both fusion-enthalpy records remain; the enthalpy values were not part of the melting-point discrepancy.

## Preserved data issues

- The retained TBACl melting-point entry is 342.82 K from Fernández et al. The Coker melting-point row was removed; the Coker fusion-enthalpy entry remains.
- The two tetrapentylammonium chloride records with uncertain source assignment were removed from the property sheets.
- The TEACl and TPrCl fusion-enthalpy rows are repeated in the workbook with the same value and source; both rows were retained.
- The legacy TMACl 693.15 K and TMA nitrate 683 K values are retained as literature-reported values, with their provenance distinguished from present-work measurements and derived estimates.

## Expanded mixture coverage (2026-11-24)

Added source-backed component records to both property sheets for the expanded `mixture_literature.xlsx` component set. The current pure-property workbook contains 44 melting-point rows for 26 named compounds and 41 fusion-enthalpy rows for 25 named compounds. These counts include earlier additions already present in the workbook.

| Component | Melting point | Fusion enthalpy | Source and interpretation |
| --- | --- | --- | --- |
| Choline acetate (`[Ch][Ac]`) | 362.62 ± 1.2 K | 8.8817 kJ/mol | Fernández et al. (2017), Table 1; melting point visually detected, 1.2 K is a conservative bound based on the source's “better than 1.2 K” uncertainty; enthalpy estimated from SLE data, not calorimetry. [DOI](https://doi.org/10.1016/j.fluid.2017.03.015) |
| 1-Ethyl-3-methylimidazolium chloride (`[C2mim]Cl`) | 350.42 ± 1.2 K | 8.588 kJ/mol | Same source and interpretation as above. |
| 1-(2-Hydroxyethyl)-3-methylimidazolium chloride (`[C2OHmim]Cl`) | 358.88 ± 1.2 K | 20.974 kJ/mol | Same source and interpretation as above. |
| Benzylcholine chloride (`[BzCh]Cl`) | 351.42 ± 1.2 K | 8.730 kJ/mol | Source's full name is benzyldimethyl(2-hydroxyethyl)ammonium chloride; same measurement and enthalpy interpretation as above. |
| Methylcholine chloride (`[MeCh]Cl`) | 442 K | 6.72 kJ/mol | Abranches et al. (2019), Table 1; β-methylcholine chloride (CAS 2382-43-6), both values measured by DSC; no numeric uncertainties stated. [DOI](https://doi.org/10.1016/j.fluid.2019.04.019) |
| Tetramethylammonium bromide (`TMABr`) | Blank | Blank | No independent quantitative pure-component values were entered. The 7.66 kJ/mol value in Martins et al. (2022) SI is inferred from the urea–TMABr mixture data under an ideal-mixture assumption and was excluded to avoid deriving the target pure property from the mixture data being analyzed. [DOI](https://doi.org/10.1021/acs.iecr.2c01274), [SI](https://path.web.ua.pt/publications/ie2c01274_SI.pdf) |
| Tetradecanoic acid | 327.03 ± 0.04 K | 41.29 ± 0.38 kJ/mol | Pontes et al. (2017), Table 4; pure-component measurements. [DOI](https://doi.org/10.1016/j.fluid.2017.04.007) |
| Hexadecanoic acid | 336.84 ± 0.10 K | 51.02 ± 0.22 kJ/mol | Same source. |
| Octadecanoic acid | 343.67 ± 0.07 K | 61.36 ± 0.42 kJ/mol | Same source. |
| Potassium chloride (`KCl`) | 1044 K | 26.53 kJ/mol | NIST-JANAF, 4th ed.; melting point from Douglas, fusion enthalpy corroborated as 6.34 kcal/mol by Dworkin and Bridge (converted to 26.53 kJ/mol). Uncertainties are not stated. [JANAF tables](https://janaf.nist.gov/pdf/JANAF-FourthEd-1998-Chlorine.pdf) |
| Lithium chloride (`LiCl`) | 883 ± 2 K | 19.9 kJ/mol | Melting point from NIST-JANAF, 4th ed.; enthalpy from the *CRC Handbook of Chemistry and Physics*, 84th ed. (2003–2004). No enthalpy uncertainty is stated. [JANAF tables](https://janaf.nist.gov/pdf/JANAF-FourthEd-1998-Chlorine.pdf), [CRC table copy](https://fap.if.usp.br/~jhsevero/Fisica_Experimental_C_Semestral_2022/crc.pdf) |

All eleven component identities now have rows in both sheets, including SMILES. Four Fernández et al. fusion enthalpies were normalized from J/mol to kJ/mol so their numeric values agree with the workbook's unit cells. Uncertainty cells remain blank where the cited source did not report a numeric uncertainty. The TMABr rows intentionally remain without numeric pure-component values, so mixtures requiring those values cannot be processed from this property file. No mixture-literature rows were changed for this addition.
