# Gate G0 — record and integrity audit

Date: 2026-12-12
Roadmap: `phase3_real_survey/preregistration/hypothesis_test_go_roadmap.md` v0.1.0, Gate G0
Status: **all G0 items executed; pass criteria met; two documentation discrepancies recorded (Section 4)**
Target-survey labels: none were read for any new purpose. Section 6 recomputes AP on labels that
Stages 8C, 9D and the Phase 2 verification already used; it compares formulas only.

Audit JSONs (input and output SHA-256, package versions, flags) are in
`phase3_real_survey/results/historical_tier1_diagnostics/g0_integrity/`.

| G0 task | Result | Evidence |
|---|---|---|
| Stage 9F–9H findings, labelled exploratory | Done; renamed from `stage9fh_findings_record.md` to the roadmap's name (Section 9) | `docs/analysis/stage9_transfer_diagnostics_assessment.md` |
| Extractor provenance | **PASS** | `extractor_provenance_audit.json` |
| Placeholder-metadata independence | **PASS** | `placeholder_metadata_independence_audit.json` |
| Type codes vs release documentation | Mappings **match**; documentation count discrepancies recorded | `integrity_items_audit.json` §A |
| SPCC 21,318 vs 21,319 | Every local record gives **21,319**; no 21,318 record found | `integrity_items_audit.json` §B |
| AP tie handling | **No ties** in any prediction set; formulas agree to ≤1.1e-15 | `integrity_items_audit.json` §C |
| FLUXCALERR > 0 vs finite-only | **Zero** affected SDSS observations; features and predictions identical | `integrity_items_audit.json` §D |

---

## 1. Extractor provenance

Script: `scripts/validate_historical_extractor_provenance.py`

- **Static.** The 17 source files of the external backup `feature_pipeline/`
  (`supernovae_classification.backup.20260510-200046`) and the in-repository `feature_pipeline/`
  have identical SHA-256 (`__pycache__` and `.DS_Store` excluded). All 17 in-repo files are tracked
  by git and unmodified at HEAD. The per-file table is in the audit JSON.
- **SPCC, functional.** The in-repo pipeline (`build_native_feature_rows`, imported from the
  repository and asserted to be so) applied to the 21,319 raw `data/spcc/raw/DES_SN*.DAT` files
  reproduces `data/processed/phase2_tier1_compact_baseline.csv` (the table the frozen model was
  trained on) **bit-for-bit** in all 16 features, the labels and `sim_z`, in the same row order.
- **DES and SDSS, functional.** Running the existing adapters with `--historical-root` set to the
  repository reproduces `des_historical_tier1_16.csv` (185) and `sdss_historical_tier1_16.csv`
  (366) **byte-for-byte**.

Conclusion: the historical extractor is reproducible from the repository alone. The external
backup is no longer needed for any extraction.

Default path (decided 2026-12-12, see Section 9): the `--historical-root` default
(`DEFAULT_BACKUP` in `extract_des_historical_tier1.py` and `validate_historical_tier1_adapter.py`,
imported by the SDSS adapter and the Stage 9G/9H scripts) now points to the repository root, and
`audit_spcc_des_feature_distributions.py` reads the SPCC table from the in-repo
`data/processed/spcc_features_tier1.csv`, which is SHA-identical to the backup copy. The backup can
still be selected explicitly with `--historical-root`. Audit JSONs written before this change record
the backup path; that is historical and correct.

Incidental finding: reading the frozen SPCC CSV with pandas' default float parser changes 86,869 of
341,104 feature values by 1 ulp (≤4.4e-16, ≤2.8e-14 for times in days). The files store exact
`repr()` floats; exact comparisons must use `float_precision='round_trip'`. The effect on any
model output is negligible, but it matters for bit-level reproducibility claims.

## 2. Placeholder-metadata independence

Script: `scripts/validate_placeholder_metadata_independence.py`

- **Static.** `extract_native_features` reads four event attributes: `observations`, `snid`,
  `sim_type`, `sim_z`. The last three are written only to the metadata keys `snid`, `label_name`,
  `label_id`, `sim_z`. No model feature receives a metadata value. The grid reconstruction reads
  only `observations`.
- **Dynamic.** 35 metadata variants per object (every accepted `sim_type`; `sim_z` from −1 to 1.5,
  NaN and None; six `survey` values including None; `snid`, `sn_type`, `ra/decl`, `mwebv`,
  `hostid/hostz/spec`; and one all-fields-changed variant) were applied to all 185 DES and 366 SDSS
  cohort objects and to a label-blind sample of 1,066 SPCC events (every 20th raw file). All
  **57,661** perturbed extractions give 16 features **bit-identical** to the baseline. The
  placeholder baseline reproduces the committed DES and SDSS tables bitwise. For SPCC, replacing each
  event's own metadata with the adapters' placeholder also leaves the features unchanged.
- **Interface constraint (not a feature dependence).** A `sim_type` outside the eight SPCC
  `KEY_TYPES` (None, `'CC'`, `'Ia?'`, `''`) raises `KeyError`. That is why the adapters must pass a
  valid sentinel. In SPCC itself, `clean_event` rejects events with missing or non-finite metadata;
  that is an event-selection rule and does not affect feature values.

## 3. Type codes vs release documentation

Script: `scripts/audit_g0_integrity_items.py`, Section A.

**DES-SN5YR.** Documentation: the SNTYPE table in `0_DATA/DES-SN5YR_DES/DES-SN5YR_DES.README`.
The cohort mapping `1 → Ia; 23 (SNIIb), 29 (SNII), 32 (SNIb), 33 (SNIc), 39 (SNIbc) → CC` matches
the README labels exactly. Excluded documented codes: 0 (NO_TYPE), 4 (SNIa-pec), 5 (SNI, Ia vs Ibc
ambiguous), 122/129/139 (IIn?, II?, Ibc?), 41/66/141 (SLSN), 80/180 (AGN), 81 (TDE), 82 (M-star).
The Stage 8C prediction table's `y_true_Ia` agrees with the mapping for all 185 rows.

**SDSS-II.** The SNANA README (`README01.DATA`) defers to "Table 3 of DR paper" (Sako et al.,
arXiv:1401.3317; PASP 130, 064002, 2018). There, Table 3 assigns SNIa = 118, 120; SNIb = 111,
115; SNIc = 112; SNII = 113, 117; SNIa? = 119; photometric and host-z classes 101–106; AGN 110;
SLSN 114; footnote: 115, 117 and 118 were confirmed with spectra from observers unaffiliated with
SDSS. The validator mapping (`validate_primary_cohort.SDSS_SECURE_TYPES`) and the evaluator mapping
(`evaluate_sdss_historical_tier1.SDSS_TYPES`) both equal this. 119 (SNIa?) is correctly excluded.
The Stage 9D table's `y_true_Ia` agrees for all 366 rows. Codes present in the cohort: 120 (300),
118 (5), 113 (49), 112 (8), 111 (4).

## 4. Documentation discrepancies (recorded, not resolved)

1. **DES README counts vs HEAD FITS.** All README NEVT counts match the HEAD FITS except
   **SNTYPE 39 (SNIbc): README 39, FITS 7**. The FITS also contains **SNTYPE 101 (59 objects)**,
   which the README does not list. The cohort contains six objects of type 39. Code meanings are
   unaffected, but whether some README "SNIbc" objects were recoded (possibly to 101) is not
   established. The SNTYPE 101 objects are not in the cohort.
2. **SDSS Table 3 counts vs HEAD FITS.** The codes agree, but the counts in the Table 3 we could
   access differ from the released HEAD FITS. Spectroscopic classes are close (SNIa 500 vs 499,
   SNIb 8 vs 10, SNIc 11 vs 12, SNII 62 vs 64, SNIa? 36 vs 41); photometric classes differ more
   (e.g. Unknown 1,584 vs 2,009). The accessible rendering is the 2014 preprint, and its rows sum to
   10,257 against its printed total of 10,258. **Caveat:** the Table 3 values were obtained through an
   automated page summary, not verbatim text. A manual check against the published PASP 2018
   Table 3 is still needed before citing these counts. It does not affect the code meanings.

## 5. SPCC 21,318 vs 21,319

Script: `scripts/audit_g0_integrity_items.py`, Section B.

Every local SPCC source gives 21,319, with identical object-ID sets and no duplicates: raw
`DES_SN*.DAT` files, `SIMGEN_PUBLIC_DES.LIST`, `SIMGEN_PUBLIC_DES.DUMP` (`SN:` rows), the README
("21319 total SN candidates"; MLCS-Ia 2,505 + SALT2-Ia 2,583 + non-Ia 16,231), both processed
feature tables, all ten legacy `unblind_*.csv` files, and the frozen artifact
(`verification.json` total 21,319; preprocessing 17,055 + 4,264). `SIMGEN_PUBLIC_DES.IGNORE` is
empty. The class split is 5,088 Ia / 16,231 non-Ia. A search of the repository, its full git
history and the backup found no record stating 21,318.

Conclusion: **21,319 is the count of the dataset used at every processing stage on record.** The
21,318 figure cannot be traced to any local record. Its source is presumably an earlier external
note referenced in the auditor handover. One possible origin, stated as a hypothesis only, is a
0-based last index (21,318) or a header-related off-by-one in an ad hoc count. No action is
needed on the data.

## 6. AP tie handling

Script: `scripts/audit_g0_integrity_items.py`, Section C.

The historical Phase 2 `average_precision_numpy` (loaded unchanged from
`archive/phase2/scripts/phase2_tier1_finalize_compact_baseline.py`; the four other archived copies
are the same algorithm, two with renamed variables) sorts with `np.argsort(-scores)` (quicksort,
unstable), so the order of tied scores is implementation-defined. scikit-learn 1.8.0
`average_precision_score` evaluates once per distinct threshold.

| Set | n | Distinct scores | Historical formula | scikit-learn | Reported |
|---|---|---|---|---|---|
| SPCC test (seed 42 split) | 4,264 | 4,264 | 0.9277608810161283 | 0.9277608810161294 | 0.9277608810161294 |
| DES (Stage 8C) | 185 | 185 | 0.9178118156649737 | 0.9178118156649734 | 0.9178118156649734 |
| SDSS (Stage 9D) | 366 | 366 | 0.9478094120742230 | 0.9478094120742228 | 0.948 |

No set contains a tied score, so tie handling cannot affect any reported AP. The range of the
historical formula over all tie orderings is a single point in each set. The remaining differences
(≤1.1e-15) are floating-point summation order. The recorded SPCC and DES values equal the
scikit-learn value to the last digit, which suggests they were computed with scikit-learn. The SPCC test split and its AP were reproduced from the frozen model.

## 7. FLUXCALERR rule

Script: `scripts/audit_g0_integrity_items.py`, Section D.

The SDSS adapter keeps observations with finite values **and FLUXCALERR > 0**. The historical
SPCC cleaning and the DES adapter keep observations with finite values only. In the 366-object SDSS
cohort, after the IGNORE list, **no griz observation has a finite FLUXCALERR ≤ 0**. Under the
historical rule, the features are therefore bit-identical, the frozen-model probabilities are
unchanged (maximum |Δp| = 0) and no threshold-0.5 prediction changes. The DES cohort also has zero
such observations. For context, SPCC raw griz photometry has 20 observations with FLUXCALERR ≤ 0
out of 2,052,860. In the extractor, FLUXCALERR enters only `total_snr`, which is not among the 16
model features.

Conclusion: the two rules are equivalent on all current cohorts. The difference matters only for
future samples that contain non-positive uncertainties. A future shared representation (G1) should
state one rule for all surveys.

## 8. G0 decision

- Extractor reproducible without the external backup: **yes**.
- Metadata dependence of the 16 features: **none** (57,661 / 57,661 bit-identical).
- All audit items recorded: **yes**.

**G0: PASS**, subject to the investigator's acceptance of this record. The two documentation
discrepancies in Section 4 do not affect any mapping used in Stages 8C–9H. They are recorded for
the confirmation-sample work (G4), where label-field provenance must be exact.

## 9. Investigator decisions and open points

1. **Decided 2026-12-12:** the findings record was renamed from `stage9fh_findings_record.md` to
   the roadmap's name, `stage9_transfer_diagnostics_assessment.md`, and references were updated.
   The roadmap is unchanged.
2. **Decided 2026-12-12:** the `--historical-root` default was switched from the backup to the
   repository (Section 1).
3. Still open: a manual check of SDSS Table 3 counts against the published PASP version, and of the DES
   SNTYPE 39/101 discrepancy against the DES-SN5YR release notes.
