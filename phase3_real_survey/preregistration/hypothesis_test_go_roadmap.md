# Roadmap to a GO for the Confirmatory Instrument-Aware Transfer Test

Version: 0.6.0 (closed: informative negative)
Drafted: 2026-12-12 (v0.1.0); revised 2026-12-12 (v0.2.0, v0.3.0, see Section 8)
Status: PLANNING DOCUMENT — NOT A FROZEN PREREGISTRATION
Gate: NO-GO for confirmatory testing until Gates G0–G5 below are passed

**Gate status (v0.6.0):**

| Gate | Status | Record |
|---|---|---|
| G0 | **PASSED** 2026-12-12 | `docs/analysis/g0_integrity_audit_record.md` |
| G1 | **NO-GO, final** (v0.2.0, v0.3.0, v0.4.0 GP). Registered as an informative negative; hypothesis closed (Section 9) | `preregistration/robust_representation_specification.md` Sections 11–12; `results/g1_robust_representation/factorial_production_*` |
| G2 | Not started; decision D1 open | — |
| G3 | Not started; decision D2 open | — |
| G4 | Availability counted; **pass/fail not yet decidable** (needs the G1 support rule and the G3 power target) | `results/confirmation_sample_availability/` |
| G5 | Not started | — |

This document defines what must be established before the central Phase 3 hypothesis can be tested confirmatorily. It freezes no analysis. Every threshold marked *to be fixed at G5* is a proposal and becomes binding only when recorded in the G5 freeze. Nothing here may be revised in response to target-survey label outcomes.

## 1. Hypothesis under test

> Classification-relevant information about an individual supernova can be transferred between observational systems when the physical relationship between their observing operators is understood and accounted for, using knowledge independent of the target survey's classification labels.

The test operates at the level of individual objects. Aggregate metrics are evidence about the mechanism, not the mechanism itself. Population prevalence adjustment (Stage 8F) is not part of the test.

The confirmatory comparison is:

- **Direct arm:** a frozen source-domain classifier applied to target observations with no physical correction.
- **Instrument-aware arm:** the same source information, with an independently specified physical transformation T between the two observing operators.
- **Same:** target objects, labels, representation, threshold and endpoints in both arms.
- **Only difference:** T.

## 2. Constraints carried forward from completed work

| Source | Constraint |
|---|---|
| Stage 9B | SPCC passband and calibration provenance unrecovered; SPCC passband normalisation is NO-GO. SPCC cannot be a source domain in the confirmatory test. |
| Stages 9D–9H | The DES and SDSS labels in the current cohorts (185 and 366) have been examined. Any analysis of them is exploratory. They cannot serve as a confirmation sample. |
| Stage 9G | The historical extractor's independent band maxima pick up noise on shallow SDSS data: the missed-Ia i−z excess disappears when measured within a single exposure. The zero-filled grid makes mean and std features depend on cadence. |
| Stage 9H | On the historical features, observing-process effects (noise maxima, multi-season windows) dominate frozen-model behaviour. Zero-filling does not drive the SDSS misses. |
| Stage 3C | Documented SDSS/DES operators produce coherent feature shifts for a fixed Hsiao Ia, but preregistered passband and cadence predictions were mixed (r−i and i-peak supported; i−z, z-peak and timing contradicted). Those predictions were made for the Phase 3 extractor, not the historical one. |
| Handover | Real-survey CC samples are small (SDSS 61, DES 51); the cohorts must not be casually reused for training. |

**Consequence:** the confirmatory test must be **real-to-real (SDSS-II ↔ DES-SN5YR)**. It needs a representation in which instrument effects can be distinguished from noise and cadence, and an untouched target sample.

## 3. Gate structure

```
G0 integrity ──► G1 representation ──┬─► G2 transformation ──┐
       │                             └─► G3 source classifier┼─► G5 freeze ──► confirmatory run
       └────────► G4 untouched-sample availability (checked early) ─┘
```

A gate failure is a recorded scientific outcome, not something to engineer around. Each gate produces an analysis record in `phase3_real_survey/docs/analysis/` and, where applicable, an audit JSON with input and output SHA-256 hashes.

---

### G0 — Record and integrity

**Purpose:** freeze the exploratory record, and make the pipeline reproducible from the repository alone.

| Task | Deliverable |
|---|---|
| Write the Stage 9F–9H findings, labelled exploratory | `docs/analysis/stage9_transfer_diagnostics_assessment.md` |
| Bring the historical extractor into version control or a checksummed store; verify the in-repo `feature_pipeline/` against the backup | `scripts/validate_historical_extractor_provenance.py`, with a recorded per-file SHA-256 comparison |
| Placeholder-metadata perturbation test: vary `sim_type`, `sim_z`, `survey` and confirm the 16 features are bit-identical | `scripts/validate_placeholder_metadata_independence.py` |
| Verify type-code mappings against the release documentation | Entry in the assessment record |
| Reconcile SPCC 21,318 vs 21,319 records | Entry in the assessment record |
| AP tie-handling check (historical formula vs scikit-learn) on the SPCC test and SDSS predictions | Entry in the assessment record |
| Quantify the SDSS rule requiring FLUXCALERR > 0 vs the historical rule requiring a finite value | Entry in the assessment record |

**Pass:** all items recorded; the extractor is reproducible without the external backup path; the metadata test shows zero feature dependence.
**Fail:** any metadata dependence, or an unreproducible extractor. Stop; re-audit Stages 8C–9H before continuing.

**Outcome (recorded in v0.2.0): G0 PASSED on 2026-12-12.** Evidence: `docs/analysis/g0_integrity_audit_record.md` and the audit JSONs in `results/historical_tier1_diagnostics/g0_integrity/` (commit `8caa3cf1`).

- The in-repository `feature_pipeline/` is SHA-256-identical to the external backup (17 files) and rebuilds the SPCC (21,319), DES (185) and SDSS (366) feature tables bit-for-bit. The `--historical-root` default now points to the repository (commit `ea16d98c`).
- 57,661 placeholder-metadata perturbations left all 16 features bit-identical.
- Type-code mappings match the release documentation. Every local SPCC record gives 21,319; no 21,318 record exists. No prediction set contains tied scores, so the AP formula choice is immaterial. No cohort observation has a finite FLUXCALERR ≤ 0, so the two FLUXCALERR rules are equivalent on all current cohorts.
- The findings record was renamed to `docs/analysis/stage9_transfer_diagnostics_assessment.md` (commit `9b432e29`).
- Carried forward: two documentation discrepancies (DES SNTYPE 39 count and the undocumented SNTYPE 101; SDSS Table 3 counts) still need a manual check against the published release notes. They do not affect any mapping used so far, but they must be closed before the G4 sample definition is frozen, because label-field provenance must be exact there. G1 must state one FLUXCALERR rule for all surveys (G0 record Section 7).

---

### G1 — A representation in which instrument effects are distinguishable

**Purpose:** a feature representation, defined before any new target-label inspection, whose response to passband differences can be separated from its response to cadence, noise and window differences.

**Design requirements (decided in advance from Stages 9A and 9G):**

- No zero-filled shared-grid statistics.
- Colours from a common epoch (same exposure where available, otherwise a fitted or interpolated light curve with propagated uncertainty), not from independent per-band maxima.
- A light-curve window confined to the season containing the event, chosen by a rule that uses no labels, redshift or fitted class.
- Every feature has a stated physical meaning and a stated sensitivity to each operator component.
- Features are computed identically for both surveys. No survey-specific tuning.

**Test (simulation only; no real-survey labels):**

- Use the Stage 3C/3D forward-operator machinery to inject a class-mixed spectral library through the SDSS-II and DES operators. The library must not be Hsiao-only, and must be class-agnostic.
- Run a factorial design that switches on (a) passbands and calibration only, (b) cadence and window only, and (c) depth and noise only. This addresses the main limitation recorded in Stage 3C.
- *Amendment v0.3.0:* in G1, factor (a) changes the passband responses only, under one AB convention; documented calibration offsets are added as a separately identifiable contrast in G2. G1 measures operator effects **within each class**, not Ia/CC separability, because the primary Ia model has no host dust. A diverse-Ia (SALT3) sensitivity factorial is mandatory; its pass/fail matrix with the primary factorial is fixed in the G1 specification, Section 7.3.

**Pass:** *Amendment v0.3.0:* the G1 criteria are fixed in the G1 specification v0.2.0 (Section 6) before the production factorial, rather than at G5, so that they cannot drift after simulation output is seen. They implement the three points below, with interaction effects, direction-specific detectability and multiple-comparison control added. Original text:

- For a pre-stated feature set, the passband-only component produces shifts that are resolvable at the achievable sample sizes.
- For those features, the cadence- and noise-induced shifts are smaller than the passband-induced shifts, or are separately modelled with uncertainty.
- Feature extraction succeeds for at least 95% of simulated objects in each survey, and any loss of objects is quantified by class.
- *Amendment v0.3.0 (replaces the previous point for the G1 decision):* the 95% threshold applies to **extraction reliability** (accepted / supported) for each class group in each pure operator, and to the **overall usable yield** (accepted / all) of Ia. The adopted redshift regime is limited to redshifts where both hold in both surveys. CC support and yield are reported by class and redshift with no threshold, because a faint CC that a survey cannot detect is an observational limit that the real confirmation sample shares, not a failure of the representation. Made before the production factorial and before any of its output was seen.

**Fail:** if no defensible feature set makes passband effects distinguishable, record that instrument-aware transfer cannot be tested with broad-band light-curve features at these depths. That is an informative negative result about the hypothesis as stated.

**Deliverables:** `preregistration/robust_representation_specification.md`; `scripts/extract_robust_representation.py`; `scripts/run_representation_operator_factorial.py`; analysis record.

---

### G2 — An identifiable and independently validated transformation T

**Purpose:** specify T from documented physics, and validate it without supernova classification labels.

**Open decision D1: the direction of T** (to be resolved before G2 work begins)

| Option | Description | Strength | Weakness |
|---|---|---|---|
| Inverse | Map target photometry into the source system, then apply the source classifier | Matches the original formulation f_A(Φ(T_{B→A}(D_B))) | Broad-band inversion is underdetermined and needs spectral assumptions |
| Forward | Put the source training data through the target observing operator, train a second frozen source classifier, and compare it with the direct classifier on the same targets | Well-posed; uses only documented operators; no target labels | The two arms differ in classifier weights (trained on transformed vs untransformed source), not just in the input transformation |

Whichever option is chosen, the spectral library used inside T must be class-agnostic. No class-specific template may be selected using the target object's class.

**Validation without supernova labels:**

- **Paired non-supernova objects** (*to verify*): whether the DES SN fields S1 and S2 overlap SDSS Stripe 82. If they do, stars and host galaxies measured by both surveys allow a direct test of T's passband and calibration component.
- **Synthetic photometry:** consistency checks of T against the released calibration artifacts already pinned in `physics_preregistration.md`.

**Pass (*to be fixed at G5*):**

- T is fully specified, with stated spectral assumptions and uncertainties.
- On paired non-supernova objects, residuals after T are consistent with zero within the stated calibration uncertainty, and smaller than without T.
- The G1 simulation predicts a T-induced change in the representation larger than the minimum detectable effect from G3.

**Fail:** if T cannot be validated, or its predicted effect is undetectable at the available sample sizes, the confirmatory test is NO-GO for lack of power or identifiability.

**Deliverables:** `preregistration/transformation_specification.md`; `scripts/validate_transformation_on_paired_objects.py`; analysis record.

---

### G3 — Source-domain classifiers with adequate data

**Purpose:** train and freeze SDSS-II and DES source classifiers on the G1 representation, with stable internal validation and a stated power for the confirmatory endpoint.

**Open decision D2: the source training data**

| Option | Notes |
|---|---|
| Real SDSS-II and DES secure-label samples, outside any confirmation sample | Real operators; small CC counts are the main risk |
| DES-SN5YR public simulations with documented response provenance | Avoids the SPCC provenance gap; reintroduces a simulation-to-real step, so must be justified as a source of the documented DES operator |
| A combination | Must be specified before any target evaluation |

**Requirements:**

- Training labels never include confirmation-sample objects.
- Internal validation uses repeated stratified cross-validation. The threshold is fixed from the source domain only.
- Model class and hyperparameters are fixed before training, or selected only by internal validation.
- A power analysis for the paired primary endpoint (Section 4), using the G4 sample size.

**Pass (*to be fixed at G5*):**

- Internal cross-validated performance is stable: the spread of the primary proper score across folds is within a pre-stated bound.
- The power to detect the pre-stated minimum effect is at least 0.8 at the planned α.

**Fail:** if stable classifiers or adequate power cannot be obtained, the real-to-real confirmatory test is NO-GO. Record the minimum sample that would be required.

**Deliverables:** `preregistration/source_classifier_protocol.md`; `scripts/train_real_survey_source_classifier.py`; frozen artifacts in `artifacts/<source>_robust_classifier/` with checksums; analysis record.

---

### G4 — An untouched confirmation sample (check early, in parallel with G0)

**Purpose:** establish that target objects exist whose spectroscopic labels have not been examined in any Phase 3 analysis, and whose selection uses only frozen, label-free rules.

**Tasks:**

- Count, **without reading type labels beyond the secure-class flag needed for eligibility**, candidate objects outside the examined cohorts. Possibilities include other redshift ranges with adequate support, other secure spectroscopic subsets, and objects excluded by the earlier support rule that pass the G1 representation's own rule.
- Record exactly which label fields are read, and when.
- Fix the confirmation sample's selection rule and object list (hashed) before any classifier is applied to it.

**Pass:** an untouched sample exists, with a size that meets the G3 power requirement in both directions, or a pre-stated single direction.

**Fail:** if no untouched sample exists, the programme cannot produce confirmatory evidence with current public data. The outcome becomes "exploratory evidence only", stated in advance. A blinded re-analysis of the existing cohorts may be pre-registered, but must be reported as weaker evidence because those labels were already seen.

**Deliverables:** `scripts/audit_confirmation_sample_availability.py`; `preregistration/confirmation_sample_definition.md` with the hashed object list.

**Availability count (recorded in v0.2.0, 2026-12-12).** Script: `scripts/audit_confirmation_sample_availability.py`; outputs `results/confirmation_sample_availability/g4_availability_counts.json` and `g4_availability_audit.json`.

- **Label fields read:** only `SNTYPE` in each survey HEAD table (SDSS read 2026-12-12T13:40:37Z, DES 13:40:40Z). Each value was converted at once to a single boolean, membership in the frozen secure code set with the Ia and CC codes pooled (7 SDSS codes, 6 DES codes). No class, subtype, Ia/CC count or label value was derived, stored or reported. No classifier or feature extractor was run. From earlier result tables only `object_id` was read.
- **Examined objects:** the union of all earlier result tables is exactly the 551 cohort objects (366 SDSS + 185 DES). The script reconstructed both cohorts from the frozen rules and matched the prediction tables.

| Survey | HEAD objects | Secure (pooled) | Already examined | Secure and unexamined | Unexamined ID list SHA-256 |
|---|---|---|---|---|---|
| SDSS-II | 10,258 | 585 | 366 | 219 | `be8d7b1a…7818e01a` |
| DES-SN5YR | 19,706 | 414 | 185 | 229 | `d4d16240…bb825192` |

Secure, unexamined objects by heliocentric redshift and by the number of griz bands with at least one SNR ≥ 3 observation (the Stage 8 support statistic, used here only for counting):

| z bin | SDSS 4/4 | SDSS 3/4 | SDSS ≤2/4 | DES 4/4 | DES 3/4 | DES ≤2/4 |
|---|---|---|---|---|---|---|
| < 0.05 | 29 | 2 | 0 | 5 | 0 | 0 |
| 0.05–0.30 | 0 | 102 | 2 | 0 | 4 | 3 |
| 0.30–0.40 | 13 | 61 | 0 | 90 | 6 | 2 |
| 0.40–0.50 | 2 | 7 | 0 | 49 | 6 | 0 |
| 0.50–0.70 | 1 | 0 | 0 | 45 | 5 | 2 |
| ≥ 0.70 | 0 | 0 | 0 | 6 | 5 | 1 |
| **Total** | **45** | **172** | **2** | **195** | **26** | **8** |

**Status: G4 cannot pass or fail yet.** Inside the earlier common support (0.05 ≤ z ≤ 0.30) almost nothing untouched remains with four-band support: the 102 SDSS objects there have only three bands, and DES has 7 objects in total. The untouched DES objects lie mostly at 0.30 ≤ z ≤ 0.70, where SDSS depth is poor. Which objects count depends on the G1 support rule and on the redshift range the G1 representation can support, and whether the sample is large enough depends on the G3 power target.

**Label discipline for what follows:**

- The **Ia/CC split of the untouched candidates has not been read.** It will be read **once**, for the chosen sample only, after the G1 support rule and redshift range and the G3 power target are fixed and recorded. The read will be logged as above.
- The G1 support rule must be fixed before any feature of an untouched object is computed or inspected.
- When this revision was written, no target-label information beyond the pooled secure flag was available for any untouched object. The investigator has seen only the label-free counts above. Any choice of support rule or redshift range made after this revision is made with knowledge of these availability counts, but with no class information; the G1 specification must say so.

---

### G5 — Preregistration freeze, then GO

Freeze and hash, in a new versioned preregistration:

1. The representation code (G1), T (G2), the classifiers (G3), and the confirmation sample (G4).
2. The primary endpoint, secondary endpoints and mechanism check (Section 4).
3. The acceptance, contradiction and inconclusive criteria (Section 5).
4. The analysis code, tested end-to-end on simulated data with known ground truth. Real confirmation-sample labels are not read before the freeze.
5. The directions to be tested (SDSS → DES and DES → SDSS, reported separately) and the multiplicity handling across directions.

**GO** is declared only when all of the above are frozen with recorded SHA-256 hashes, following the Stage 3C attestation practice.

## 4. Proposed endpoints (*to be fixed at G5*)

- **Primary (individual level):** the mean paired per-object difference in log-loss between the instrument-aware and direct arms on the confirmation sample, with a bootstrap confidence interval over objects stratified by class. The Brier score is a pre-stated sensitivity analysis.
- **Mechanism check (no target labels used to fit anything):** the reduction in source–target feature mismatch per class after T, measured with a pre-stated distance on redshift-matched strata.
- **Secondary:** F1 at the fixed threshold, Average Precision, ROC-AUC (DeLong paired test), and confusion matrices, each reported for both arms.
- **Reporting:** results per direction, per class and per redshift bin. No metric is adjusted for prevalence as a primary result.

## 5. Proposed decision criteria (*to be fixed at G5*)

| Outcome | Criteria |
|---|---|
| **Supported** | The primary endpoint improves, with the CI excluding zero, **and** the mechanism check shows reduced feature mismatch in the predicted direction |
| **Partially supported** | The mechanism check passes, but the primary endpoint CI includes zero at the planned power; or support holds in one direction only |
| **Contradicted** | The mechanism check passes but the primary endpoint does not improve, or worsens; or T fails to reduce the feature mismatch |
| **Inconclusive** | Planned power not achieved, or a gate condition is violated after the freeze |

Any result from an analysis not in the freeze is reported as exploratory.

## 6. Recommended order and early checks

1. **G0** and the **G4 availability count**, in parallel. G4 is cheap, and if it fails it decides whether a confirmatory test is possible at all.
2. **G1**, the largest scientific risk: whether instrument effects can be distinguished from noise and cadence at these depths.
3. **D1 and D2** resolved by the investigator, then **G2** and **G3** in parallel.
4. **G5** freeze, then the confirmatory run.

## 7. Risk register

| Risk | Gate | Mitigation or consequence |
|---|---|---|
| Passband effects unresolvable at SDSS depth | G1, G2 | Record as an informative negative; consider restricting to the high-SNR regime, defined in advance without labels |
| Too few untouched labelled objects | G4 | Report the programme as exploratory; specify the sample a future survey would need |
| CC sample too small for stable source classifiers | G3 | Consider documented-provenance simulations (D2), stated before training |
| T requires class-specific spectral assumptions | G2 | Use a class-marginalised library; if that is impossible, record T as non-identifiable without label leakage |
| Post-hoc drift of criteria after seeing intermediate results | All | Version every change to this document; never change criteria after confirmation-sample labels are read |

## 8. Change control

This draft may be revised until G5. Each revision increments the version, records the date and reason, and states whether any target-survey label information was available when it was made. After G5 the confirmatory protocol is immutable, and amendments follow the Stage 3C amendment-and-attestation procedure.

### Revision log

| Version | Date | Reason | Target-label information available when revised |
|---|---|---|---|
| 0.1.0 | 2026-12-12 | Initial planning draft | Labels of the 551 examined cohort objects (Stages 8C–9H), already exploratory. None for any other object. |
| 0.2.0 | 2026-12-12 | Record G0 as passed; record the G4 availability count and the label-reading rule for the confirmation sample; add the gate status table. No gate criterion, endpoint or decision rule was changed. | As for 0.1.0, plus the pooled secure-type flag (Ia and CC not distinguished) for all HEAD objects, used only for the counts in G4. No Ia/CC information for any untouched object. |
| 0.3.0 | 2026-12-12 | G1 amendments before the production factorial: revised 95% extraction rule (reliability per class plus Ia overall yield; CC support reported without threshold); G1 criteria fixed in the G1 specification v0.2.0 instead of at G5; passband factor in G1 is responses only, calibration offsets moved to G2 as a separate contrast; within-class framing; mandatory SALT3 sensitivity with a pre-registered interpretation table. Approved by the investigator ("adopt the revised DG1-11", "yes on the staged DG1-7 approach"). | As for 0.2.0. No Ia/CC information for any untouched object; no G1 production output seen. |
| 0.4.0 | 2026-12-13 | Record the G1 v0.2.0 NO-GO. *Post-hoc amendment of the G1 95% extraction rule:* the Ia condition is on band support instead of overall usable yield; too-few-points and peak-not-covered losses are classed as observational and reported without threshold. Made after seeing v0.2.0 simulation output, approved by the investigator; it must be reported as post hoc. | As for 0.3.0, plus v0.2.0 G1 simulation output. No real-survey labels; no untouched-object features. |
| 0.5.0 | 2026-12-13 | Record the G1 v0.3.0 NO-GO; declare v0.4.0 (Gaussian-process light-curve model, all criteria unchanged) as the final G1 attempt, approved by the investigator. | As for 0.4.0, plus v0.3.0 G1 simulation output. No real-survey labels; no untouched-object features. |
| 0.6.0 | 2026-12-13 | Close the roadmap: G1 NO-GO after the final pre-declared attempt (v0.4.0); register the informative negative (Section 9). No Ia-only follow-up. | As for 0.5.0, plus v0.4.0 G1 simulation output. No real-survey labels; no untouched-object features; the Ia/CC split of the untouched sample was never read. |

## 9. Closure (2026-12-13): G1 NO-GO, informative negative

G1 failed under its frozen criteria in all three attempts, all in simulation only:

| Attempt | Representation | Outcome |
|---|---|---|
| v0.2.0 | Joint Bazin fit | NO-GO: extraction regime empty (timescales at fit bounds) |
| v0.3.0 (post hoc) | Bazin, censored timescales, peak-coverage support rule | NO-GO: colour recovery (C5) failed; model misfit up to 0.2 mag with under-covered errors |
| v0.4.0 (post hoc, declared final) | Gaussian-process light curves, criteria unchanged | NO-GO: recovery largely fixed, but the passband effect was not detectable for pooled CC (C1 failed in 21–23 of 24 rows per direction) |

The SALT3 diverse-Ia and alternative-donor sensitivity runs were completed for every attempt and did not change any verdict.

**Registered result.** With broad-band light-curve colours at SDSS-II and DES-SN5YR depths and the available confirmation-sample sizes, the passband difference between the two systems is measurable for Type Ia supernovae (in v0.4.0, 13 of 24 Ia rows passed every criterion for DES→SDSS) but not for the pooled core-collapse population. An instrument-aware transfer test that requires both classes therefore cannot be validated with this representation, and the confirmatory test of Section 1 is not run. G2–G5 are not started.

**Status.** The hypothesis is closed as an informative negative. The untouched confirmation sample was never examined: no feature was computed and its Ia/CC split was never read, so it stays available for any future, separately preregistered question. An Ia-only test would be a new hypothesis, not a continuation of this one; none is planned.
