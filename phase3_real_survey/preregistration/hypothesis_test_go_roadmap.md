# Roadmap to a GO for the Confirmatory Instrument-Aware Transfer Test

Version: 0.1.0 (planning draft)
Drafted: 2026-12-12
Status: PLANNING DOCUMENT — NOT A FROZEN PREREGISTRATION
Gate: NO-GO for confirmatory testing until Gates G0–G5 below are passed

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

**Pass (*to be fixed at G5*):**

- For a pre-stated feature set, the passband-only component produces shifts that are resolvable at the achievable sample sizes.
- For those features, the cadence- and noise-induced shifts are smaller than the passband-induced shifts, or are separately modelled with uncertainty.
- Feature extraction succeeds for at least 95% of simulated objects in each survey, and any loss of objects is quantified by class.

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
