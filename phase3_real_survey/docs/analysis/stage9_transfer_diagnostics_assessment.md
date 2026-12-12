# Stage 9F–9H Findings Record

**Record date:** 2026-12-12

**Status:** DRAFT for PI review. Intended repository path:
`phase3_real_survey/docs/analysis/stage9_transfer_diagnostics_assessment.md`
(renamed 2026-12-12 from `stage9fh_findings_record.md` to match the G0 roadmap)

**Scope:** frozen SPCC-trained historical Tier-1 compact 16-feature XGBoost
(model SHA-256 `b961bd8f756e7d5976a22dcf549a7ed3873096caff777b7dc811c53ec885967f`),
evaluated without modification on DES-SN5YR (185 objects: 134 Ia, 51 CC) and
SDSS-II (366 objects: 305 Ia, 61 CC).

**Analysis outputs:**
`phase3_real_survey/results/historical_tier1_diagnostics/stage9f/`,
`.../stage9g/`, `.../stage9h/`. Summary tables used here:
`counterfactual_metrics.csv` (9H) and `trace_group_medians.csv` (9G).

**Output SHA-256:** to be copied from the 9F, 9G and 9H audit JSONs before
commit (see Reproducibility Note).

## Executive Summary

Stages 9F–9H were run to explain why the frozen classifier transfers well to
DES (F1 0.871, ROC-AUC 0.860) and poorly to SDSS-II (F1 0.520, ROC-AUC 0.773,
197 of 305 Ia missed). The record fixes the interpretation before new
experiments are designed.

- **Established (descriptive, for these cohorts and this extractor):** on shallow
  SDSS photometry the extractor's per-band maxima select noise excursions,
  chiefly in `i` and `z`, which makes missed Ia appear redder than they are in
  the same exposures. On DES, missed Ia whose window spans an extra observing
  season acquire peak-time coordinates outside the SPCC training range.
- **Ruled out:** zero-filling of the shared observation grid as the cause of the
  SDSS misses. Re-gridding SDSS onto a DES-like non-simultaneous grid leaves
  every prediction unchanged.
- **Still open:** about 105 SDSS Ia remain missed under the best counterfactual,
  and SDSS ROC-AUC (0.77–0.80 across all counterfactuals) still trails DES
  (0.86–0.90).
- **Status:** every 9F–9H result is **exploratory**. The DES and SDSS labels had
  already been examined, the comparisons were chosen after that, and the 9H
  counterfactuals were designed with knowledge of which objects were missed.
  None of them is a correction, and none may be used as evidence for the
  instrument-aware transfer hypothesis without confirmation on an untouched
  sample or under a preregistered protocol.

The central implication is that the 16 historical features mix instrument
(passband, calibration) effects with noise and cadence effects introduced by
the extractor. Both survey failures are dominated by the latter. A null or
positive result for a passband transformation applied to these features could
not be attributed to the physics.

## 1. Scope and Status of the Evidence

The frozen model, preprocessing, threshold (p(Ia) ≥ 0.5) and historical
extractor were not modified at any stage. No retraining, recalibration or
target-fitted preprocessing was performed.

| Stage | Activity | Classifier executed | Labels used to design it |
|---|---|---|---|
| 9F | Class-conditional diagnostic of the 16 features (DES vs SDSS; missed vs caught Ia) | Existing predictions only | Yes (grouping by label and outcome) |
| 9G | Light-curve tracing: all 16 features reproduced from raw photometry to within 1e-13; group medians of trace quantities | No | Yes (grouping by label and outcome) |
| 9H | Label-free counterfactual feature definitions passed through the frozen model | Yes (frozen) | Counterfactuals are label-free to compute, but were chosen after 9F/9G |

"Established" below means a reproducible, deterministic property of these
cohorts processed by this extractor. It does not mean the property generalises
to other cohorts, and it does not establish a physical mechanism of transfer.

## 2. Baseline Reproduced

| Survey | F1 | AP | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPCC → DES | 0.871 | 0.918 | 0.860 | 32 | 19 | 16 | 118 |
| SPCC → SDSS-II | 0.520 | 0.948 | 0.773 | 59 | 2 | 197 | 108 |

AP is not comparable across columns: Ia prevalence is 72.4% (DES) and 83.3%
(SDSS). Stage 9E showed that SDSS scores are shifted downward for both
classes (median Ia score 0.28 vs 0.96 for DES; median CC score 0.045 vs 0.25).

## 3. Established Findings

### 3.1 Survey-level feature shifts are not class information (9F)

The DES → SDSS shifts are nearly identical for Ia and CC: mean flux about +3σ
and `time_span` about −3σ in the standardised SPCC frame. They describe the
survey, not the class.

For 96–99% of SDSS objects the mean- and std-flux features lie beyond the
model's largest split value, so the model effectively ignores their SDSS
variation. These features cannot explain the SDSS misses through gradual shifts.

Missed SDSS Ia (197) differ from caught SDSS Ia (108) in having redder
`peak_color_r_minus_i` and `peak_color_i_minus_z`, fainter `r`, and later
`i`/`z` peak times.

### 3.2 SDSS: extractor maxima select noise on shallow photometry (9G)

SDSS observes `griz` simultaneously (all four bands present at every grid
epoch), so the colour features can be compared directly with colours measured
in a single exposure.

| Trace quantity (group median) | SDSS Ia caught | SDSS Ia missed | SDSS CC |
|---|---:|---:|---:|
| Redshift | 0.134 | 0.191 | 0.089 |
| `z` peak SNR | 4.76 | 3.66 | 4.67 |
| `i` peak SNR | 21.3 | 12.1 | 14.1 |
| Extractor `peak_color_i_minus_z` | −0.248 | +0.102 | +0.096 |
| Same-epoch `i−z` at `r` peak | −0.380 | −0.435 | −0.118 |
| `z` max excess over `z` at `r`-peak epoch (σ) | 0.79 | 1.86 | 1.42 |
| `i` max excess over `i` at `r`-peak epoch (σ) | 0.00 | 0.41 | 0.65 |
| Probability Ia | 0.835 | 0.118 | 0.045 |

These are unmatched medians. In the redshift-matched comparison from 9G,
the same-exposure `i−z` difference between missed and caught Ia is +0.08 mag
(missed redder in 51% of pairs), whereas the extractor's `i−z` difference is
+0.40 mag (82% of pairs).

**Finding.** Most of the apparent redness of missed SDSS Ia is produced by the
extractor taking the maximum over noisy `i` and `z` points, not by the
supernovae being redder at a common epoch. The `z` maximum of missed Ia exceeds
the `z` flux at the `r`-peak epoch by a median 1.86σ, against 0.79σ for caught
Ia. `r−i` is partly real: the same-epoch difference is smaller than the
extractor difference but does not vanish.

**Role of redshift.** The SDSS Ia miss rate rises from 33% at z ≤ 0.10 to 97%
at z > 0.25. DES Ia lie at higher redshift (median 0.218 for caught Ia) and are
classified well. The redshift dependence in SDSS is therefore read as acting
through lower signal-to-noise in the shallower survey, not through redshift as
such. This is an interpretation consistent with the trace data; 9G did not
isolate signal-to-noise from redshift experimentally.

### 3.3 DES: an extra observing season pushes peak times out of range (9G)

| Trace quantity (group median) | DES Ia caught | DES Ia missed | DES CC |
|---|---:|---:|---:|
| Redshift | 0.218 | 0.204 | 0.121 |
| Number of seasons in window | 1 | 2 | 1 |
| First observation, rest-frame phase (days) | −43.1 | −172.5 | −52.6 |
| `r` peak SNR | 63.8 | 45.7 | 36.7 |
| Probability Ia | 0.972 | 0.046 | 0.251 |

Missed DES Ia are not at higher redshift than caught ones. Their windows begin
a median 172.5 rest-frame days before peak, because they include an extra
season. The extractor measures time from the first observation, so their
`*_time_of_peak` values exceed anything SPCC produces (SPCC maximum 172–175
days). The model has no training support in that region.

### 3.4 Zero-filling is present but is not the SDSS failure (9G, 9H)

DES never observes two bands at the same timestamp. About 75% of the DES grid
entries are explicit zeros in each band (median 102 grid epochs from 29
nights); SDSS has none. Zero-filling lowers DES `r_mean_flux` by 0.585 dex
relative to the observed-only mean. No selected peak falls on a zero-filled
entry in any group.

## 4. Counterfactual Results (9H, exploratory)

Each counterfactual replaces the definition of specific features with a
label-free alternative and passes the result through the unchanged frozen
model and threshold. Changes in TP and FP are net changes in counts.

| Survey | Counterfactual | F1 | AP | ROC-AUC | TP | FN | TN | FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SDSS | Baseline | 0.520 | 0.948 | 0.773 | 108 | 197 | 59 | 2 |
| SDSS | S1 same-epoch `i−z` | 0.688 | 0.951 | 0.796 | 165 | 140 | 51 | 10 |
| SDSS | S2 same-epoch `r−i` | 0.584 | 0.943 | 0.758 | 128 | 177 | 56 | 5 |
| SDSS | S3 same-epoch colours | 0.769 | 0.946 | 0.791 | 200 | 105 | 46 | 15 |
| SDSS | S4 `r`-peak-epoch summary | 0.759 | 0.948 | 0.787 | 195 | 110 | 47 | 14 |
| SDSS | S5 DES-like grid | 0.520 | 0.948 | 0.773 | 108 | 197 | 59 | 2 |
| SDSS | S6 DES-like grid + S4 | 0.754 | 0.948 | 0.790 | 193 | 112 | 47 | 14 |
| DES | Baseline | 0.871 | 0.918 | 0.860 | 118 | 16 | 32 | 19 |
| DES | D1 single-season window | 0.895 | 0.955 | 0.895 | 128 | 6 | 27 | 24 |

### 4.1 SDSS

- Same-epoch colours (S3) move 93 missed Ia above threshold (net +92 TP) but also
  13 previously rejected CC (FP 2 → 15). ROC-AUC rises from 0.773 to 0.791 and
  AP is unchanged. The main effect is to restore score **location**, not to
  improve **ranking**.
- Same-epoch `i−z` alone (S1) accounts for most of this: 59 missed Ia recovered
  (net +57 TP), with 8 additional FP.
- Same-epoch `r−i` alone (S2) recovers fewer Ia and lowers ROC-AUC slightly.
- The DES-like non-simultaneous grid (S5) changes no prediction (all metrics
  agree to at least three decimals). Combined with S4 (S6) it is no better than
  S4 alone. **Zero-filling is ruled out as the cause of the SDSS misses.**

### 4.2 DES

- Restricting each light curve to a single season (D1) recovers 12 of the 16
  missed Ia (net +10 TP). ROC-AUC rises from 0.860 to 0.895 and AP from 0.918 to
  0.955, so ranking improves as well as location.
- FP also rises from 19 to 24 (5 more of 51 CC above threshold). The gain is
  therefore not uniform across classes.

### 4.3 Uncertainty

No bootstrap or permutation intervals were computed for the counterfactual
metric differences. With 16 missed DES Ia and 51 DES CC, the DES ROC-AUC change
in particular should be treated as a point estimate of unknown precision.

## 5. Hypothesis-Relevant Assessment

| Statement | Evidence | Assessment |
|---|---|---|
| SDSS misses are dominated by passband differences | Same-exposure colours remove most of the missed-vs-caught `i−z` difference; S1/S3 recover most misses without any passband model | **Not supported** |
| SDSS misses are caused by zero-filling | S5 changes no prediction | **Ruled out** |
| SDSS misses arise from extractor maxima on low-SNR `i`/`z` | Redshift-matched tracing (+0.08 vs +0.40 mag), excess-over-peak-epoch σ, S1/S3 | **Established descriptively; exploratory** |
| DES misses arise from multi-season windows | Season count, first-observation phase, D1 | **Established descriptively; exploratory** |
| Remaining SDSS misses are explained | ~105 remain under S3; lower SNR and earlier first observation in group medians | **Open** |
| SDSS discrimination matches DES | ROC-AUC 0.77–0.80 vs 0.86–0.90 under every variant | **Open; not explained** |
| Instrument-aware transformation enables transfer | Not tested in 9F–9H | **Untested** |

## 6. Statistical and Physical Interpretation

### Supported statements

- On these cohorts, both survey failures are dominated by how the historical
  extractor summarises noisy or long light curves, not by passband differences.
- The 16 historical features entangle instrument effects with noise, cadence
  and observing-window effects. The extractor, not only the instrument, is part
  of the operator `Φ ∘ O_B`.
- Score-location changes (F1, TP counts) and ranking changes (ROC-AUC) behave
  differently and must be reported separately. For SDSS, the counterfactuals
  mainly move location.

### Ruled-out statements

- Zero-filling of the shared grid is not the cause of the SDSS misses.

### Open statements

- What limits the remaining ~105 SDSS Ia. Group medians point to lower SNR and
  earlier first observations (median first-observation phase −40.9 vs −24.8
  days), but no causal test has been run.
- Why SDSS ROC-AUC stays below DES under every counterfactual.
- Whether SPCC itself has the non-simultaneous grid and noise-maximum behaviour.
  Without the raw SPCC files it is unknown whether SDSS failed because it lies
  outside the training distribution or because the feature definitions are
  fragile in general.

## 7. Limitations

1. **Labels already seen.** All grouping, tracing choices and counterfactual
   designs followed inspection of the DES and SDSS labels and outcomes. Their
   results cannot be confirmatory on these objects.
2. **Small groups.** 16 missed DES Ia, 51 DES CC and 61 SDSS CC. Group medians
   and counterfactual counts are sensitive to a few objects.
3. **No intervals for 9H.** See Section 4.3.
4. **Medians, not distributions.** The 9G trace table reports group medians;
   overlap between groups is not summarised here.
5. **Redshift and SNR confounded.** SDSS redshift effects are interpreted as
   SNR effects by comparison with DES, not by an experiment that varies one with
   the other held fixed.
6. **Population differences.** CC subtype mixes differ between surveys and from
   SPCC non-Ia; this was not examined in 9F–9H.
7. **Extractor provenance.** The extractor used is the backup copy outside the
   repository. Its identity with the in-repository `feature_pipeline/` is an
   open audit item.

## 8. Implications for the Next Steps

1. Any instrument-aware transformation `T_{B→A}` applied to the 16 historical
   features would be tested on representations dominated by noisy maxima and
   window length. A null result could not be attributed to the physics, and a
   positive result could reflect a change in noise handling. The 16 features
   should therefore be kept frozen as the documented SPCC baseline, not used as
   the vehicle for the physical-transfer test.
2. The real-to-real experiments require newly trained source classifiers in
   any case. Their feature definition and acceptance criteria should be fixed
   before any target evaluation (see the separate design proposal).
3. Because the 9G/9H insights came from these labelled cohorts, any new
   representation informed by them should be confirmed on objects not used in
   9F–9H, or under a frozen preregistration.

## 9. Overall Assessment

Stages 9F–9H **explain most of the gap between DES and SDSS transfer
descriptively, and the explanation is not the one the project set out to
test.** The dominant causes are extractor behaviour on low-SNR photometry and
on multi-season windows, not passband or calibration differences. This is a
negative finding for using the historical features as a test bed for
instrument-aware transfer, and it should be reported as such. It is not
evidence against the instrument-aware hypothesis itself, which has not yet been
tested. All conclusions here are exploratory.

## Reproducibility Note

Before committing, record for each of 9F, 9G and 9H the audit JSON path, its
input and output SHA-256 values, and the flags `classifier_executed` and
`threshold_tuned`. The outputs were produced by the scripts below. They are
listed for provenance; they do not need to be rerun to commit this record.

```bash
/opt/miniconda3/envs/astro-ml/bin/python phase3_real_survey/scripts/diagnose_historical_tier1_16.py
/opt/miniconda3/envs/astro-ml/bin/python phase3_real_survey/scripts/trace_historical_tier1_light_curves.py
/opt/miniconda3/envs/astro-ml/bin/python phase3_real_survey/scripts/sensitivity_historical_tier1_counterfactuals.py
```

This record was written from the stage output tables and project notes. It
does not rerun any analysis or compute new statistics.
