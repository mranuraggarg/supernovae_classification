# Proposal: Feature Representation for the Real-to-Real Experiments

**Date:** 2026-12-12

**Status:** PROPOSAL for PI review. Nothing here is frozen. If accepted, the
agreed version should be frozen under `phase3_real_survey/preregistration/`
with its own SHA-256 **before** any target-survey evaluation.

**Depends on:** Stage 9F–9H Findings Record (`stage9_transfer_diagnostics_assessment.md`).

## 1. Decision

Two representations, with separate roles:

1. **Historical 16 features: frozen baseline.** They stay exactly as they are
   (model, preprocessing, extractor, threshold) for all SPCC experiments and as
   the documented direct-transfer baseline. They are not used as the vehicle for
   the instrument-aware transfer test, because 9G/9H showed their SDSS and DES
   failures are dominated by noisy maxima and window length.
2. **New real-to-real representation (called Φ_RR here): defined in advance.**
   Step 4 trains new source classifiers (SDSS-II → DES and DES → SDSS-II) in
   any case, so a predefined representation costs little. It should avoid the
   failure modes 9G found, so that a later instrument-aware test in step 5 can be
   attributed to the instrument relationship, not to the extractor.

Recommended: adopt both. The rest of this document is a draft of Φ_RR and of
the criteria it must meet.

## 2. Known failure modes Φ_RR must avoid

| Failure mode (from 9G/9H) | Effect | Design response |
|---|---|---|
| Per-band single-point maxima on low-SNR data | Spurious redness of missed SDSS Ia (`z` max 1.86σ above peak-epoch flux) | No single-point maxima. Peak quantities come from a fit or a fixed-epoch estimate |
| Colours from maxima at different epochs | Colour mixes epoch offset with SED | Colours evaluated at one shared reference epoch |
| Window spanning several seasons, time measured from first observation | DES peak times out of training range | One season only; times measured from a reference epoch, not from the first observation |
| Shared zero-filled grid | 75% zeros in DES; dilutes means | Each band uses its own observations; no zero-filling. (Not a cause of SDSS misses, but it couples features to cadence) |
| Absolute flux and flux spread | Survey-level +3σ shifts, ignored by the model for 96–99% of SDSS | Excluded by default (depth- and distance-dependent) |

## 3. Draft definition of Φ_RR

All steps use photometry and redshift only, never class labels.

1. **Season selection.** Take the observing season that contains the epoch of
   highest `r`-band SNR. A season is a run of observations with no gap longer
   than G observer-frame days. *PI to fix G (suggest 60).*
2. **Reference epoch `t_ref`.** Estimate the `r`-band peak time within that
   season by a fixed smooth model fitted to `r` alone (for example a Bazin-type
   parametric curve, fitted by weighted least squares, with a fixed fallback
   when the fit fails). *PI to choose the model and fallback.*
3. **Rest-frame phase.** `phase = (t − t_ref) / (1 + z_helio)`. Using
   spectroscopic redshift is label-free with respect to class, but it should be
   stated as an assumption, because it is not available to a purely photometric
   classifier.
4. **Colours at a shared epoch.** `g−r`, `r−i`, `i−z` at phase 0 and at phase
   +15 days, each from the per-band fitted (or locally interpolated) flux at that
   epoch. For DES, whose bands are taken on the same night but not at the same
   timestamp, this evaluates all bands at one epoch. Each colour carries a
   propagated uncertainty.
5. **Shape features.** `r`-band rise time (fit-based), decline over 15 rest-frame
   days after peak, and width. Optionally the same for `i`.
6. **Coverage flags.** Number of observations within phase [−10, +30] per band,
   and whether `t_ref` is bracketed by observations on both sides. These are
   recorded and used for a prespecified handling rule, not as features.
7. **Missing values.** A feature that cannot be computed is set to missing,
   handled natively by XGBoost, never to zero. The handling rule is fixed in the
   preregistration.
8. **Excluded:** absolute fluxes, flux standard deviations, time since first
   observation, total time span.

The classifier family (XGBoost, binary Ia vs CC) and its hyperparameters should
also be fixed in advance, with the threshold fixed at 0.5 or by a rule applied to
the source survey only.

## 4. Acceptance criteria to freeze before any target evaluation

These checks use **source-survey data only** (or label-free target
quantities). They decide whether Φ_RR is fit for purpose before step 4 starts.

| ID | Check | Uses | Proposed pass rule (PI to confirm) |
|---|---|---|---|
| A1 | Computability | Both surveys, no labels | Every feature computable for ≥ 90% of objects in each survey |
| A2 | Noise robustness | Source survey, its own labels | Degrade DES photometry to SDSS-like SNR by noise injection; median feature shift < 0.25 × the source between-class median difference |
| A3 | Cadence robustness | Source survey, its own labels | Subsample to the other survey's cadence; same rule as A2 |
| A4 | Season robustness | DES, no labels | Feature values unchanged when out-of-season points are added back |
| A5 | Reproducibility | Code | Deterministic; recomputed values agree to 1e-12; code hash in the preregistration |

For the step 4 experiment itself, the preregistration should state:

- **Primary metric:** ROC-AUC (prevalence-independent), with bootstrap 95% CI.
- **Secondary:** F1, TP/FN/TN/FP at the fixed threshold, and AP with its
  prevalence stated. Location (score shift) and ranking (AUC) reported
  separately, as 9H showed they can diverge.
- **Comparison for step 5:** instrument-aware vs direct transfer on the same
  target objects, same classifier and threshold, paired (DeLong or paired
  bootstrap) test of the AUC difference, with the decision rule written in
  advance.

## 5. Contamination caveat

Φ_RR is informed by 9G/9H, which used the labels of the current 185 DES and
366 SDSS objects. Results of Φ_RR on those same objects therefore remain
partly exploratory. A confirmatory evaluation needs either objects not used in
9F–9H or a frozen protocol whose only post-hoc input is the failure-mode list
above. See the feasibility notes (`step3_feasibility_notes.md`).

## 6. Decisions requested from the PI

1. Adopt the two-representation plan (Section 1)?
2. Season gap G, peak-fit model and fallback (Section 3, items 1–2).
3. Whether spectroscopic redshift may be used in features (item 3).
4. Pass thresholds for A1–A3.
5. Which shape features to include (item 5).
