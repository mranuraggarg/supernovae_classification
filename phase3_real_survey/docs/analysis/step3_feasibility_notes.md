# Feasibility Notes Before Step 4 (Real-to-Real Baselines)

**Date:** 2026-12-12

**Status:** PROPOSAL for PI review. The commands below are read-only
inspection steps. Later steps depend on their output and are deliberately not
written yet.

Two checks decide whether step 4 is worth running as designed:

1. **Sample size.** Are there enough securely labelled objects to train in one
   survey and evaluate on an untouched sample of the other?
2. **SPCC structure.** Does SPCC share the non-simultaneous grid and the
   noise-maximum behaviour? This tells us whether SDSS failed because it lay
   outside the training range, or because the feature definitions are fragile
   in general.

## 1. Sample size

### 1.1 Why the current cohorts are tight

The current cohorts have 51 DES CC and 61 SDSS CC. All of them were examined in
9F–9H, so they are not untouched for any representation informed by those
stages.

Approximate ROC-AUC precision (Hanley–McNeil standard error, 95% half-width)
for a single evaluation:

| Ia | CC | AUC 0.80 | AUC 0.86 |
|---:|---:|---:|---:|
| 305 | 61 | ±0.051 | ±0.041 |
| 134 | 51 | ±0.064 | ±0.052 |
| 100 | 30 | ±0.079 | ±0.064 |
| 60 | 20 | ±0.099 | ±0.081 |
| 300 | 100 | ±0.044 | ±0.036 |

The 9H DES single-season change (0.860 → 0.895) is smaller than the
half-width at the current DES size. A paired comparison of two methods on the
same objects (step 5) is tighter than this table suggests, because the two AUCs
are correlated, but an untouched sample of fewer than about 30 CC would still
leave step 5 underpowered for effects of this size.

### 1.2 Where more labelled objects may come from

In order of how little they change the scientific definition of "secure":

1. **Wider redshift range.** The 0.05 ≤ z ≤ 0.30 cut was set for the SPCC
   comparison. For real-to-real work it could be widened, particularly for
   DES (deeper) and for low-z SDSS. Shifts the redshift mix between source and
   target, which must then be reported.
2. **Objects dropped by the griz SNR ≥ 3 rule.** Φ_RR may not need all four
   bands at SNR ≥ 3. A relaxed rule would need to be fixed before counting.
3. **Spectroscopic classes currently excluded.** Both releases carry type
   codes beyond the ones used here (for example lower-confidence spectroscopic
   classes). Adding them trades purity for size; it should be a PI decision
   made before counting by class.
4. **Photometric classifications with host redshifts.** Not secure labels.
   Not recommended for training or evaluation in this test.

Whatever is added, the objects **not** used in 9F–9H form a natural untouched
evaluation sample. The split should be frozen (object IDs and hash) before any
features are computed on them.

### 1.3 Step 0 inspection commands (read-only)

Shows how the cohort script defines types and cuts, and lists the cohort
reports already on disk. Creates and changes nothing. Note: do **not** run
`validate_primary_cohort.py`, which regenerates its reports.

```zsh
cd "/Volumes/AstroSSD/share/github/supernovae_classification"
rg -n "SNTYPE|REDSHIFT|z_helio|0\.05|0\.30|SNR|IGNORE" "phase3_real_survey/scripts/validate_primary_cohort.py"
find "phase3_real_survey" -path "*/data/raw" -prune -o \( -iname "*cohort*" -print \)
ls "phase3_real_survey/data/raw/sdss/SDSS_allCandidates+BOSS/SDSS_allCandidates+BOSS/" | head -20
ls "phase3_real_survey/data/raw/des/DES-SN5YR-1.2/0_DATA/DES-SN5YR_DES/" | head -20
```

**Expect:** the type-code and redshift logic, paths to existing cohort reports,
and the file layout of each raw release. With that output, the next step is a
read-only counting script that tabulates objects by survey, type code,
redshift bin and SNR-rule outcome, without computing any features or reading
any predictions.

## 2. SPCC structure

### 2.1 What needs checking

- Are SPCC `griz` observations at shared or distinct timestamps? (DES real
  data: never shared; SDSS: always shared.)
- What fraction of the SPCC shared grid is zero-filled?
- How far do SPCC per-band maxima sit above the flux at the `r`-peak epoch, in
  σ, compared with SDSS and DES? This is the noise-maximum diagnostic from 9G.
- What is the SPCC distribution of the first-observation phase and number of
  seasons? (The SPCC `*_time_of_peak` maximum is 172–175 days.)

### 2.2 Why it matters

| SPCC outcome | Reading |
|---|---|
| Non-simultaneous like DES, low noise-maximum excess | SDSS failed because it lay outside the training distribution (simultaneous, shallow). The features are fragile mainly out of domain |
| Non-simultaneous, noise-maximum excess comparable to SDSS for faint objects | The features are fragile in general; the model learned to live with noisy maxima at DES-like cadence only |
| Simultaneous | The 9H "DES-like grid" result needs re-reading; DES itself would then be out of domain on grid structure |

### 2.3 Raw files

SPCC is the 2010 Supernova Photometric Classification Challenge DES-design
simulation (the 21,319-object count appears to match the public challenge release; worth confirming). The project
currently holds only the derived feature table
(`data/processed/phase2_tier1_compact_baseline.csv`). The raw per-object light
curves need to be located on the SSD or re-obtained from the public release.

Step 0 (read-only): look for them locally.

```zsh
find "/Volumes/AstroSSD" -maxdepth 6 \( -iname "*SIMGEN_PUBLIC_DES*" -o -iname "*SNPhotCC*" -o -iname "*spcc*" \) 2>/dev/null | head -40
```

**Expect:** a directory of per-object `.DAT` files or a tarball. If nothing is
found, the next step is to obtain the public release and record its hash. If
found, the next step is a read-only script that, per object, counts rows,
unique MJDs and bands per MJD, and then reuses the 9G trace functions on SPCC.

## 3. Proposed order

1. Run the two step-0 blocks and paste the output.
2. Decide on the label-set and redshift expansion (Section 1.2) before any
   counts by class are seen.
3. Freeze the untouched evaluation split.
4. Run the SPCC structure check.
5. Then finalise and freeze Φ_RR and the step 4 protocol.

## Sources

- Sako et al. 2018, *The Data Release of the SDSS-II Supernova Survey*,
  PASP 130, 064002 ([ADS](https://ui.adsabs.harvard.edu/abs/2018PASP..130f4002S)).
- DES Collaboration, *The DES Supernova Program: Light Curves and 5 Yr Data
  Release* ([arXiv:2406.05046](https://arxiv.org/abs/2406.05046)).
