# Gate G1 — Robust representation specification

Version: 0.4.0 (final pre-declared attempt with a Gaussian-process light-curve model; Section 12 overrides earlier sections where they differ)
Drafted: 2026-12-12 (v0.1.0); revised 2026-12-12 (v0.2.0)
Status: **Decisions resolved by the investigator on 2026-12-12. The primary factorial is frozen by the freeze record `preregistration/g1_freeze_record_primary.json`, which holds the SHA-256 of this file, the scripts, the frozen design and the inputs.** The SALT3 sensitivity design (Section 7) is pre-registered here, before any primary output is viewed; its code is written and frozen separately before it runs.
Roadmap: `preregistration/hypothesis_test_go_roadmap.md` v0.3.0, Gate G1
Scripts: `scripts/extract_robust_representation.py`, `scripts/run_representation_operator_factorial.py`
Decision source: the investigator's "G1 Decision Recommendations and AI Agent Handover" (2026-12-12), and the investigator's answers of 2026-12-12: "yes for DG1-8, adopt the revised DG1-11 and yes on the staged DG1-7 approach".

**Information available when this version was written.** The labels of the 551 examined cohort objects (Stages 8C–9H, already exploratory). For all other objects, only the pooled secure-type flag and the label-free G4 availability counts (roadmap v0.2.0, G4). No Ia/CC information about any untouched object. No feature of any untouched object has been computed. The support-rule selection procedure (Section 6.4) was fixed knowing those label-free counts, and it uses them.

---

## 1. Purpose and framing

Define, before any new target-label inspection, a light-curve representation in which the response to passband differences can be separated from the response to cadence, observing window, depth and noise. Then test that separation in simulation only, with a 2×2×2 factorial over the SDSS-II and DES-SN5YR operators.

**What G1 measures.** G1 measures how each observing operator changes the features **within each class group** (Ia; CC pooled; CC by subtype). It does **not** measure how well the features separate Ia from CC. The primary Ia model (Hsiao07 with no host dust) is about 0.2 mag brighter and bluer than a dusty Ia population, while the V19 CC templates include their own dust. Any Ia/CC separation read from this simulation would therefore be exaggerated. Class separability is a G3 question, answered with the frozen classifier, not here.

G1 does not train or apply any classifier. It does not read any real-survey photometry, HEAD table or label.

## 2. Requirements carried from the roadmap, and how they are met

| Roadmap requirement | This specification |
|---|---|
| No zero-filled shared-grid statistics | No grid. Every feature comes from a fit to the observed epochs only. |
| Colours from a common epoch, not independent per-band maxima | Colours are read from a joint multi-band model at one epoch, the model r-band maximum (DG1-3 (a)). Same-exposure SDSS colours may be reported as a diagnostic only. |
| A season window chosen without labels, redshift or fitted class | The season with the largest summed positive detection significance (Section 3.2). |
| Each feature has a stated physical meaning and operator sensitivity | Section 3.4. The sensitivities are expectations for the factorial to test. |
| Identical computation for both surveys | One code path, one observation rule, one support rule. No survey argument exists in the extractor. |
| One FLUXCALERR rule for all surveys (G0 record, Section 7) | Keep finite FLUXCAL and finite FLUXCALERR > 0, for every survey. |
| Class-mixed, not Hsiao-only, library | Normal Ia plus 66 V19 core-collapse templates (Section 4.2), with a mandatory diverse-Ia sensitivity factorial (Section 7). |

"Class-agnostic" means that the operators, the representation and the eventual transformation T never use an object's class. The simulation knows each template's class only to generate it and to report results by class.

## 3. Representation (unchanged from v0.1.0 except the support rule)

### 3.1 Observation rule

Keep griz observations with finite MJD, finite FLUXCAL and finite FLUXCALERR > 0. Nothing else is removed.

### 3.2 Season window (DG1-5)

1. Sort the epochs and split them into seasons wherever consecutive epochs (any band) are more than 45 days apart.
2. Score each season by S = Σ max(F/σ, 0)².
3. Keep the season with the largest S. A tie goes to the earliest season.

The extractor records the share of S carried by the single largest point (`season_score_max_point_share`), so the simulation can report whether one extreme point dominates the choice. The factorial reports how often the chosen season contains the true r-band maximum.

### 3.3 Support rule and model

- **Support (DG1-1):** a band is supported if it has at least one observation with F/σ ≥ 3 inside the chosen season. The object is accepted if r is supported and at least `MIN_SUPPORTED_BANDS` bands are supported. **Both values, 4 and 3, are evaluated on the same simulated objects and noise draws.** The rule used for G2–G5 is selected by the pre-registered procedure in Section 6.4. Only supported bands enter the fit; features that need an unsupported band are missing (NaN), never imputed.
- **What a missing band removes** (corrects the decision brief, which said one colour):

  | Missing band | Reference colours still defined | Lost features |
  |---|---|---|
  | g | r−i, i−z | g−r, its late colour, τ_fall,g |
  | r | — | object rejected (r is required) |
  | i | g−r | r−i, i−z, both their late colours, τ_fall,i |
  | z | g−r, r−i | i−z, its late colour, τ_fall,z |

  The factorial therefore reports accepted objects by which band is missing, not only by the number of supported bands.
- **Model (DG1-4):** one joint fit to all supported bands in the season:

  F_b(t) = A_b · exp(−(t − t₀)/τ_fall,b) / (1 + exp(−(t − t₀)/τ_rise))

  t₀ and τ_rise are shared; A_b and τ_fall,b are per band. Weighted least squares with the reported FLUXCALERR (scipy `least_squares`, trust-region, three deterministic starting points). Covariance from the Jacobian, not rescaled by χ².
- **Rejection rules, all label-free.** Support stage: no valid observation; r unsupported; too few supported bands. Extraction stage: fewer observations than parameters + 1; fit not converged; any parameter at a bound; reference epoch undefined (τ_fall,r ≤ τ_rise); reference epoch not bracketed by r-band observations. If the late epoch is not bracketed, only the three late colours are missing. Each rejection is labelled with its stage (`support` or `extraction`) so the two denominators in Section 6.2 can be computed.

### 3.4 Features (DG1-6)

t_ref is the model r-band maximum. t_late = t_ref + 20(1 + z) observer days. Times are divided by (1 + z) using the spectroscopic redshift. No K-correction. No peak brightness.

| Feature | Physical meaning | Expected sensitivity: P | C | N |
|---|---|---|---|---|
| `tau_rise` | Rest-frame rise timescale, shared by all bands | Weak | Strong | Moderate |
| `tau_fall_{g,r,i,z}` | Rest-frame decline timescale per band | Moderate | Moderate | Moderate |
| `color_{g−r, r−i, i−z}_ref` | Colour at t_ref | **Strong** | Weak if t_ref bracketed | Moderate |
| `dcolor_{g−r, r−i, i−z}_late` | Colour change over 20 rest days after t_ref | Strong | Moderate | Strong at SDSS depth |

## 4. Operator factorial (simulation only)

### 4.1 Cells

Every simulated object, a fixed (template, redshift, realization), is observed through eight operators, named in P, C, N order:

| Factor | Level S | Level D |
|---|---|---|
| P, passband responses | Pinned SDSS responses (`kcor_SDSS_Bessell90_BD17.fits.gz`) | Pinned DECam responses (`DECam_{g,r,i,z}.dat`) |
| C, cadence and window | An SDSS `SDSS_3year.SIMLIB` entry | A DES `DES-SN5YR_DES.SIMLIB` entry |
| N, depth and noise | SDSS per-epoch conditions with the SDSS FLUXERR maps | DES per-epoch conditions with `FLUXERRMODEL_SIM`, host-photon term and template noise |

SSS and DDD are the two real operators.

**Calibration (handover Section 7).** In G1, P changes the response curves only, under one AB convention (FLUXCAL zeropoint 27.5 for both surveys). This isolates the spectral-response contribution. The second contrast the handover asks for, responses plus independently documented calibration offsets, belongs to G2, where T must carry calibration. Before any offset is applied in G2, it must be checked that the released photometry does not already include it.

### 4.2 Generation

**Reused unchanged** from the frozen Stage 3C runner (`run_stage3c_production_monte_carlo.py`, SHA-256 recorded): SIMLIB parsing; the anchor-eligible LIBID pools (hash-checked against Stage 3C); the peak-anchor rule; the deterministic LIBID permutation; SNANA baseline variance; the SDSS FLUXERR maps; the DES FLUXERRMODEL_SIM scale; the Stage 3D.7 DES host-photon fixture; the pinned responses.

**Physical amplitudes (DG1-8, resolved).**
- Flux: FLUXCAL = 10¹¹ · ∫ f_obs λ T dλ / ∫ (c · 3631 × 10⁻²³ / λ²) λ T dλ (AB, zeropoint 27.5), with f_obs the rest-frame template redshifted, dimmed by (10 pc / d_L)², and divided by (1 + z) for bandwidth.
- Cosmology: flat ΛCDM, H₀ = 70 km s⁻¹ Mpc⁻¹, Ω_m = 0.3.
- **Ia (Hsiao07):** peak rest-frame Bessell B absolute magnitude M_B(Vega) = −19.25 with Gaussian scatter σ = 0.50 mag. Source: Richardson et al. 2014, AJ 147, 118 (arXiv:1403.5755), Table 1, normal Ia, bias-corrected, N = 239, H₀ = 70. It is **unstandardized** scatter of host-extinction-corrected magnitudes: no stretch or colour correction, which is what an observed classification input looks like. Conversion to AB: synthetic photometry of CALSPEC `alpha_lyr_stis_010` through `Bessell90_K09/B.dat` gives m_AB(Vega) = −0.1207 with Vega B = 0, so M_B(AB) = −19.3707 (the `stis_005` spectrum gives −0.1081; the difference is 0.013 mag). Richardson et al. do not name the photometric system of their B magnitudes; the Vega convention is an assumption, recorded here.
- **CC:** V19 templates (`NON1ASED.V19_CC_noHostXT`) at their native 10 pc flux, with WGT, MAGOFF and MAGSMEAR from the DES-SN5YR Pippin inputs `sim_ii_v19_li11revised_nodust.input` and `sim_ibc_v19_li11revised_nodust.input` (SHA-256 recorded). The scatter is Gaussian in magnitude with σ = MAGSMEAR.
- **Known limitation.** The Hsiao Ia carry no host dust; the V19 CC templates include their own. The simulated Ia are therefore brighter and bluer than a dusty population (Richardson et al. use a mean host extinction of 0.237 mag for Ia where none is measured). This is the reason for the within-class framing in Section 1.

**Class-mixed library (DG1-7, staged).** Ia: Hsiao07, the frozen Stage 3C template. CC: the 66 V19 templates (IIn 6, II 23, IIb 11, Ib 13, Ic 7, Ic-BL 6). All V19 templates are nearby supernovae, none from SDSS-II or DES. The K10 templates are deliberately not used, because many are SDSS-II objects.

**Noise and cadence (DG1-9).** Primary donor rule `same_band_cyclic`: in a mixed cell (C ≠ N), the k-th band-b epoch of the cadence entry takes the conditions of the (k mod n_b)-th band-b epoch of the noise survey's entry; if that entry has no band-b epoch, the next of up to 20 entries of the same deterministic sequence is used. Common random numbers: cells with the same cadence share their standard-normal draws.

**Strata and host (DG1-10).** SDSS 82N/82S and DES SHALLOW/DEEP alternate by realization (all four combinations balanced). DES SBMAG from {22.5, 24.5, 26.5}. One host-photon fixture (Stage 3D.7).

**Seeds.** PCG64, seeds from SHA-256 of `phase3-g1-factorial-v0|purpose|template|z|realization|…`. No Stage 3C random stream is reused. Sharding (`--shard I/N`) does not change any seed or LIBID: shards 0/2 and 1/2 reproduced a single run record for record.

### 4.3 Design size (DG1-2, DG1-12)

- Redshift grid: 0.02, 0.03, 0.04, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70 (14 points). The low points cover the 29 untouched four-band SDSS candidates below z = 0.05 without reading their features or classes.
- 800 realizations per redshift for Ia; 40 per redshift for each of the 66 CC templates (2,640).
- 3,440 objects × 14 redshifts = 48,160 objects, × 8 cells = 385,280 branch records, each extracted under both support rules (the 3-band rule is re-fitted only where the 4-band rule fails on support).

## 5. Quantities reported (per support rule, class group, redshift and feature)

- **Denominators**, per cell: observational support (supported / all), extraction reliability (accepted / supported), overall usable yield (accepted / all); for CC also weighted by WGT.
- **Paired completeness**: objects accepted in all eight cells, and the total.
- **Accepted objects by missing band.**
- **Effects**, on objects accepted in all eight cells, with ±1 coding: E_X = ¼ Σ sign · y for X ∈ {P, C, N, PC, PN, CN, PCN}, each with a bootstrap 95% interval (2,000 resamples); the four simple passband effects (one per C×N combination); the between-object spreads s_SSS and s_DDD; the shift DDD − SSS. CC groups are WGT-weighted.
- **Recovery** against the noiseless synthetic-photometry truth, in SSS and DDD: median colour bias, 68% and 95% pull coverage; t_ref bias in rest days.
- **Season choice**: rate at which the chosen season contains the true r-band maximum, by cadence and class group; the median and 90th percentile of the largest point's share of the season score.

## 6. G1 pass criteria (DG1-11, revised; frozen)

### 6.1 Scope

- Primary features F_P: `color_g_minus_r_ref`, `color_r_minus_i_ref`, `color_i_minus_z_ref`.
- Class groups evaluated: Ia and CC_pooled (WGT-weighted). Subtypes are reported only.
- Directions, each evaluated separately: SDSS → DES (target operator DDD) and DES → SDSS (target operator SSS). Neither is prioritized here (handover Section 8); the roadmap's transfer-direction decision stays open.

### 6.2 C4 — Extraction regime (revised 95% rule; roadmap amendment v0.3.0)

A redshift belongs to the **adopted regime** if, in both pure cells SSS and DDD:
- extraction reliability (accepted / supported) ≥ 95% for Ia and for CC_pooled (weighted), and
- the Ia overall usable yield (accepted / all) ≥ 95%.

CC support and CC overall yield are reported with no threshold. A faint CC that SDSS cannot detect is an observational limit, not a failure of the representation, and the real confirmation sample has the same limit. This replaces the roadmap v0.2.0 text "≥ 95% of simulated objects accepted in each pure cell". The change is recorded as roadmap amendment v0.3.0, made before the production run and before any production output was seen.

### 6.3 Per-feature criteria, at every regime redshift with a target sample, for each class group

Let n_t be the **provisional target size**: the G4 pooled count of secure, unexamined objects in the target survey, in the G4 redshift bin that contains z, under the support rule being evaluated (4-band: 4/4 count; 3-band: 4/4 + 3/4 count). G3 may only lower n_t. Redshifts with n_t = 0 are skipped.

- **C1 Detectability.** |E_P| ≥ 3 · s_t / √n_t, where s_t is the between-object spread in the target operator (s_DDD for SDSS → DES, s_SSS for DES → SDSS). **And** the family-wise interval for E_P excludes 0: the bootstrap 95% half-width rescaled to the Bonferroni level 0.05 / m, where m = (number of primary features) × (number of regime redshifts) × (number of class groups).
- **C2 Separation.** |E_C| ≤ 0.5 |E_P| and |E_N| ≤ 0.5 |E_P|.
- **C3 Interactions.** All four simple passband effects have the sign of E_P, and |E_PC|, |E_PN|, |E_PCN| ≤ 0.5 |E_P|. (E_CN is reported only; it does not involve the passbands.)
- **C5 Recovery.** In the target operator: |median colour bias| ≤ 0.05 mag, and 68% pull coverage in [0.60, 0.80].

A feature **passes in a direction** if C1, C2, C3 and C5 hold for both class groups at every regime redshift with n_t > 0, and there are at least 2 such redshifts.

**G1 passes in a direction** (for the primary factorial and a given support rule) if the regime is non-empty and at least one primary feature passes. A feature that fails C2 or C3 is not usable as an uncorrected passband signal; it may enter T (G2) only with the cadence or noise term modelled separately, which requires a roadmap amendment.

**C1 and G3 answer different questions.** C1 is a feature-level screening criterion. Passing it does not establish power for the paired log-loss endpoint, which G3 computes separately.

### 6.4 Support-rule selection (DG1-1, pre-registered)

Evaluate Sections 6.2–6.3 under both rules on the same objects.

| Outcome | Selected rule |
|---|---|
| Both pass (in at least one direction) | The rule with the larger provisional target size inside its passing regime (summed over the regime's G4 bins, best passing direction). Ties go to the 4-band rule. |
| Only the 3-band rule passes | 3 of 4 with r required |
| Only the 4-band rule passes | 4 of 4 |
| Neither passes | G1 NO-GO for the primary factorial |

Missing-feature handling under the 3-band rule is covered because C5 and C1 are evaluated on the 3-band rule's own accepted objects, which include the objects with a missing band. The selection is made once, by the script, from the frozen summary.

### 6.5 Known-behaviour finding recorded before the production run

The noise-free known-behaviour run (12 Hsiao objects at z = 0.05 and 0.15, noise scale 0) reproduced the true passband effect on the reference colours: median |E_P − true ΔP| = 0.008 mag, maximum 0.047 mag (pass condition: median < 0.02 over ≥ 10 checks). It also showed |E_N| up to 0.165 mag for g−r at z = 0.05 **with no noise added**. The joint Bazin model does not fit the Hsiao light curve exactly, so the fitted colour depends on the error weights, which differ between the S and D noise operators. The factorial attributes that to N. **This may make g−r fail C2.** The model was not changed after this finding; it is recorded here so that a C2 failure of g−r is not later read as a surprise.

### 6.6 Alternative-donor sensitivity (pre-registered, DG1-9)

The full primary design is re-run with `condition_donor_rule = same_band_random` (run label `donor_random`): the donor epoch for each band is drawn at random from the noise survey's band-b epochs instead of cyclically. The G1 verdict and the selected support rule are compared with the primary run. If either changes, the primary result is reported as donor-dependent, and G1 does not proceed to G2 without an investigator decision.

## 7. Diverse-Ia sensitivity factorial (DG1-7, staged; pre-registered now, run later)

The handover makes this sensitivity mandatory. Its design is fixed here, before any output of the primary factorial is viewed. Its code is written and frozen, with its own freeze record, before it runs.

### 7.1 Model and population

- **SED model:** SALT3.DES5YR (`$SNDATA_ROOT/models/SALT3/SALT3.DES5YR`, SHA-256 to be recorded), flux = x₀ [M₀ + x₁ M₁] · exp(c · CL(λ)), with the host component set to zero. Rest phases −20 to +50 days, rest wavelengths 2800–8000 Å (`RESTLAMBDA_RANGE` in `SALT3.INFO`). Flux outside the phase range is zero, as for Hsiao.
- **Population:** asymmetric Gaussians from Scolnic & Kessler 2016, ApJL 822, L35 (arXiv:1603.01559), Table 1, row "All", G10 scatter model:
  - c: c̄ = −0.043, σ₋ = 0.052, σ₊ = 0.107;
  - x₁: x̄₁ = 0.945, σ₋ = 1.553, σ₊ = 0.257;
  - c and x₁ drawn independently (the paper reports their reduced covariance below 5%).
  - Truncation at |c| ≤ 0.3 and |x₁| ≤ 3, the common SALT range; recorded as an assumption.
- **Luminosity:** the x₀ of each object is set so that its rest-frame Bessell B AB peak magnitude, computed for x₁ = c = 0 by the same synthetic photometry as Section 4.2, is M₀ − α x₁ + β c + δ, with:
  - M₀ = −19.365 at H₀ = 70 (Kessler et al. 2019, arXiv:1811.02379, DES simulations). Treating SALT's m_B convention as Bessell B AB is an approximation of about 0.1 mag, recorded here.
  - α = 0.14, β = 3.1 (Scolnic & Kessler 2016, the values that reproduce the data with the G10 model).
  - δ ~ N(0, 0.10) mag, coherent (grey) intrinsic scatter. SK16 give σ_int ≈ 0.101 at z > 0.1 before their correction. The G10 chromatic scatter model needs SNANA, which is not installed; it is not reproduced. This is a stated simplification.
- **CC library, operators, redshift grid, realizations, seeds:** identical to the primary design. The CC records must reproduce the primary run's CC records exactly; this is checked.

### 7.2 Band validity

A band is simulated only if its whole response (transmission ≥ 1% of its maximum) lies inside 2800–8000 Å after division by (1 + z). Otherwise the band has no observations, and features that need it are missing. Consequences, stated in advance: the z band drops out at low redshift and the g band at the highest redshifts, so the 4-band rule cannot be tested with SALT3 over much of the grid, and some primary colours are not evaluable at some redshifts.

### 7.3 Evaluation and interpretation

The same criteria (Section 6) and support-rule procedure are applied. A primary colour that is not evaluable at a redshift is skipped there; if a direction has fewer than 2 evaluable regime redshifts for every primary colour, the SALT3 result for that direction is **not evaluable**.

| Hsiao07 primary | SALT3 diverse Ia | G1 interpretation |
|---|---|---|
| Pass | Pass | GO, subject to the remaining criteria and the donor sensitivity |
| Pass | Fail | NO-GO for a robust representation claim |
| Fail | Pass | Investigate model dependence before proceeding; no GO |
| Fail | Fail | NO-GO |
| Pass | Not evaluable | No automatic GO: investigator decision, recorded as a roadmap amendment |

### 7.4 Provenance caveats

- SALT3.DES5YR was trained on spectroscopically confirmed Ia that include SDSS-II and DES objects (`SALT3.INFO`; training data in `$SNDATA_ROOT/lcmerge/SALT3TRAIN_K21`).
- The SK16 populations were fitted to samples including SDSS-II Ia.
- Both are population-level inputs: no individual object's class or photometry enters the simulation. They are used only for this sensitivity, kept apart from G2 and G3 unless independently cleared.
- **No one may compare untouched object identifiers with the SALT3 training list.** A match would reveal that the object is an Ia.

## 8. Known limitations

- The primary Ia model is one spectral sequence with luminosity scatter: many realizations measure the operators, not Ia diversity. Section 7 addresses this.
- No host dust for Ia (Section 4.2).
- Flux outside a template's phase range is zero, as in Stage 3C; SNANA extrapolates late-time flux. This affects long CC plateaus.
- One controlled DES host; SDSS has no host term, as in Stage 3C.
- No spectroscopic selection: the simulation measures operator response, not the selection of the real cohorts.
- The provisional n_t comes from the pooled secure count, which mixes Ia and CC in unknown proportions. G3 may only lower it.

## 9. Implementation status (2026-12-12)

Tests with known behaviour (handover step 5), all on the final code:
- `extract_robust_representation.py --self-test` (analytic light curves): 10/10 checks pass, including the new 3-band support check (a missing z or i removes exactly the features in Section 3.3) and the rejection-stage labels. Output: `results/g1_robust_representation/self_test/representation_self_test.json`.
- `run_representation_operator_factorial.py --mode known` (noise-free Hsiao): pass; see Section 6.5.
- `--mode smoke` (30 objects, 240 records): runs end-to-end; summary and criteria code run; season choice contains the true peak in 100% of cases except SDSS-cadence CC (18/20). Flagged `NOT_FOR_ANALYSIS`, scratch location, not kept, not used for any choice.
- Sharding: two shards reproduce the single run record for record.
- `--mode production` refuses to run unless the design JSON is marked `FROZEN`.


## 11. Amendment v0.3.0 (2026-12-13): post-hoc, after the v0.2.0 primary result

**Why.** The frozen v0.2.0 primary factorial was a G1 NO-GO: the extraction regime (Section 6.2) was empty under both support rules (best extraction reliability about 0.93 for Ia and 0.4 to 0.7 for CC). That result stands as recorded in `results/g1_robust_representation/factorial_production_primary/`. A label-free diagnostic found that the rejections were dominated by fitted timescales at their bounds (mostly CC τ_fall in i and z, and τ_rise), and that the remaining Ia losses were mainly an r-band maximum outside the season's r-band data (SDSS) and missing r detections (DES). The investigator approved this amendment ("yes option 2", then "yes" to the proposal below).

**Information state.** This amendment was made **after seeing v0.2.0 simulation output** (denominators, rejection reasons, and a small diagnostic re-run with the amended code). No real-survey label, photometry or untouched-object feature was read. It is a post-hoc change and must be reported as such.

**Changes.**
1. *Censored timescales (Section 3.3).* Only t₀ or an amplitude at a bound rejects the object. A timescale (τ_rise or τ_fall,b) at a bound is censored: the fit is kept; that timescale feature and the late colours using band b are missing; reference colours are kept. The t_ref bracketing rule still applies.
2. *Loss classification (Sections 3.3 and 5).* "Too few observations for the model" becomes a support-stage loss. A new pre-fit, label-free support condition, **peak coverage**: the brightest r-band point of the chosen season must have an r-band observation before it and one after it (`peak_not_covered` otherwise).
3. *Regime rule (Section 6.2, replaces the Ia overall-yield condition).* A redshift is in the regime if, in SSS and DDD: extraction reliability ≥ 95% for Ia and for CC_pooled (weighted), and the Ia **band-support rate** (fraction of all objects with r supported and at least the rule's number of supported bands) ≥ 95%. Peak-coverage and too-few-points losses are reported separately by class and redshift with no threshold.
4. Everything else in Sections 4 to 7 is unchanged, including all C1 to C5 numbers, the support-rule selection, the interpretation table, the SALT3 and donor sensitivities, and the random-number namespace: the v0.3.0 run simulates exactly the same objects, LIBIDs and noise as v0.2.0, so the two differ only in extraction and the regime rule.

**Tests on the amended code.** Extractor self-test 10/10 pass. Known-behaviour (noise-free) run unchanged: median |E_P − true ΔP| = 0.008 mag, pass. Diagnostic (60 Ia and 2 per CC template at z = 0.05, 0.2 and 0.4): extraction reliability 0.95 to 1.00 for Ia and CC in both pure cells; peak-coverage losses about 0 to 10%; Ia band support 0.92 to 1.00 at the low redshifts.

**Superseded.** The SALT3 v0.2.0 sensitivity run stopped incomplete when the session ended (no manifests). It is not used. The SALT3 and donor sensitivities are re-frozen against v0.3.0.


## 12. Amendment v0.4.0 (2026-12-13): final attempt, Gaussian-process model

**Status: declared in advance as the last G1 attempt.** The investigator chose this option ("ok let us try (b) only") after the v0.3.0 primary NO-GO. If v0.4.0 does not pass under the unchanged criteria, G1 is recorded as an informative negative for broad-band light-curve colours at these depths, and no further representation is tried within G1.

**Why.** The v0.3.0 primary factorial (Section 11 rules, Bazin model) had a non-empty regime (z 0.04 to 0.35 under the 3-band rule) but failed C5 almost everywhere: the Bazin model's misfit to the true light curves gave colour biases up to 0.2 mag that its fit covariance did not include (68% coverage often 0.03 to 0.5), worst at high SNR. CC passband effects were also small against CC diversity (C1). The v0.3.0 NO-GO stands, recorded in `results/g1_robust_representation/factorial_production_primary_v030/`.

**Information state.** Made after seeing v0.2.0 and v0.3.0 simulation output. No real-survey label, photometry or untouched-object feature read. Post hoc; must be reported as such, together with the fact that this is the third representation tried.

**What changes: the light-curve model only** (`scripts/extract_robust_representation_gp.py`, selected by the design key `extractor_script`). Everything before the fit (observation rule, season, support, points count, peak coverage) is the v0.3.0 code, imported unchanged.
- Model: per season, independent Gaussian processes for the supported bands, sharing amplitude η and time scale ℓ_t (Matern-3/2 in observer time; bands decoupled by a fixed 300 Å squared-exponential in nominal band wavelength g 4800, r 6250, i 7650, z 9000 Å, one table for both surveys). Zero mean on flux scaled by the season's largest |flux|. η and ℓ_t (2 to 100 d) by maximum marginal likelihood from three deterministic starts.
- t_ref: maximum of the r-band predictive mean (0.25 d grid), strictly inside the r-band observations; t_late as before.
- Colours: from predictive means; uncertainty = half the 16 to 84% range of colours from 400 seeded posterior samples, each read at its own r-band maximum within ±10 d (0.5 d grid), so the t_ref uncertainty is carried. A colour is missing if a predicted flux is not positive or > 5% of samples give an undefined colour.
- Timescales: half-maximum rise (r) and decline (per band) times on the predictive means, rest frame; missing if the half level is not reached inside the data. Not primary features; no uncertainty.

**Design choice made on synthetic data only.** A GP coupled across bands (fixed 6000 Å or fitted wavelength scale) shrank colours in the analytic self-test (bias up to 0.03 mag, 68% coverage 0.07 to 0.6); decoupled bands gave bias ≤ 0.011 mag and coverage 0.73 to 0.82. The choice was made on the analytic self-test, then checked once on a small simulation (40 Ia and 1 per CC template at z = 0.05 and 0.2): extraction reliability 0.92 to 1.00, colour biases mostly ≤ 0.02 mag (one CC r−i −0.054 at n = 10), coverage 0.60 to 0.97. Noise-free Hsiao known-behaviour test: pass (median |E_P − true ΔP| 0.010 mag); the zero-noise E_N artefact falls from 0.165 to 0.078 mag.

**Unchanged:** all criteria C1 to C5 and their numbers (including the 68% coverage window 0.60 to 0.80, which also fails over-coverage), the regime rule of Section 11, the support-rule selection, the interpretation table, the SALT3 and donor sensitivities, and the simulated objects (same namespace and seeds as v0.2.0 and v0.3.0).

## 10. Change log

| Version | Date | Change | Target-label information available |
|---|---|---|---|
| 0.1.0 | 2026-12-12 | First draft | As stated in v0.1.0 |
| 0.2.0 | 2026-12-12 | Decisions resolved from the investigator's handover and answers: Ia luminosity sourced (DG1-8); revised DG1-11 with interactions, two denominators, direction-specific detectability and multiple-comparison control; support-rule comparison and selection pre-registered (DG1-1); redshift grid extended to 0.02–0.70 and realizations doubled (DG1-2, DG1-12); diverse-Ia SALT3 sensitivity and alternative-donor sensitivity pre-registered (DG1-7, DG1-9); within-class framing; missing-band table corrected; known-behaviour E_N finding recorded | Unchanged: no Ia/CC information about any untouched object; label-free G4 counts used in the support-rule selection |
| 0.3.0 | 2026-12-13 | Post-hoc amendment after the v0.2.0 NO-GO (Section 11): censored timescales, loss classification with a peak-coverage support condition, regime rule on Ia band support instead of Ia overall yield | v0.2.0 simulation output seen; no real-survey labels or untouched-object features |
| 0.4.0 | 2026-12-13 | Final pre-declared attempt (Section 12): Gaussian-process light-curve model; criteria unchanged | v0.2.0 and v0.3.0 simulation output seen; no real-survey labels or untouched-object features |
