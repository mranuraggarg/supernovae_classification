# Gate G1 — Robust representation specification

Version: 0.1.0 (DRAFT)
Drafted: 2026-12-12
Status: **DRAFT — NOT FROZEN.** Nothing here is binding until the open decisions in Section 6 are resolved by the investigator and the specification is frozen with recorded SHA-256 hashes.
Roadmap: `preregistration/hypothesis_test_go_roadmap.md` v0.2.0, Gate G1
Scripts: `scripts/extract_robust_representation.py`, `scripts/run_representation_operator_factorial.py`

**Information available when this draft was written.** The labels of the 551 examined cohort objects (Stages 8C–9H, already exploratory). For all other objects, only the pooled secure-type flag and the label-free G4 availability counts (roadmap v0.2.0, G4). No Ia/CC information about any untouched object. No feature of any untouched object has been computed. The choices proposed below are therefore made with knowledge of the availability counts, but with no class information.

---

## 1. Purpose

Define, before any new target-label inspection, a light-curve representation in which the response to passband differences can be separated from the response to cadence, observing window, depth and noise. Then test that separation in simulation only, with a 2×2×2 factorial over the SDSS-II and DES-SN5YR operators.

G1 does not train or apply any classifier. It does not read any real-survey photometry, HEAD table or label.

## 2. Requirements carried from the roadmap, and how this draft meets them

| Roadmap requirement | This draft |
|---|---|
| No zero-filled shared-grid statistics | No grid. Every feature comes from a fit to the observed epochs only. |
| Colours from a common epoch, not independent per-band maxima | Colours are read from a joint multi-band model at one epoch, the model r-band maximum. See decision DG1-3 on same-exposure colours. |
| A season window chosen without labels, redshift or fitted class | The season with the largest summed positive detection significance (Section 3.2). It uses only fluxes and their errors. |
| Each feature has a stated physical meaning and operator sensitivity | Section 3.4. The sensitivities are expectations for the factorial to test, not findings. |
| Identical computation for both surveys | One code path, one observation rule, one support rule. No survey argument exists in the extractor. |
| One FLUXCALERR rule for all surveys (G0 record, Section 7) | Keep finite FLUXCAL and finite FLUXCALERR > 0, for every survey. |
| Class-mixed, not Hsiao-only, class-agnostic library | Normal Ia plus 66 V19 core-collapse templates (Section 4.2). See DG1-7 for the interpretation of "class-agnostic". |

## 3. Representation

### 3.1 Observation rule

Keep griz observations with finite MJD, finite FLUXCAL and finite FLUXCALERR > 0. Nothing else is removed. The rule is the same for every survey.

### 3.2 Season window

1. Sort the epochs and split them into seasons wherever consecutive epochs (any band) are more than 45 days apart (DG1-5). This is the gap used by the Stage 3C peak-anchor rule.
2. Score each season by S = Σ max(F/σ, 0)², over all its observations.
3. Keep the season with the largest S. A tie goes to the earliest season.

The rule reads no label, no redshift and no fit output. It is meant to remove the multi-season baselines that drove the Stage 9G/9H DES misses.

### 3.3 Support rule and model

- **Support (DG1-1, open):** a band is supported if it has at least one observation with F/σ ≥ 3 inside the chosen season. The object is accepted if r is supported and at least `MIN_SUPPORTED_BANDS` bands are supported. The draft code uses 4; the open choice is 3 or 4. Only supported bands enter the fit.
- **Model (DG1-4):** one joint fit to all supported bands in the season:

  F_b(t) = A_b · exp(−(t − t₀)/τ_fall,b) / (1 + exp(−(t − t₀)/τ_rise))

  t₀ and τ_rise are shared; A_b and τ_fall,b are per band. Weighted least squares with the reported FLUXCALERR (scipy `least_squares`, trust-region, three deterministic starting points). Parameter covariance comes from the Jacobian and is not rescaled by χ².
- **Rejection rules, all label-free:** no valid observation; required band unsupported; too few supported bands; fewer observations than parameters + 1; fit not converged; any parameter at a bound; reference epoch undefined (τ_fall,r ≤ τ_rise); reference epoch not bracketed by r-band observations. If the late epoch (Section 3.4) is not bracketed, only the three late-colour features are set missing.

### 3.4 Features

t_ref is the model r-band maximum, t₀ + τ_rise·ln(τ_fall,r/τ_rise − 1). t_late = t_ref + 20(1 + z) observer days. Times are divided by (1 + z), using the spectroscopic redshift, to give rest-frame timescales (DG1-6). No K-correction is applied, because a K-correction needs an assumed SED and therefore a class.

Each feature has a delta-method uncertainty from the fit covariance.

| Feature | Physical meaning | Expected sensitivity: passbands (P) | cadence and window (C) | depth and noise (N) |
|---|---|---|---|---|
| `tau_rise` | Rest-frame rise timescale, shared by all bands | Weak; the shared parameter is dominated by the best-sampled bands | Strong; needs pre-maximum epochs | Moderate; early points have low SNR |
| `tau_fall_{g,r,i,z}` | Rest-frame decline timescale per band | Moderate; a fixed band samples a different rest wavelength in each system | Moderate; depends on post-maximum coverage | Moderate |
| `color_{g−r, r−i, i−z}_ref` | Colour at the common epoch t_ref | **Strong**; this is where the passband difference should appear | Weak if t_ref is bracketed (interpolation) | Moderate; flux ratios are biased at low SNR |
| `dcolor_{g−r, r−i, i−z}_late` | Colour change over 20 rest-frame days after t_ref | Strong | Moderate; needs late coverage | Strong at SDSS depth |

QC quantities kept with each object but not proposed as features: number of fitted observations, supported bands, χ²/dof, season index, whether t_late is bracketed.

Not included (DG1-6): peak brightness. It carries class information but depends on distance and on the K-correction, so it would mix redshift into the passband comparison.

## 4. Operator factorial (simulation only)

### 4.1 Cells

Every simulated object, a fixed (template, redshift, realization), is observed through eight operators:

| Factor | Level S | Level D |
|---|---|---|
| P, passbands and calibration | Pinned SDSS responses (`kcor_SDSS_Bessell90_BD17.fits.gz`) | Pinned DECam responses (`DECam_{g,r,i,z}.dat`) |
| C, cadence and observing window | An SDSS `SDSS_3year.SIMLIB` entry | A DES `DES-SN5YR_DES.SIMLIB` entry |
| N, depth and noise | SDSS per-epoch conditions with the SDSS FLUXERR maps | DES per-epoch conditions with `FLUXERRMODEL_SIM`, host-photon term and template noise |

SSS and DDD are the two real operators. The **main effect** of a factor on a feature is, per object, the mean of the four paired differences between cells that differ only in that factor. The pure total shift DDD − SSS is also reported.

### 4.2 What is reused, and what is new

**Reused unchanged** (imported from `run_stage3c_production_monte_carlo.py`, whose SHA-256 is recorded): SIMLIB parsing; the frozen anchor-eligible LIBID pools (hash-checked against the Stage 3C values); the peak-anchor rule; the deterministic LIBID permutation; SNANA baseline variance; the SDSS FLUXERR_ADD and FLUXERR_SCALE maps; the DES FLUXERRMODEL_SIM scale; the Stage 3D.7 DES host-photon fixture; the pinned responses.

**New in G1, all open for decision:**

- **Physical amplitudes (DG1-8).** Stage 3C fixed every light curve to 1000 FLUXCAL in SDSS r, independent of redshift. That removed the SNR effect that dominates the SDSS misses (Stage 9G). Here, fluxes are physical: synthetic AB photometry, distance from flat ΛCDM (H₀ = 70, Ω_m = 0.3), and the (1 + z) bandwidth factor. The Ia template is scaled to a peak rest-frame Bessell B AB magnitude M_B, with Gaussian scatter. The V19 templates use their native 10 pc flux plus the documented DES-SN5YR MAGOFF and MAGSMEAR.
- **Class-mixed library (DG1-7).** Ia: Hsiao07, the frozen Stage 3C template. CC: the 66 V19 templates (`NON1ASED.V19_CC_noHostXT`), with weights, MAGOFF and MAGSMEAR from the DES-SN5YR Pippin inputs `sim_ii_v19_li11revised_nodust.input` and `sim_ibc_v19_li11revised_nodust.input`. All V19 templates are nearby supernovae, none from SDSS-II or DES. The K10 templates used in SPCC are deliberately not used, because many are SDSS-II objects (the open "template overlap" item).
- **Separating noise from cadence (DG1-9).** In the real surveys the noise conditions belong to the epochs. In a mixed cell (C ≠ N), the k-th band-b epoch of the cadence entry takes the conditions (sky, PSF, zeropoint, gain, read noise, field, templates) of the (k mod n_b)-th band-b epoch of the noise survey's entry. If that entry has no band-b epoch, the next entry of the same deterministic sequence with one is used.
- **Common random numbers (DG1-9).** Cells with the same cadence use the same standard-normal draws per epoch, so a passband contrast is not diluted by independent noise. Stage 3C used independent draws for the two surveys. This is a variance-reduction choice for contrasts, not a physical claim.
- **Strata and host (DG1-10).** SDSS 82N/82S and DES SHALLOW/DEEP alternate by realization, so the four combinations are balanced. The DES SBMAG is drawn from {22.5, 24.5, 26.5}. The host-photon term uses the single Stage 3D.7 fixture.

### 4.3 Proposed design size (DG1-12)

- Redshift grid: 0.05, 0.10, …, 0.40, 0.50, 0.60, 0.70. This covers the earlier common support and the untouched DES candidates (DG1-2).
- 400 realizations per redshift for the single Ia template; 20 per redshift for each of the 66 CC templates (1,320 per redshift).
- That is 1,720 objects × 11 redshifts × 8 cells ≈ 151,000 extractions. The smoke run gives about 0.2 s per object, about 1 hour in total.

### 4.4 Seeds

PCG64, with seeds from SHA-256 of `phase3-g1-factorial-v0|purpose|template|z|realization|…`. The namespace is new, so no Stage 3C random stream is reused.

## 5. Outputs and proposed pass quantities (*to be fixed before the production run*)

The script reports, per class group (Ia; CC by subtype), redshift and feature: the three main effects with bootstrap 95% intervals, their per-object spreads, the between-object spread in DDD, the DDD − SSS shift, the ratios |E_C|/|E_P| and |E_N|/|E_P|, and the extraction success per cell.

Proposed criteria, to be fixed together with DG1-11 **before** the production factorial is run:

1. **Resolvable passband effect.** For a pre-stated feature set F_P: |E_P| ≥ 3 · s_DDD / √n, where s_DDD is the between-object spread and n is the planned confirmation-sample size in that redshift range (from G4 and G3).
2. **Separable from cadence and noise.** For each feature in F_P: |E_C| ≤ 0.5 |E_P| and |E_N| ≤ 0.5 |E_P|. Otherwise the cadence or noise effect must be carried into T (G2) as a separately modelled term with its uncertainty.
3. **Extraction.** At least 95% of simulated objects accepted in each pure cell (SSS, DDD), over the adopted redshift range. Loss is reported by class group and redshift.

The production run must not be repeated with changed criteria after its output is seen.

## 6. Open decisions for the investigator

Each has a recommendation. None is decided.

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| **DG1-1** | Support rule | (a) 4 of 4 bands; (b) 3 of 4 with r required, missing-band features left missing; (c) per-band minimum of more than one detection | Fix it from the G1 simulation (the extraction-success and resolvability outputs) **before any untouched object's features are computed**. G4 shows the choice decides the SDSS sample: 45 untouched objects with 4 bands vs 217 with at least 3. State in the freeze that the choice was made knowing those label-free counts. |
| **DG1-2** | Redshift range | (a) keep 0.05–0.30; (b) 0.05–0.70 | (b) for simulation, so the factorial can show where SDSS stops supporting the features. The confirmatory range is then fixed from that result. |
| **DG1-3** | Common-epoch colour method | (a) fitted model for both surveys; (b) same-exposure colours where available (SDSS), fitted otherwise (DES) | (a). Option (b) computes the colour differently in the two surveys, which conflicts with "computed identically". The roadmap text allows both; the freeze should state that (a) was chosen and why. Same-exposure colours can be reported as a diagnostic. |
| **DG1-4** | Light-curve model | (a) joint Bazin with shared t₀ and τ_rise; (b) independent Bazin per band; (c) a Gaussian process in time and wavelength | (a): 10 parameters for 4 bands, stable at SDSS cadence, needs only scipy. (c) is more flexible, but adds kernel choices and a new dependency. |
| **DG1-5** | Season gap and score | Gap 45 d (Stage 3C) or 60–90 d; score Σ max(SNR, 0)², count of SNR ≥ 3 points, or the single highest-SNR point | 45 d with the Σ SNR² score. The single highest point is the most noise-driven. |
| **DG1-6** | Time frame and brightness | Rest-frame timescales with the spectroscopic z, or observer-frame; include peak brightness or not | Rest-frame timescales (time dilation is known physics, not an instrument effect); leave peak brightness out. |
| **DG1-7** | Ia model and the meaning of "class-agnostic" | (a) Hsiao07 with M_B scatter only; (b) SALT3.DES5YR with the DES-SN5YR x₁, c population (`DES-SN5YR_DES_S3_P21`) | (a) for the first factorial, because it is already frozen, and (b) as a stated extension. Caveats for (b): SALT3 training sets include SDSS-II supernovae, and the P21 population was fitted to observed samples that may include DES-SN5YR Ia, so (b) could carry information from the target surveys. **Interpretation to confirm:** "class-agnostic" means that the operators, the representation and T never use an object's class. The simulation knows each template's class only to report results by class. |
| **DG1-8** | Amplitudes | Ia M_B (draft: −19.3 AB, σ = 0.15, a placeholder that needs a citation); CC: V19 native 10 pc with the DES-SN5YR MAGOFF and MAGSMEAR (the `li11revised` files), or other documented luminosity functions; cosmology | Use the documented DES-SN5YR inputs for CC. Fix the Ia M_B with a citation. Keep the cosmology unless you prefer another. |
| **DG1-9** | Noise–cadence separation and random numbers | Same-band cyclic donor (draft); per-band median conditions; a per-survey depth distribution. Common random numbers or independent draws. | Same-band cyclic donor with common random numbers. |
| **DG1-10** | DES host and strata | Single 3D.7 host fixture with SBMAG {22.5, 24.5, 26.5} (draft); the full 8-node SBMAG grid; balanced strata or the full 4-way crossing | Draft values. The full SBMAG grid multiplies the cost by about 2.7. |
| **DG1-11** | Pass-criteria numbers | The values in Section 5, or others | Fix them before the production run. |
| **DG1-12** | Design size | 400 Ia and 20 per CC template per redshift (draft), or other | Draft values. |

**Calibration (also open).** The P factor currently changes only the response curves. Both surveys' FLUXCAL is AB at zeropoint 27.5. Whether documented AB offsets or calibration uncertainties (for example the DES-SN5YR calibration covariance) belong in P is not yet decided. That matters for G2, where T must include calibration.

## 7. Known limitations of this draft

- The templates are mean or individual-object spectral series with no colour or stretch population for Ia (DG1-7), and no host dust beyond what the V19 templates contain.
- Flux outside a template's phase range is set to zero, as in Stage 3C. SNANA extrapolates late-time flux. This affects long CC plateaus and multi-season windows.
- The host-photon term uses one controlled DES host. SDSS has no host term, as in Stage 3C.
- The simulation applies no spectroscopic selection. It measures operator response, not the selection of the real cohorts.
- The extractor's uncertainties come from the fit covariance. In the self-test, the r−i pull standard deviation was 0.95 at moderate SNR. Coverage at SDSS depth has not been checked.

## 8. Implementation status (2026-12-12)

- `extract_robust_representation.py`: implements Section 3 with the draft constants. It has no real-survey mode. `--self-test` uses analytic light curves only. All eight checks passed: recovery under simultaneous and same-night-offset cadences, season choice, determinism, the observation rule, the support rule, the faint-event behaviour, and the uncertainty pulls. Output: `results/g1_robust_representation/self_test/representation_self_test.json`.
- `run_representation_operator_factorial.py`: implements Section 4. `--mode smoke` ran end-to-end: 18 objects, 144 branch records, flagged `NOT_FOR_ANALYSIS`, written to a scratch location and not kept. It is a plumbing check only. Its output was not used to choose anything in this draft. `--mode production` refuses to run unless the design JSON is marked `FROZEN`.
- Nothing has been frozen, and the production factorial has not been run.

## 9. Change log

| Version | Date | Change | Target-label information available |
|---|---|---|---|
| 0.1.0 | 2026-12-12 | First draft | As stated at the top of this document |
