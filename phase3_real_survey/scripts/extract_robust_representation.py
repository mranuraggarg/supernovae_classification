#!/usr/bin/env python3
"""
Gate G1: robust light-curve representation (DRAFT, NOT FROZEN).

Specification: phase3_real_survey/preregistration/robust_representation_specification.md
(v0.1.0 draft). Every tunable constant below is marked with the open
decision (DG1-n) in that specification that governs it. Values are the
proposals in the specification, not frozen choices.

What this module does, for one object given arrays (mjd, band, fluxcal,
fluxcalerr) and a redshift:

1. Observation rule (one rule for every survey): griz only, finite FLUXCAL,
   finite FLUXCALERR > 0.
2. Season window: split the epochs at gaps larger than SEASON_GAP_DAYS and
   keep the season with the largest summed positive detection significance
   sum(max(F/sigma, 0)^2). The rule reads no label, no redshift and no fit.
3. Support rule: a band is supported if it has at least MIN_DETECTIONS_PER_BAND
   observations with F/sigma >= DETECTION_SNR inside the season. The object
   is accepted if REQUIRED_BANDS are supported and at least MIN_SUPPORTED_BANDS
   bands are supported.
4. Model: one joint Bazin-type fit to all supported bands in the season,
   F_b(t) = A_b exp(-(t - t0) / tau_fall_b) / (1 + exp(-(t - t0) / tau_rise)),
   with t0 and tau_rise shared and A_b, tau_fall_b per band. Weighted least
   squares with the reported FLUXCALERR; parameter covariance from the
   Jacobian (not rescaled by chi2).
5. Features at a common epoch t_ref (the model r-band maximum), from the
   model, never from independent per-band maxima. Uncertainties by the delta
   method. No zero-filled grid, no K-correction, no class template.

No real-survey data are read by this file. Running it as a script executes
the synthetic self-test only (`--self-test`). A real-survey mode is
deliberately absent until the G1 support rule is frozen (roadmap v0.2.0, G4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares

SPEC_VERSION = "0.3.0"

BANDS = ("g", "r", "i", "z")

# ---------------------------------------------------------------------------
# Proposed constants (see specification Section 6 for the open decisions)
# ---------------------------------------------------------------------------
SEASON_GAP_DAYS = 45.0             # DG1-5 (same gap as the Stage 3C anchor rule)
DETECTION_SNR = 3.0                # DG1-1
MIN_DETECTIONS_PER_BAND = 1        # DG1-1
MIN_SUPPORTED_BANDS = 4            # DG1-1 (3 or 4 is the open choice)
REQUIRED_BANDS = ("r",)            # DG1-1 (r is the reference band)
REFERENCE_BAND = "r"               # DG1-3
LATE_OFFSET_REST_DAYS = 20.0       # DG1-6
USE_REST_FRAME_TIME = True         # DG1-6
TAU_RISE_BOUNDS_OBS = (0.5, 60.0)  # DG1-4, observer-frame days
TAU_FALL_BOUNDS_OBS = (1.0, 400.0) # DG1-4, observer-frame days
T0_MARGIN_DAYS = 60.0              # DG1-4, t0 may lie this far before the season
MIN_POINTS_PER_PARAMETER = 1.0     # DG1-4, n_obs >= ratio * n_params

FEATURE_NAMES = (
    "tau_rise",
    "tau_fall_g",
    "tau_fall_r",
    "tau_fall_i",
    "tau_fall_z",
    "color_g_minus_r_ref",
    "color_r_minus_i_ref",
    "color_i_minus_z_ref",
    "dcolor_g_minus_r_late",
    "dcolor_r_minus_i_late",
    "dcolor_i_minus_z_late",
)

COLOR_PAIRS = (("g", "r"), ("r", "i"), ("i", "z"))


# Rejection reasons by stage (DG1-11 denominators): "support" = the object is
# not observed well enough under the support rule (an observational limit);
# "extraction" = supported, but the fit or feature construction failed (a
# methodological limit).
# v0.3.0: "too_few_observations_for_model" and the pre-fit "peak_not_covered"
# are observational (support) losses.
SUPPORT_REASONS = frozenset({"invalid_redshift", "no_valid_observations",
                             "required_band_unsupported", "too_few_supported_bands",
                             "too_few_observations_for_model", "peak_not_covered"})
EXTRACTION_REASONS = frozenset({"fit_not_converged",
                                "fit_parameter_at_bound", "reference_epoch_undefined",
                                "reference_epoch_not_bracketed"})


def rejection_stage(reason):
    if reason is None:
        return None
    if reason in SUPPORT_REASONS:
        return "support"
    if reason in EXTRACTION_REASONS:
        return "extraction"
    raise ValueError(f"Unclassified rejection reason {reason}")


@dataclass
class ExtractionResult:
    status: str
    reason: str | None
    features: dict = field(default_factory=dict)
    uncertainties: dict = field(default_factory=dict)
    qc: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "stage": rejection_stage(self.reason),
            "features": self.features,
            "uncertainties": self.uncertainties,
            "qc": self.qc,
        }


# ---------------------------------------------------------------------------
# Steps 1-3: observation rule, season window, support rule
# ---------------------------------------------------------------------------
def clean_observations(mjd, band, flux, fluxerr):
    mjd = np.asarray(mjd, dtype=float)
    band = np.asarray(band).astype(str)
    flux = np.asarray(flux, dtype=float)
    fluxerr = np.asarray(fluxerr, dtype=float)
    if not (mjd.shape == band.shape == flux.shape == fluxerr.shape):
        raise ValueError("mjd, band, flux and fluxerr must have the same shape")
    keep = (
        np.isin(band, BANDS)
        & np.isfinite(mjd)
        & np.isfinite(flux)
        & np.isfinite(fluxerr)
        & (fluxerr > 0.0)
    )
    order = np.argsort(mjd[keep], kind="stable")
    return (
        mjd[keep][order],
        band[keep][order],
        flux[keep][order],
        fluxerr[keep][order],
        int(keep.size - keep.sum()),
    )


def split_seasons(mjd: np.ndarray) -> list[tuple[float, float]]:
    """Season boundaries from the sorted epochs, splitting at gaps > SEASON_GAP_DAYS."""
    if mjd.size == 0:
        return []
    times = np.unique(mjd)
    breaks = np.where(np.diff(times) > SEASON_GAP_DAYS)[0] + 1
    return [(float(s[0]), float(s[-1])) for s in np.split(times, breaks)]


def select_season(mjd, flux, fluxerr):
    """Label-free, redshift-free season choice. Ties go to the earliest season."""
    seasons = split_seasons(mjd)
    snr = flux / fluxerr
    scores = []
    for start, end in seasons:
        inside = (mjd >= start) & (mjd <= end)
        scores.append(float(np.sum(np.clip(snr[inside], 0.0, None) ** 2)))
    if not seasons:
        return None, seasons, scores
    best = int(np.argmax(scores))  # argmax returns the first maximum
    return best, seasons, scores


def band_support(band, flux, fluxerr):
    snr = flux / fluxerr
    counts = {b: int(np.sum((band == b) & (snr >= DETECTION_SNR))) for b in BANDS}
    supported = [b for b in BANDS if counts[b] >= MIN_DETECTIONS_PER_BAND]
    return counts, supported


def season_score_dominance(flux, fluxerr):
    """Largest single-observation share of the season score (1 = one point decides it)."""
    terms = np.clip(flux / fluxerr, 0.0, None) ** 2
    total = float(np.sum(terms))
    return float(np.max(terms) / total) if total > 0 else float("nan")


# ---------------------------------------------------------------------------
# Step 4: joint model
# ---------------------------------------------------------------------------
def bazin(t, t0, tau_rise, amp, tau_fall):
    x = (t - t0)
    # exp(-x/tau_fall) / (1 + exp(-x/tau_rise)) written stably
    return amp * np.exp(-x / tau_fall - np.logaddexp(0.0, -x / tau_rise))


def _unpack(theta, fit_bands):
    t0 = theta[0]
    tau_rise = math.exp(theta[1])
    amps = {}
    taus = {}
    for k, b in enumerate(fit_bands):
        amps[b] = theta[2 + 2 * k]
        taus[b] = math.exp(theta[3 + 2 * k])
    return t0, tau_rise, amps, taus


def model_flux(theta, fit_bands, t, b):
    t0, tau_rise, amps, taus = _unpack(theta, fit_bands)
    return bazin(np.asarray(t, dtype=float), t0, tau_rise, amps[b], taus[b])


def fit_joint_model(mjd, band, flux, fluxerr, fit_bands, season):
    start, end = season
    band_index = {b: k for k, b in enumerate(fit_bands)}

    def residuals(theta):
        t0, tau_rise, amps, taus = _unpack(theta, fit_bands)
        pred = np.empty_like(flux)
        for b in fit_bands:
            m = band == b
            pred[m] = bazin(mjd[m], t0, tau_rise, amps[b], taus[b])
        return (flux - pred) / fluxerr

    lo = [start - T0_MARGIN_DAYS, math.log(TAU_RISE_BOUNDS_OBS[0])]
    hi = [end, math.log(TAU_RISE_BOUNDS_OBS[1])]
    peak_flux = {}
    for b in fit_bands:
        m = band == b
        peak_flux[b] = float(max(np.max(flux[m]), 3.0 * np.median(fluxerr[m])))
        lo += [0.0, math.log(TAU_FALL_BOUNDS_OBS[0])]
        hi += [50.0 * peak_flux[b], math.log(TAU_FALL_BOUNDS_OBS[1])]
    lo = np.asarray(lo)
    hi = np.asarray(hi)

    # Deterministic multi-start: t0 near the brightest SNR epoch, offset by
    # -20, -8 and +2 observer days; tau_rise 3 d, tau_fall 30 d.
    snr = flux / fluxerr
    t_bright = float(mjd[int(np.argmax(snr))])
    best = None
    n_fev = 0
    for dt in (-20.0, -8.0, 2.0):
        x0 = [t_bright + dt, math.log(3.0)]
        for b in fit_bands:
            x0 += [2.0 * peak_flux[b], math.log(30.0)]
        x0 = np.clip(np.asarray(x0), lo + 1e-9, hi - 1e-9)
        sol = least_squares(residuals, x0, bounds=(lo, hi), method="trf",
                            x_scale="jac", max_nfev=4000)
        n_fev += int(sol.nfev)
        if best is None or sol.cost < best.cost:
            best = sol
    del band_index
    return best, n_fev, lo, hi


def covariance_from_jacobian(jac):
    jtj = jac.T @ jac
    try:
        cov = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(jtj)
    return cov


# ---------------------------------------------------------------------------
# Step 5: features
# ---------------------------------------------------------------------------
def reference_epoch(theta, fit_bands):
    t0, tau_rise, _, taus = _unpack(theta, fit_bands)
    tf = taus[REFERENCE_BAND]
    if tf <= tau_rise:
        return float("nan")
    return float(t0 + tau_rise * math.log(tf / tau_rise - 1.0))


def feature_vector(theta, fit_bands, redshift):
    t0, tau_rise, amps, taus = _unpack(theta, fit_bands)
    scale = 1.0 / (1.0 + redshift) if USE_REST_FRAME_TIME else 1.0
    t_ref = reference_epoch(theta, fit_bands)
    t_late = t_ref + LATE_OFFSET_REST_DAYS * (1.0 + redshift)
    out = {"tau_rise": tau_rise * scale}
    for b in BANDS:
        out[f"tau_fall_{b}"] = taus[b] * scale if b in taus else float("nan")
    for x, y in COLOR_PAIRS:
        name = f"{x}_minus_{y}"
        if x in fit_bands and y in fit_bands:
            fx = model_flux(theta, fit_bands, t_ref, x)
            fy = model_flux(theta, fit_bands, t_ref, y)
            lx = model_flux(theta, fit_bands, t_late, x)
            ly = model_flux(theta, fit_bands, t_late, y)
            c_ref = -2.5 * math.log10(fx / fy) if fx > 0 and fy > 0 else float("nan")
            c_late = -2.5 * math.log10(lx / ly) if lx > 0 and ly > 0 else float("nan")
            out[f"color_{name}_ref"] = c_ref
            out[f"dcolor_{name}_late"] = c_late - c_ref
        else:
            out[f"color_{name}_ref"] = float("nan")
            out[f"dcolor_{name}_late"] = float("nan")
    return out, t_ref, t_late


def delta_method(theta, cov, fit_bands, redshift):
    base, _, _ = feature_vector(theta, fit_bands, redshift)
    names = list(FEATURE_NAMES)
    f0 = np.array([base[n] for n in names], dtype=float)
    jac = np.zeros((len(names), theta.size))
    for k in range(theta.size):
        h = 1e-6 * max(1.0, abs(theta[k]))
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += h
        tm[k] -= h
        fp, _, _ = feature_vector(tp, fit_bands, redshift)
        fm, _, _ = feature_vector(tm, fit_bands, redshift)
        jac[:, k] = (np.array([fp[n] for n in names]) - np.array([fm[n] for n in names])) / (2 * h)
    var = np.einsum("ij,jk,ik->i", jac, cov, jac)
    sig = np.sqrt(np.where(var >= 0, var, np.nan))
    sig[~np.isfinite(f0)] = np.nan
    return dict(zip(names, sig.tolist()))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def extract(mjd, band, flux, fluxerr, redshift: float,
            min_supported_bands: int | None = None) -> ExtractionResult:
    """
    min_supported_bands overrides MIN_SUPPORTED_BANDS (DG1-1: 3 or 4), so the
    G1 factorial can evaluate both support rules on identical light curves.
    """
    min_bands = MIN_SUPPORTED_BANDS if min_supported_bands is None else int(min_supported_bands)
    if min_bands not in (3, 4):
        raise ValueError("min_supported_bands must be 3 or 4")
    if not (np.isfinite(redshift) and redshift >= 0.0):
        return ExtractionResult("rejected", "invalid_redshift")
    mjd, band, flux, fluxerr, n_dropped = clean_observations(mjd, band, flux, fluxerr)
    qc = {"n_obs_input_kept": int(mjd.size), "n_obs_dropped_by_observation_rule": n_dropped}
    if mjd.size == 0:
        return ExtractionResult("rejected", "no_valid_observations", qc=qc)

    best, seasons, scores = select_season(mjd, flux, fluxerr)
    season = seasons[best]
    qc.update({"n_seasons": len(seasons), "season_index": best,
               "season_start_mjd": season[0], "season_end_mjd": season[1],
               "season_score": scores[best]})
    inside = (mjd >= season[0]) & (mjd <= season[1])
    mjd, band, flux, fluxerr = mjd[inside], band[inside], flux[inside], fluxerr[inside]
    qc["season_score_max_point_share"] = season_score_dominance(flux, fluxerr)
    qc["min_supported_bands"] = min_bands

    counts, supported = band_support(band, flux, fluxerr)
    qc["detections_per_band"] = counts
    qc["supported_bands"] = supported
    if any(b not in supported for b in REQUIRED_BANDS):
        return ExtractionResult("rejected", "required_band_unsupported", qc=qc)
    if len(supported) < min_bands:
        return ExtractionResult("rejected", "too_few_supported_bands", qc=qc)

    fit_bands = [b for b in BANDS if b in supported]
    use = np.isin(band, fit_bands)
    mjd, band, flux, fluxerr = mjd[use], band[use], flux[use], fluxerr[use]
    n_params = 2 + 2 * len(fit_bands)
    qc["n_obs_fit"] = int(mjd.size)
    qc["n_params"] = n_params
    if mjd.size < MIN_POINTS_PER_PARAMETER * n_params + 1:
        return ExtractionResult("rejected", "too_few_observations_for_model", qc=qc)
    # v0.3.0 peak coverage (label-free, pre-fit): the brightest r-band point of
    # the season must have an r-band observation before it and one after it.
    r_t, r_f = mjd[band == REFERENCE_BAND], flux[band == REFERENCE_BAND]
    t_brightest = r_t[int(np.argmax(r_f))]
    qc["peak_covered"] = bool(np.any(r_t < t_brightest) and np.any(r_t > t_brightest))
    if not qc["peak_covered"]:
        return ExtractionResult("rejected", "peak_not_covered", qc=qc)

    sol, n_fev, lo, hi = fit_joint_model(mjd, band, flux, fluxerr, fit_bands, season)
    dof = mjd.size - n_params
    chi2 = float(2.0 * sol.cost)
    qc.update({"fit_success": bool(sol.success), "fit_status": int(sol.status),
               "n_fev": n_fev, "chi2": chi2, "dof": int(dof),
               "chi2_per_dof": chi2 / dof if dof > 0 else float("nan")})
    at_bound = np.isclose(sol.x, lo, rtol=0, atol=1e-6) | np.isclose(sol.x, hi, rtol=0, atol=1e-6)
    names = ["t0", "log_tau_rise"] + [f"{p}_{b}" for b in fit_bands for p in ("amp", "log_tau_fall")]
    qc["parameters_at_bound"] = [n for n, flag in zip(names, at_bound) if flag]
    if not sol.success:
        return ExtractionResult("rejected", "fit_not_converged", qc=qc)
    # v0.3.0: only t0 or an amplitude at a bound rejects the object. A timescale
    # at a bound is censored: the fit is kept, that timescale feature and the
    # late colours using that band are set missing; reference colours are kept
    # (t_ref must still be bracketed by r-band data, below).
    hard = [n for n in qc["parameters_at_bound"] if n == "t0" or n.startswith("amp_")]
    if hard:
        return ExtractionResult("rejected", "fit_parameter_at_bound", qc=qc)
    censored = [n for n in qc["parameters_at_bound"] if n.startswith("log_tau")]
    qc["censored_timescales"] = censored

    feats, t_ref, t_late = feature_vector(sol.x, fit_bands, redshift)
    for n in censored:
        if n == "log_tau_rise":
            feats["tau_rise"] = float("nan")
        else:
            b = n[-1]
            feats[f"tau_fall_{b}"] = float("nan")
            for x, y in COLOR_PAIRS:
                if b in (x, y):
                    feats[f"dcolor_{x}_minus_{y}_late"] = float("nan")
    qc.update({"t_ref_mjd": t_ref, "t_late_mjd": t_late})
    if not np.isfinite(t_ref):
        return ExtractionResult("rejected", "reference_epoch_undefined", qc=qc)
    # No extrapolation: t_ref must be bracketed by observations in the
    # reference band, and t_late by observations in any fitted band.
    ref_times = mjd[band == REFERENCE_BAND]
    if not (ref_times.min() <= t_ref <= ref_times.max()):
        return ExtractionResult("rejected", "reference_epoch_not_bracketed", qc=qc)
    if not (mjd.min() <= t_late <= mjd.max()):
        for x, y in COLOR_PAIRS:
            feats[f"dcolor_{x}_minus_{y}_late"] = float("nan")
        qc["late_epoch_bracketed"] = False
    else:
        qc["late_epoch_bracketed"] = True

    cov = covariance_from_jacobian(sol.jac)
    sig = delta_method(sol.x, cov, fit_bands, redshift)
    for k, v in feats.items():
        if not np.isfinite(v):
            sig[k] = float("nan")
    qc["fit_parameters"] = dict(zip(names, sol.x.tolist()))
    return ExtractionResult("accepted", None, feats, sig, qc)


# ---------------------------------------------------------------------------
# Synthetic self-test (no real data)
# ---------------------------------------------------------------------------
def _truth_features(t0, tau_rise, amps, taus, redshift):
    theta = [t0, math.log(tau_rise)]
    for b in BANDS:
        theta += [amps[b], math.log(taus[b])]
    theta = np.asarray(theta, dtype=float)
    feats, t_ref, _ = feature_vector(theta, list(BANDS), redshift)
    return feats, t_ref, theta


def _simulate(rng, times_by_band, t0, tau_rise, amps, taus, sigma):
    mjd, band, flux, err = [], [], [], []
    for b, times in times_by_band.items():
        for t in times:
            f = float(bazin(np.array([t]), t0, tau_rise, amps[b], taus[b])[0])
            mjd.append(t)
            band.append(b)
            err.append(sigma[b])
            flux.append(f + rng.normal(0.0, sigma[b]))
    return np.array(mjd), np.array(band), np.array(flux), np.array(err)


def self_test(outdir: Path) -> dict:
    rng = np.random.Generator(np.random.PCG64(20261212))
    z = 0.2
    t0 = 60010.0
    tau_rise = 3.0 * (1 + z)
    taus = {"g": 18.0 * (1 + z), "r": 25.0 * (1 + z), "i": 30.0 * (1 + z), "z": 32.0 * (1 + z)}
    amps = {"g": 900.0, "r": 1200.0, "i": 1000.0, "z": 950.0}
    truth, t_ref_true, _ = _truth_features(t0, tau_rise, amps, taus, z)

    # Season 1: noise only; season 2: event; season 3: noise only.
    season_starts = [59700.0, 59980.0, 60340.0]
    simultaneous = {b: [] for b in BANDS}
    offset = {b: [] for b in BANDS}
    for s in season_starts:
        for k in range(0, 100, 4):
            for j, b in enumerate(BANDS):
                simultaneous[b].append(s + k)
                offset[b].append(s + k + 0.02 * j)  # same night, different exposures
    checks = {}

    # (a) recovery at high SNR, simultaneous and offset cadences
    for label, cad in (("simultaneous", simultaneous), ("same_night_offset", offset)):
        errs = []
        for rep in range(20):
            sig = {b: 15.0 for b in BANDS}
            m, b_, f, e = _simulate(rng, cad, t0, tau_rise, amps, taus, sig)
            res = extract(m, b_, f, e, z)
            if res.status != "accepted":
                errs.append(None)
                continue
            errs.append({k: res.features[k] - truth[k] for k in ("color_g_minus_r_ref", "color_r_minus_i_ref",
                                                                  "color_i_minus_z_ref", "tau_rise", "tau_fall_r")})
        accepted = [x for x in errs if x is not None]
        med = {k: float(np.median([x[k] for x in accepted])) for k in accepted[0]} if accepted else {}
        checks[f"recovery_{label}"] = {
            "n_accepted": len(accepted), "n_total": len(errs),
            "median_error": med,
            "pass": bool(len(accepted) == len(errs)
                         and all(abs(med[k]) < 0.02 for k in med if k.startswith("color"))
                         and abs(med["tau_rise"]) < 0.5 and abs(med["tau_fall_r"]) < 1.5),
        }

    # (b) season choice ignores the noise-only seasons
    sig = {b: 15.0 for b in BANDS}
    m, b_, f, e = _simulate(rng, offset, t0, tau_rise, amps, taus, sig)
    res = extract(m, b_, f, e, z)
    checks["season_choice"] = {"season_index": res.qc.get("season_index"), "pass": res.qc.get("season_index") == 1}

    # (c) determinism
    r1 = extract(m, b_, f, e, z).as_dict()
    r2 = extract(m, b_, f, e, z).as_dict()
    checks["deterministic"] = {"pass": json.dumps(r1, sort_keys=True, default=str) == json.dumps(r2, sort_keys=True, default=str)}

    # (d) observation rule: non-positive and non-finite errors are dropped
    e_bad = e.copy()
    e_bad[:3] = 0.0
    e_bad[3] = np.nan
    res_bad = extract(m, b_, f, e_bad, z)
    checks["observation_rule"] = {"dropped": res_bad.qc.get("n_obs_dropped_by_observation_rule"),
                                  "pass": res_bad.qc.get("n_obs_dropped_by_observation_rule") == 4}

    # (e) support rule rejects a missing z band when 4 bands are required
    keep = b_ != "z"
    res_noz = extract(m[keep], b_[keep], f[keep], e[keep], z)
    checks["support_rule_missing_band"] = {"status": res_noz.status, "reason": res_noz.reason,
                                           "pass": (res_noz.status == "rejected") == (MIN_SUPPORTED_BANDS == 4)}

    # (e2) 3-band rule: a missing z band is accepted and only z-dependent features are missing;
    #      a missing i band removes r-i, i-z, their late changes and tau_fall_i
    res3 = extract(m[keep], b_[keep], f[keep], e[keep], z, min_supported_bands=3)
    keep_i = b_ != "i"
    res3i = extract(m[keep_i], b_[keep_i], f[keep_i], e[keep_i], z, min_supported_bands=3)
    miss_z = sorted(k for k, v in res3.features.items() if not np.isfinite(v)) if res3.status == "accepted" else None
    miss_i = sorted(k for k, v in res3i.features.items() if not np.isfinite(v)) if res3i.status == "accepted" else None
    checks["support_rule_three_bands"] = {
        "missing_z_status": res3.status, "missing_z_nan_features": miss_z,
        "missing_i_status": res3i.status, "missing_i_nan_features": miss_i,
        "pass": bool(miss_z == ["color_i_minus_z_ref", "dcolor_i_minus_z_late", "tau_fall_z"]
                     and miss_i == ["color_i_minus_z_ref", "color_r_minus_i_ref", "dcolor_i_minus_z_late",
                                    "dcolor_r_minus_i_late", "tau_fall_i"]),
    }
    checks["rejection_stage"] = {"stage_missing_band_4rule": res_noz.as_dict()["stage"],
                                 "pass": res_noz.as_dict()["stage"] == "support"}

    # (f) a faint event is rejected or carries larger uncertainties, never silently precise
    sig_faint = {b: 400.0 for b in BANDS}
    m2, b2, f2, e2 = _simulate(rng, offset, t0, tau_rise, amps, taus, sig_faint)
    res_faint = extract(m2, b2, f2, e2, z)
    bright_unc = res.uncertainties.get("color_r_minus_i_ref", float("nan"))
    faint_unc = res_faint.uncertainties.get("color_r_minus_i_ref", float("nan")) if res_faint.status == "accepted" else float("inf")
    checks["faint_event_uncertainty"] = {"status": res_faint.status, "reason": res_faint.reason,
                                         "bright_sigma_r_minus_i": bright_unc,
                                         "faint_sigma_r_minus_i": faint_unc if np.isfinite(faint_unc) else None,
                                         "pass": bool(faint_unc > bright_unc)}

    # (g) uncertainty calibration: pull distribution of r-i colour at moderate SNR
    pulls = []
    for rep in range(200):
        sig = {b: 80.0 for b in BANDS}
        mm, bb, ff, ee = _simulate(rng, offset, t0, tau_rise, amps, taus, sig)
        rr = extract(mm, bb, ff, ee, z)
        if rr.status == "accepted" and np.isfinite(rr.uncertainties["color_r_minus_i_ref"]):
            pulls.append((rr.features["color_r_minus_i_ref"] - truth["color_r_minus_i_ref"])
                         / rr.uncertainties["color_r_minus_i_ref"])
    pulls = np.asarray(pulls)
    checks["pull_r_minus_i"] = {"n": int(pulls.size), "mean": float(np.mean(pulls)) if pulls.size else None,
                                "std": float(np.std(pulls)) if pulls.size else None,
                                "pass": bool(pulls.size >= 150 and abs(np.mean(pulls)) < 0.3 and 0.7 < np.std(pulls) < 1.4)}

    summary = {
        "script": "extract_robust_representation.py",
        "spec_version": SPEC_VERSION,
        "mode": "synthetic_self_test",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "real_survey_data_read": False,
        "labels_read": False,
        "classifier_executed": False,
        "constants": {
            "SEASON_GAP_DAYS": SEASON_GAP_DAYS, "DETECTION_SNR": DETECTION_SNR,
            "MIN_DETECTIONS_PER_BAND": MIN_DETECTIONS_PER_BAND, "MIN_SUPPORTED_BANDS": MIN_SUPPORTED_BANDS,
            "REQUIRED_BANDS": list(REQUIRED_BANDS), "REFERENCE_BAND": REFERENCE_BAND,
            "LATE_OFFSET_REST_DAYS": LATE_OFFSET_REST_DAYS, "USE_REST_FRAME_TIME": USE_REST_FRAME_TIME,
            "TAU_RISE_BOUNDS_OBS": list(TAU_RISE_BOUNDS_OBS), "TAU_FALL_BOUNDS_OBS": list(TAU_FALL_BOUNDS_OBS),
            "T0_MARGIN_DAYS": T0_MARGIN_DAYS,
        },
        "truth": {"features": truth, "t_ref_mjd": t_ref_true, "redshift": z},
        "checks": checks,
        "all_pass": bool(all(c["pass"] for c in checks.values())),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "representation_self_test.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=float) + "\n")
    summary["output"] = str(out)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="G1 robust representation (draft). Synthetic self-test only.")
    parser.add_argument("--self-test", action="store_true", help="Run the synthetic self-test and write its JSON.")
    parser.add_argument("--outdir", default="phase3_real_survey/results/g1_robust_representation/self_test")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("Only --self-test is available until the G1 specification is frozen.")
    summary = self_test(Path(args.outdir))
    for name, c in summary["checks"].items():
        print(f"{name:28s} {'PASS' if c['pass'] else 'FAIL'}")
    print("ALL PASS" if summary["all_pass"] else "SELF-TEST FAILED")
    print("Wrote", summary["output"])
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
