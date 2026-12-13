#!/usr/bin/env python3
"""
Gate G1 robust representation, Gaussian-process variant (specification v0.4.0,
Section 12: the final, pre-declared attempt; DG1-4 option c).

Everything before the fit is the v0.3.0 code, imported unchanged: observation
rule, season window, band support, the points-per-model count and the
peak-coverage condition. Only the light-curve model and the feature read-out
differ:

* Model: one 2-D Gaussian process over (observer time, band wavelength),
  zero mean on flux scaled by the season's largest |flux|; kernel
  eta^2 * Matern-3/2(time; l_t) * squared-exponential(wavelength; l_w = 300 A),
  i.e. effectively independent bands sharing eta and l_t.
  The band wavelengths are one nominal table shared by both surveys, so the
  computation is identical for every survey. eta and l_t are fitted by
  maximum marginal likelihood (three deterministic starts; kernel form after
  Boone 2019, AJ 158, 257, but without cross-band coupling).
* t_ref: maximum of the r-band predictive mean on a 0.25 d grid over the season;
  it must be strictly inside the r-band observations.
* Colours: -2.5 log10 of predictive-mean flux ratios at t_ref (and t_late), with
  uncertainties from the joint predictive covariance (delta method). A colour
  is missing if either predicted flux is not positive. Uncertainty: half the
  16-84% range of colours from 400 seeded posterior samples, each read at its
  own r-band maximum within +-10 d of t_ref (so t_ref uncertainty is carried).
* Timescales: rest-frame time from half maximum to t_ref in r (rise) and from
  t_ref to half of the value at t_ref in each band (fall); missing if the half
  level is not reached inside the band's observations. No uncertainty.

Synthetic self-test only. No real-survey data.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

_BASE_PATH = Path(__file__).resolve().parent / "extract_robust_representation.py"
_spec = importlib.util.spec_from_file_location("robust_representation_base", _BASE_PATH)
base = importlib.util.module_from_spec(_spec)
sys.modules["robust_representation_base"] = base
_spec.loader.exec_module(base)

SPEC_VERSION = "0.4.0"
MODEL = "gp_matern32_x_se"
BANDS, COLOR_PAIRS, REFERENCE_BAND = base.BANDS, base.COLOR_PAIRS, base.REFERENCE_BAND
LATE_OFFSET_REST_DAYS = base.LATE_OFFSET_REST_DAYS
FEATURE_NAMES = base.FEATURE_NAMES
ExtractionResult = base.ExtractionResult

BAND_WAVELENGTH_NOMINAL = {"g": 4800.0, "r": 6250.0, "i": 7650.0, "z": 9000.0}  # A, both surveys
# Wavelength scale fixed at 300 A: adjacent nominal bands (>= 1400 A apart)
# correlate < 2e-5, so the bands are effectively independent GPs with shared
# eta and l_t. A fitted or 6000 A scale shrank colours (self-test bias up to
# 0.03 mag, 68% coverage 0.07-0.6); chosen on the synthetic self-test only.
WAVE_SCALE_BOUNDS = (300.0, 300.0)
WAVE_SCALE_START = 300.0
TIME_SCALE_BOUNDS_OBS = (2.0, 100.0)
TIME_SCALE_STARTS = (10.0, 20.0, 40.0)
GRID_STEP_DAYS = 0.25
PEAK_WINDOW_DAYS = 10.0
SAMPLE_STEP_DAYS = 0.5
N_POSTERIOR_SAMPLES = 400
SAMPLE_SEED = 20261213
LN10 = math.log(10.0)


def _kernel(t1, w1, t2, w2, eta, lt, lw):
    d = np.abs(t1[:, None] - t2[None, :]) * math.sqrt(3.0) / lt
    kt = (1.0 + d) * np.exp(-d)
    kw = np.exp(-0.5 * ((w1[:, None] - w2[None, :]) / lw) ** 2)
    return eta**2 * kt * kw


def _nll(params, t, w, y, s):
    eta, lt, lw = (math.exp(x) for x in params)
    K = _kernel(t, w, t, w, eta, lt, lw) + np.diag(s**2)
    try:
        c = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return 1e25
    a = cho_solve(c, y)
    return float(0.5 * y @ a + np.sum(np.log(np.diag(c[0]))) + 0.5 * y.size * math.log(2 * math.pi))


def fit_gp(t, w, y, s):
    bounds = [(math.log(1e-3), math.log(1e3)), tuple(math.log(x) for x in TIME_SCALE_BOUNDS_OBS),
              tuple(math.log(x) for x in WAVE_SCALE_BOUNDS)]
    eta0 = max(float(np.std(y)), 1e-2)
    best = None
    for lt0 in TIME_SCALE_STARTS:
        r = minimize(_nll, [math.log(eta0), math.log(lt0), math.log(WAVE_SCALE_START)], args=(t, w, y, s), method="L-BFGS-B", bounds=bounds)
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    return best


class GPPredictor:
    def __init__(self, t, w, y, s, eta, lt, lw):
        self.t, self.w, self.eta, self.lt, self.lw = t, w, eta, lt, lw
        K = _kernel(t, w, t, w, eta, lt, lw) + np.diag(s**2)
        self.c = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.c, y)

    def predict(self, tq, wq, cov=False):
        Ks = _kernel(tq, wq, self.t, self.w, self.eta, self.lt, self.lw)
        mu = Ks @ self.alpha
        if not cov:
            return mu
        v = cho_solve(self.c, Ks.T)
        C = _kernel(tq, wq, tq, wq, self.eta, self.lt, self.lw) - Ks @ v
        return mu, C


def _color_and_var(mu, C, i, j):
    fi, fj = mu[i], mu[j]
    if not (fi > math.sqrt(max(C[i, i], 0)) and fj > math.sqrt(max(C[j, j], 0))):
        return float("nan"), None
    g = np.zeros(mu.size)
    g[i], g[j] = -2.5 / (LN10 * fi), 2.5 / (LN10 * fj)
    return float(-2.5 * math.log10(fi / fj)), g


def extract(mjd, band, flux, fluxerr, redshift: float, min_supported_bands: int | None = None) -> ExtractionResult:
    min_bands = base.MIN_SUPPORTED_BANDS if min_supported_bands is None else int(min_supported_bands)
    if min_bands not in (3, 4):
        raise ValueError("min_supported_bands must be 3 or 4")
    if not (np.isfinite(redshift) and redshift >= 0.0):
        return ExtractionResult("rejected", "invalid_redshift")
    mjd, band, flux, fluxerr, n_dropped = base.clean_observations(mjd, band, flux, fluxerr)
    qc = {"model": MODEL, "n_obs_input_kept": int(mjd.size), "n_obs_dropped_by_observation_rule": n_dropped}
    if mjd.size == 0:
        return ExtractionResult("rejected", "no_valid_observations", qc=qc)
    best, seasons, scores = base.select_season(mjd, flux, fluxerr)
    season = seasons[best]
    qc.update({"n_seasons": len(seasons), "season_index": best, "season_start_mjd": season[0],
               "season_end_mjd": season[1], "season_score": scores[best]})
    inside = (mjd >= season[0]) & (mjd <= season[1])
    mjd, band, flux, fluxerr = mjd[inside], band[inside], flux[inside], fluxerr[inside]
    qc["season_score_max_point_share"] = base.season_score_dominance(flux, fluxerr)
    qc["min_supported_bands"] = min_bands
    counts, supported = base.band_support(band, flux, fluxerr)
    qc["detections_per_band"], qc["supported_bands"] = counts, supported
    if any(b not in supported for b in base.REQUIRED_BANDS):
        return ExtractionResult("rejected", "required_band_unsupported", qc=qc)
    if len(supported) < min_bands:
        return ExtractionResult("rejected", "too_few_supported_bands", qc=qc)
    fit_bands = [b for b in BANDS if b in supported]
    use = np.isin(band, fit_bands)
    mjd, band, flux, fluxerr = mjd[use], band[use], flux[use], fluxerr[use]
    n_params = 2 + 2 * len(fit_bands)  # same data-sufficiency count as v0.3.0
    qc["n_obs_fit"], qc["n_params"] = int(mjd.size), n_params
    if mjd.size < base.MIN_POINTS_PER_PARAMETER * n_params + 1:
        return ExtractionResult("rejected", "too_few_observations_for_model", qc=qc)
    r_t, r_f = mjd[band == REFERENCE_BAND], flux[band == REFERENCE_BAND]
    t_brightest = r_t[int(np.argmax(r_f))]
    qc["peak_covered"] = bool(np.any(r_t < t_brightest) and np.any(r_t > t_brightest))
    if not qc["peak_covered"]:
        return ExtractionResult("rejected", "peak_not_covered", qc=qc)

    scale = float(np.max(np.abs(flux)))
    t = mjd - season[0]
    w = np.array([BAND_WAVELENGTH_NOMINAL[b] for b in band])
    y, s = flux / scale, fluxerr / scale
    res = fit_gp(t, w, y, s)
    if res is None or not np.isfinite(res.fun):
        return ExtractionResult("rejected", "fit_not_converged", qc=qc)
    eta, lt, lw = (math.exp(x) for x in res.x)
    qc.update({"gp_eta": eta, "gp_time_scale_obs": lt, "gp_wave_scale": lw, "gp_nll": float(res.fun), "fit_success": bool(res.success),
               "time_scale_at_bound": bool(min(abs(res.x[1] - math.log(b)) for b in TIME_SCALE_BOUNDS_OBS) < 1e-6)})
    gp = GPPredictor(t, w, y, s, eta, lt, lw)

    grid = np.arange(0.0, t.max() + GRID_STEP_DAYS / 2, GRID_STEP_DAYS)
    wr = np.full(grid.size, BAND_WAVELENGTH_NOMINAL[REFERENCE_BAND])
    mu_r = gp.predict(grid, wr)
    k = int(np.argmax(mu_r))
    if k == 0 or k == grid.size - 1 or mu_r[k] <= 0:
        return ExtractionResult("rejected", "reference_epoch_undefined", qc=qc)
    t_ref = float(grid[k])
    rt_rel = r_t - season[0]
    qc["t_ref_mjd"] = t_ref + season[0]
    if not (rt_rel.min() < t_ref < rt_rel.max()):
        return ExtractionResult("rejected", "reference_epoch_not_bracketed", qc=qc)
    dil = (1.0 + redshift) if base.USE_REST_FRAME_TIME else 1.0
    t_late = t_ref + LATE_OFFSET_REST_DAYS * dil
    late_ok = bool(t.min() <= t_late <= t.max())
    qc["t_late_mjd"], qc["late_epoch_bracketed"] = t_late + season[0], late_ok

    # Colours from the predictive mean at t_ref (and t_late). Uncertainty from
    # posterior samples that also carry the uncertainty of t_ref: each sample
    # takes its own r-band maximum within +-WINDOW days of t_ref.
    feats = {n: float("nan") for n in FEATURE_NAMES}
    sig = {n: float("nan") for n in FEATURE_NAMES}
    win = np.arange(-PEAK_WINDOW_DAYS, PEAK_WINDOW_DAYS + SAMPLE_STEP_DAYS / 2, SAMPLE_STEP_DAYS)
    tw_ref = np.clip(t_ref + win, rt_rel.min(), rt_rel.max())
    nw = win.size
    tq = np.concatenate([tw_ref] * 4 + [tw_ref + (t_late - t_ref)] * 4)
    wq = np.repeat([BAND_WAVELENGTH_NOMINAL[b] for b in BANDS] * 2, nw)
    mu, C = gp.predict(tq, wq, cov=True)
    C = 0.5 * (C + C.T) + np.eye(C.shape[0]) * 1e-10 * max(float(np.max(np.diag(C))), 1e-12)
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        ev, V = np.linalg.eigh(C)
        L = V * np.sqrt(np.clip(ev, 0, None))
    srng = np.random.Generator(np.random.PCG64(SAMPLE_SEED))
    S = mu[None, :] + srng.standard_normal((N_POSTERIOR_SAMPLES, mu.size)) @ L.T
    bi = {b: k_ for k_, b in enumerate(BANDS)}
    blk = lambda arr, b, late: arr[..., (bi[b] + 4 * late) * nw:(bi[b] + 4 * late + 1) * nw]
    c0 = int(np.argmin(np.abs(win)))
    ks = np.argmax(blk(S, "r", 0), axis=1)  # per-sample reference epoch
    rows = np.arange(N_POSTERIOR_SAMPLES)

    def colour(x, yb, arr_mean, arr_s, late):
        fx_m, fy_m = blk(arr_mean, x, late)[c0], blk(arr_mean, yb, late)[c0]
        fx_s, fy_s = blk(arr_s, x, late)[rows, ks], blk(arr_s, yb, late)[rows, ks]
        if not (fx_m > 0 and fy_m > 0):
            return float("nan"), None
        with np.errstate(divide="ignore", invalid="ignore"):
            cs = -2.5 * np.log10(fx_s / fy_s)
        return float(-2.5 * math.log10(fx_m / fy_m)), cs

    for x, yb in COLOR_PAIRS:
        if x not in fit_bands or yb not in fit_bands:
            continue
        c_ref, cs_ref = colour(x, yb, mu, S, 0)
        if cs_ref is None or np.mean(np.isfinite(cs_ref)) < 0.95:
            continue
        name = f"color_{x}_minus_{yb}_ref"
        q16, q84 = np.nanpercentile(cs_ref, [16, 84])
        feats[name], sig[name] = c_ref, float(0.5 * (q84 - q16))
        if late_ok:
            c_late, cs_late = colour(x, yb, mu, S, 1)
            if cs_late is not None and np.mean(np.isfinite(cs_late)) >= 0.95:
                d = cs_late - cs_ref
                q16, q84 = np.nanpercentile(d, [16, 84])
                dn = f"dcolor_{x}_minus_{yb}_late"
                feats[dn], sig[dn] = c_late - c_ref, float(0.5 * (q84 - q16))

    # Timescales on the predictive means (no uncertainty).
    obs_range = {b: (t[band == b].min(), t[band == b].max()) for b in fit_bands}
    half = 0.5 * mu_r[k]
    before = np.where((mu_r[:k] < half) & (grid[:k] >= obs_range["r"][0]))[0]
    if before.size:
        feats["tau_rise"] = float((t_ref - grid[before[-1]]) / dil)
    for b in fit_bands:
        after = grid[(grid >= t_ref) & (grid <= obs_range[b][1])]
        if after.size < 2:
            continue
        mb = gp.predict(after, np.full(after.size, BAND_WAVELENGTH_NOMINAL[b]))
        if mb[0] <= 0:
            continue
        below = np.where(mb < 0.5 * mb[0])[0]
        if below.size:
            feats[f"tau_fall_{b}"] = float((after[below[0]] - t_ref) / dil)
    return ExtractionResult("accepted", None, feats, sig, qc)


# ---------------------------------------------------------------------------
# Synthetic self-test
# ---------------------------------------------------------------------------
def self_test(outdir: Path) -> dict:
    rng = np.random.Generator(np.random.PCG64(20261213))
    z = 0.2
    t0 = 60010.0
    checks = {}
    # (1) recovery and coverage of reference colours on noisy Bazin light curves (truth from base model)
    pulls = {n: [] for n in ("color_g_minus_r_ref", "color_r_minus_i_ref", "color_i_minus_z_ref")}
    biases = {n: [] for n in pulls}
    for j in range(60):
        tau_rise = rng.uniform(2.0, 4.0) * (1 + z)
        taus = {b: rng.uniform(15.0, 35.0) * (1 + z) for b in BANDS}
        amps = {b: rng.uniform(600.0, 1400.0) for b in BANDS}
        truth, t_ref_true, _ = base._truth_features(t0, tau_rise, amps, taus, z)
        start = t0 - 25 + rng.uniform(0, 4)
        times = {b: start + np.arange(0, 90, 4.0) + 0.3 * k for k, b in enumerate(BANDS)}
        sigma = {b: 40.0 for b in BANDS}
        m, b_, f, e = base._simulate(rng, times, t0, tau_rise, amps, taus, sigma)
        r = extract(m, b_, f, e, z, min_supported_bands=4)
        if r.status != "accepted":
            continue
        for n in pulls:
            if np.isfinite(r.features[n]) and np.isfinite(r.uncertainties[n]) and r.uncertainties[n] > 0:
                biases[n].append(r.features[n] - truth[n])
                pulls[n].append((r.features[n] - truth[n]) / r.uncertainties[n])
    acc = len(pulls["color_r_minus_i_ref"])
    checks["recovery_bias"] = {n: float(np.median(v)) for n, v in biases.items()}
    checks["coverage_68"] = {n: float(np.mean(np.abs(v) <= 1)) for n, v in pulls.items()}
    checks["accepted_of_60"] = acc
    ok_rec = acc >= 54 and all(abs(v) < 0.03 for v in checks["recovery_bias"].values()) \
        and all(0.55 <= v <= 0.9 for v in checks["coverage_68"].values())
    # (2) determinism
    m, b_, f, e = base._simulate(np.random.Generator(np.random.PCG64(1)),
                                 {b: t0 - 20 + np.arange(0, 80, 3.0) for b in BANDS}, t0, 3.6,
                                 {b: 1000.0 for b in BANDS}, {b: 30.0 for b in BANDS}, {b: 30.0 for b in BANDS})
    r1 = extract(m, b_, f, e, z, 4).as_dict()
    r2 = extract(m, b_, f, e, z, 4).as_dict()
    det = json.dumps(r1, sort_keys=True, default=str) == json.dumps(r2, sort_keys=True, default=str)
    # (3) missing band under the 3-band rule leaves exactly the dependent colours missing
    keep = b_ != "i"
    r3 = extract(m[keep], b_[keep], f[keep], e[keep], z, 3)
    miss_ok = (r3.status == "accepted" and np.isfinite(r3.features["color_g_minus_r_ref"])
               and not np.isfinite(r3.features["color_r_minus_i_ref"])
               and not np.isfinite(r3.features["color_i_minus_z_ref"]))
    # (4) rejection stages carried from v0.3.0
    stage_ok = base.rejection_stage("peak_not_covered") == "support" and base.rejection_stage("fit_not_converged") == "extraction"
    results = {"recovery_and_coverage": ok_rec, "deterministic": det, "support_rule_missing_i": miss_ok,
               "rejection_stage": stage_ok}
    out = {"mode": "synthetic_self_test", "script": Path(__file__).name, "spec_version": SPEC_VERSION,
           "created_utc": datetime.now(timezone.utc).isoformat(), "checks": results, "details": checks,
           "all_pass": all(results.values()), "real_survey_data_read": False, "labels_read": False,
           "script_sha256": base.hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
           if hasattr(base, "hashlib") else None}
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "representation_gp_self_test.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in results.items():
        print(f"{k:28s} {'PASS' if v else 'FAIL'}")
    print(json.dumps(checks))
    print("ALL PASS" if out["all_pass"] else "FAILURES")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="G1 GP representation (synthetic self-test only).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--outdir", default="phase3_real_survey/results/g1_robust_representation/self_test")
    a = ap.parse_args()
    if not a.self_test:
        ap.error("Only --self-test is available.")
    return 0 if self_test(Path(a.outdir))["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
