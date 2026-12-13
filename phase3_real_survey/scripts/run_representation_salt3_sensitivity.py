#!/usr/bin/env python3
"""
Gate G1 diverse-Ia sensitivity factorial (simulation only).

Implements the G1 specification v0.2.0, Section 7. The primary factorial
(`run_representation_operator_factorial.py`, frozen) is imported unchanged;
only the Ia model differs:

* SED: SALT3.DES5YR, flux = x0 [M0 + x1 M1] 10**(-0.4 c CL(lambda)), host
  component zero, rest phases -20..+50 d (zero flux outside).
* Population: Scolnic & Kessler 2016 Table 1, row "All", G10: asymmetric
  Gaussians in c and x1, drawn independently, truncated to |c| <= 0.3 and
  |x1| <= 3.
* Luminosity: x0 such that the rest-frame Bessell B AB peak magnitude of the
  x1 = c = 0 SED is M0 - alpha x1 + beta c + delta, delta ~ N(0, sigma_coh).
* Band validity: a band is observed at redshift z only if, for both the SDSS
  and the DECam response, the whole response (>= 1% of its maximum) divided by
  (1 + z) lies inside 2800-8000 A. The same band set is therefore used in all
  eight cells. Observations of an invalid band are removed after the cell is
  realized, so the noise draws of the valid bands are unchanged.

CC objects, operators, redshift grid, realizations and seeds are those of the
primary design. `--check-cc PRIMARY_DIR` verifies that the CC branch records
reproduce the primary run exactly.

No real-survey photometry, HEAD table or label is read.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
FACTORIAL_PATH = SCRIPTS / "run_representation_operator_factorial.py"


def _load_factorial():
    import importlib.util
    spec = importlib.util.spec_from_file_location("g1_factorial", FACTORIAL_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g1_factorial"] = mod
    spec.loader.exec_module(mod)
    return mod


fx = _load_factorial()
BANDS, SURVEYS, CELLS = fx.BANDS, fx.SURVEYS, fx.CELLS
B_WAVE, V_WAVE = 4302.57, 5428.55  # SALT2/3 colour-law reference wavelengths

SALT3_IA_MODEL = {
    "name": "SALT3.DES5YR",
    "model_dir": "models/SALT3/SALT3.DES5YR",
    "M0_AB": -19.365,
    "M0_source": "Kessler et al. 2019 (arXiv:1811.02379), H0 = 70; SALT m_B convention treated as Bessell B AB (approx. 0.1 mag)",
    "alpha": 0.14, "beta": 3.1,
    "alpha_beta_source": "Scolnic & Kessler 2016, ApJL 822, L35, G10 model",
    "sigma_coh": 0.10,
    "c_asym_gauss": [-0.043, 0.052, 0.107],
    "x1_asym_gauss": [0.945, 1.553, 0.257],
    "population_source": "Scolnic & Kessler 2016 (arXiv:1603.01559), Table 1, row All, G10",
    "c_range": [-0.3, 0.3], "x1_range": [-3.0, 3.0],
    "restlambda_range": [2800.0, 8000.0],
    "band_response_threshold": 0.01,
    "rest_filter": "filters/Bessell90/Bessell90_K09/B.dat",
}

SMOKE_OVERRIDES = {"redshift_grid": [0.03, 0.15, 0.40, 0.70],
                   "realizations_per_template_redshift": {"Ia": 6, "CC": 1},
                   "cc_template_limit_per_type": 1}


# ---------------------------------------------------------------------------
# SALT3 model
# ---------------------------------------------------------------------------
def read_salt_surface(path: Path):
    arr = np.loadtxt(gzip.open(path, "rt"))
    phases = np.unique(arr[:, 0])
    waves = np.unique(arr[:, 1])
    if arr.shape[0] != phases.size * waves.size:
        raise RuntimeError(f"{path} is not a regular phase x wavelength grid")
    flux = np.full((phases.size, waves.size), np.nan)
    pi = np.searchsorted(phases, arr[:, 0])
    wi = np.searchsorted(waves, arr[:, 1])
    flux[pi, wi] = arr[:, 2]
    return phases, waves, flux


def read_colorlaw(path: Path):
    lines = [l.strip() for l in gzip.open(path, "rt") if l.strip()]
    n = int(lines[0])
    coeffs = [float(x) for x in lines[1:1 + n]]
    lo = hi = None
    for l in lines[1 + n:]:
        if "min_lambda" in l:
            lo = float(l.split()[-1])
        if "max_lambda" in l:
            hi = float(l.split()[-1])
        if "version" in l and l.split()[-1] != "1":
            raise RuntimeError("Only SALT colour law version 1 is implemented")
    return coeffs, lo, hi


def colorlaw(wave, coeffs, lo, hi):
    """SALT2/3 colour law version 1: CL(B) = 0, CL(V) = -1; linear outside [lo, hi]."""
    alpha = 1.0 - sum(coeffs)
    poly = np.array([0.0, alpha, *coeffs])          # p(l) = alpha l + a1 l^2 + ...
    dpoly = np.polynomial.polynomial.polyder(poly)
    vmb = V_WAVE - B_WAVE
    l = (np.asarray(wave, float) - B_WAVE) / vmb
    l_lo, l_hi = (lo - B_WAVE) / vmb, (hi - B_WAVE) / vmb
    pv = np.polynomial.polynomial.polyval
    p = pv(l, poly)
    p = np.where(l < l_lo, pv(l_lo, poly) + pv(l_lo, dpoly) * (l - l_lo), p)
    p = np.where(l > l_hi, pv(l_hi, poly) + pv(l_hi, dpoly) * (l - l_hi), p)
    return -p


def interp_operator(grid, x):
    """Matrix A with A @ f(grid) == np.interp(x, grid, f, left=0, right=0)."""
    A = np.zeros((x.size, grid.size))
    j = np.searchsorted(grid, x) - 1
    ok = (x >= grid[0]) & (x <= grid[-1])
    j = np.clip(j, 0, grid.size - 2)
    t = (x - grid[j]) / (grid[j + 1] - grid[j])
    rows = np.arange(x.size)
    A[rows[ok], j[ok]] = 1.0 - t[ok]
    A[rows[ok], j[ok] + 1] += t[ok]
    return A


def band_weights(waves, resp_wave, resp, z):
    """w with fluxcal = w @ spectrum(waves), identical to fx.fluxcal_from_spectrum (dimming 1)."""
    A = interp_operator(waves, resp_wave / (1.0 + z))
    integrand = resp_wave * resp / (1.0 + z)
    tw = np.zeros(resp_wave.size)
    dx = np.diff(resp_wave)
    tw[:-1] += dx / 2
    tw[1:] += dx / 2
    den = np.trapezoid(fx.AB_FNU * fx.C_ANGSTROM_PER_S / resp_wave**2 * resp_wave * resp, resp_wave)
    return 1.0e11 * (A.T @ (integrand * tw)) / den


def response_edges(resp_wave, resp, threshold):
    m = resp >= threshold * np.max(resp)
    return float(resp_wave[m].min()), float(resp_wave[m].max())


def valid_bands(responses, z, ia):
    lo, hi = ia["restlambda_range"]
    out = []
    for b in BANDS:
        ok = True
        for survey in SURVEYS:
            rw, rt = responses[survey][b]
            e0, e1 = response_edges(rw, rt, ia["band_response_threshold"])
            ok &= (e0 / (1 + z) >= lo) and (e1 / (1 + z) <= hi)
        if ok:
            out.append(b)
    return out


def draw_asym(rng, mode, s_lo, s_hi, lo, hi):
    while True:
        if rng.random() < s_lo / (s_lo + s_hi):
            x = mode - abs(rng.standard_normal()) * s_lo
        else:
            x = mode + abs(rng.standard_normal()) * s_hi
        if lo <= x <= hi:
            return float(x)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(design, mode, sndata: Path, outdir: Path, shard=(0, 1), design_path=None):
    os.chdir(fx.REPO)
    runner_path = SCRIPTS / "run_stage3c_production_monte_carlo.py"
    runner = fx.load_module("stage3c_runner", runner_path)
    variance, sampling, uncertainty, passband = runner.variance, runner.sampling, runner.uncertainty, runner.passband
    rr = fx.load_module("robust_representation", SCRIPTS / design.get("extractor_script", "extract_robust_representation.py"))
    from astropy.cosmology import FlatLambdaCDM
    cosmo = FlatLambdaCDM(H0=design["cosmology"]["H0"], Om0=design["cosmology"]["Om0"])
    ia = design["ia_model"]
    if ia.get("name") != "SALT3.DES5YR":
        raise SystemExit("This script runs the SALT3 sensitivity design only.")

    mdir = sndata / ia["model_dir"]
    paths = {
        "sdss_simlib": sndata / "simlib/SDSS/SDSS_3year.SIMLIB",
        "des_simlib": sndata / "simlib/DES/DES-SN5YR_DES.SIMLIB",
        "sdss_fluxerr": sndata / "simlib/SDSS/SDSS_fluxErrModel.DAT",
        "des_fluxerr": sndata / "simlib/DES/DES-SN5YR_DES_FLUXERRMODEL_SIM.DAT",
        "bessell_b": sndata / ia["rest_filter"],
        "des_host_fixture": fx.REPO / runner.DES_HOST_GALMAG_GRID,
        "salt3_template_0": mdir / "salt3_template_0.dat.gz",
        "salt3_template_1": mdir / "salt3_template_1.dat.gz",
        "salt3_color_correction": mdir / "salt3_color_correction.dat.gz",
        "salt3_info": mdir / "SALT3.INFO",
    }
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(p)

    sdss_maps = uncertainty.map_index(uncertainty.parse_fluxerr_file(paths["sdss_fluxerr"]))
    des_maps = uncertainty.map_index(uncertainty.parse_fluxerr_file(paths["des_fluxerr"]))
    _, sdss_resp, des_resp, sdss_kcor, _ = runner.build_response_sets()
    responses = {"SDSS-II": sdss_resp, "DES-SN5YR": des_resp}
    bb = np.loadtxt(paths["bessell_b"])
    bessell_b = (bb[:, 0], bb[:, 1])
    des_host = runner.load_des_host_galmag_grid()
    late_days = rr.LATE_OFFSET_REST_DAYS

    s_ph, s_wave, M0 = read_salt_surface(paths["salt3_template_0"])
    ph1, wave1, M1 = read_salt_surface(paths["salt3_template_1"])
    if not (np.array_equal(s_ph, ph1) and np.array_equal(s_wave, wave1)):
        raise RuntimeError("SALT3 M0 and M1 grids differ")
    coeffs, cl_lo, cl_hi = read_colorlaw(paths["salt3_color_correction"])
    CL = colorlaw(s_wave, coeffs, cl_lo, cl_hi)
    wB = band_weights(s_wave, *bessell_b, 0.0)
    peak_B_10pc_ref = float(np.max(np.clip(M0, 0, None) @ wB))   # x0 = 1, x1 = c = 0
    m_b_native_ref = 27.5 - 2.5 * math.log10(peak_B_10pc_ref)

    simlibs = {"SDSS-II": runner.parse_simlib(paths["sdss_simlib"]),
               "DES-SN5YR": runner.parse_simlib(paths["des_simlib"])}
    groups = {"SDSS-II": sampling.grouped_libids(sampling.parse_simlib_libids(paths["sdss_simlib"], "SDSS-II"), "SDSS-II"),
              "DES-SN5YR": sampling.grouped_libids(sampling.parse_simlib_libids(paths["des_simlib"], "DES-SN5YR"), "DES-SN5YR")}
    pools = {}
    import hashlib
    for (survey, stratum), expected in fx.STAGE3C_POOL_SHA256.items():
        pool = runner.anchor_eligible_libids(groups[survey][stratum], simlibs[survey])
        got = hashlib.sha256(json.dumps([int(x) for x in pool], separators=(",", ":")).encode()).hexdigest()
        if got != expected:
            raise RuntimeError(f"Eligible pool differs from Stage 3C for {survey}/{stratum}")
        pools[(survey, stratum)] = pool

    # Library: the primary library with its Ia entry replaced by the SALT3 model.
    lib, lib_prov = fx.build_library({**design, "ia_model": {"sigma_M": 0.0}}, sndata, passband)  # Ia entry replaced below
    if lib[0]["class"] != "Ia":
        raise RuntimeError("Expected the Ia template first")
    lib[0] = {"template_id": "Ia_SALT3", "class": "Ia", "type_name": "Ia", "phases": s_ph,
              "norm": "SALT3", "wgt": None, "sha256": fx.sha256_file(paths["salt3_template_0"])}
    objects = []
    for t in lib:
        n = design["realizations_per_template_redshift"][t["class"]]
        for z in design["redshift_grid"]:
            for rid in range(n):
                objects.append((t["template_id"], float(z), rid))
    n_obj = len(objects)
    sequences = {key: sampling.deterministic_libid_sequence(pool, namespace=fx.NAMESPACE, survey=key[0],
                                                            stratum=key[1], n_needed=n_obj + 21)
                 for key, pool in pools.items()}
    by_id = {t["template_id"]: t for t in lib}
    validity = {f"{z:.3f}": valid_bands(responses, z, ia) for z in design["redshift_grid"]}

    outdir.mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = shard
    suffix = "" if shard_n == 1 else f".shard{shard_i}of{shard_n}"
    branches = outdir / f"factorial_branches{suffix}.jsonl"
    if branches.exists():
        raise RuntimeError(f"{branches} exists; refusing to overwrite.")
    weights_cache, table_cache, peaks_cache = {}, {}, {}
    rule = design["condition_donor_rule"]
    noise_scale = float(design.get("noise_scale", 1.0))
    n_written = 0
    with branches.open("w") as fout:
        for k, (tid, z, rid) in enumerate(objects):
            if k % shard_n != shard_i:
                continue
            t = by_id[tid]
            dl_pc = cosmo.luminosity_distance(z).to("pc").value
            rng_int = np.random.Generator(np.random.PCG64(fx.derive_seed("intrinsic", tid, f"{z:.3f}", rid)))
            salt = None
            if t["norm"] == "SALT3":
                # Same intrinsic stream name as the primary; a separate stream for (x1, c).
                delta = float(rng_int.normal(0.0, ia["sigma_coh"]))
                rng_pop = np.random.Generator(np.random.PCG64(fx.derive_seed("salt3_population", f"{z:.3f}", rid)))
                c = draw_asym(rng_pop, *ia["c_asym_gauss"], *ia["c_range"])
                x1 = draw_asym(rng_pop, *ia["x1_asym_gauss"], *ia["x1_range"])
                mag = ia["M0_AB"] - ia["alpha"] * x1 + ia["beta"] * c + delta
                x0 = 10 ** (-0.4 * (mag - m_b_native_ref))
                sed = x0 * (M0 + x1 * M1) * 10 ** (-0.4 * c * CL)[None, :]
                sed = np.clip(sed, 0.0, None)
                zkey = f"{z:.3f}"
                if zkey not in weights_cache:
                    weights_cache[zkey] = {(s, b): band_weights(s_wave, *responses[s][b], z)
                                           for s in SURVEYS for b in BANDS}
                tables0 = {kk: sed @ w for kk, w in weights_cache[zkey].items()}
                peak_phase = 0.0  # SALT definition: phase 0 is rest-frame B maximum
                scale = (10.0 / dl_pc) ** 2
                tables = {kk: v * scale for kk, v in tables0.items()}
                dmag = delta
                salt = {"x1": x1, "c": c, "delta": delta, "x0": x0, "mag_B_AB_standardized": mag}
            else:
                if tid not in peaks_cache:
                    peaks_cache[tid] = fx.rest_peak(t, bessell_b)
                peak_phase, _ = peaks_cache[tid]
                key = (tid, f"{z:.3f}")
                if key not in table_cache:
                    if len(table_cache) > 200:
                        table_cache.clear()
                    table_cache[key] = fx.phase_tables(t, z, responses)
                dmag = float(rng_int.normal(0.0, t["sigma_M"]))
                amp_mag = t["magoff"] + dmag
                scale = (10.0 / dl_pc) ** 2 * 10 ** (-0.4 * amp_mag)
                tables = {kk: v * scale for kk, v in table_cache[key].items()}

            strata = {"SDSS-II": ("82N", "82S")[rid % 2], "DES-SN5YR": ("SHALLOW", "DEEP")[(rid // 2) % 2]}
            entries = {s: simlibs[s][int(sequences[(s, strata[s])][k])] for s in SURVEYS}
            fallbacks = {s: [simlibs[s][int(x)] for x in sequences[(s, strata[s])][k + 1:k + 21]] for s in SURVEYS}
            q = float(np.random.Generator(np.random.PCG64(fx.derive_seed("peak_anchor", tid, f"{z:.3f}", rid))).random())
            peaks = {s: runner.map_peak_anchor_quantile(entries[s], q)[0] for s in SURVEYS}
            sbvals = design["des_sbmag_values"]
            sbmag = float(sbvals[fx.derive_seed("sbmag", tid, f"{z:.3f}", rid) % len(sbvals)])
            truth = {(P, C): fx.noiseless_truth(tables, P, t["phases"], peak_phase, peaks[C], z, late_days)
                     for P in SURVEYS for C in SURVEYS}
            keep_bands = validity[f"{z:.3f}"] if t["norm"] == "SALT3" else list(BANDS)
            if t["norm"] == "SALT3":
                for tr in truth.values():
                    for x, y in fx.COLOR_PAIRS:
                        if x not in keep_bands or y not in keep_bands:
                            tr[f"color_{x}_minus_{y}_ref"] = float("nan")
                            tr[f"dcolor_{x}_minus_{y}_late"] = float("nan")
            zs = {}
            for C in SURVEYS:
                n_ep = sum(1 for o in entries[C]["obs"] if o["band"] in BANDS)
                zs[C] = noise_scale * np.random.Generator(np.random.PCG64(
                    fx.derive_seed("noise", tid, f"{z:.3f}", rid, f"cadence={C}"))).standard_normal(n_ep)
            for cell in CELLS:
                P, C, N = [{"S": "SDSS-II", "D": "DES-SN5YR"}[x] for x in cell]
                donor_rng = np.random.Generator(np.random.PCG64(fx.derive_seed("donor", tid, f"{z:.3f}", rid, cell)))
                mjd, band, flux, err, ftrue = fx.realize_cell(
                    P=P, C=C, N=N, entries=entries, fallbacks=fallbacks, peak_mjd=peaks[C], tables=tables,
                    template_phases=t["phases"], peak_phase=peak_phase, z=z, z_scores=zs[C],
                    runner=runner, variance=variance, sdss_maps=sdss_maps, des_maps=des_maps,
                    des_host=des_host, sbmag=sbmag, rule=rule, donor_rng=donor_rng)
                m = np.isin(band, keep_bands)
                mjd, band, flux, err, ftrue = mjd[m], band[m], flux[m], err[m], ftrue[m]
                r4 = rr.extract(mjd, band, flux, err, z, min_supported_bands=4).as_dict()
                r3 = (rr.extract(mjd, band, flux, err, z, min_supported_bands=3).as_dict()
                      if r4["reason"] == "too_few_supported_bands" else r4)
                tr = truth[(P, C)]
                rec = {"object_index": k, "template_id": tid, "class": t["class"], "type_name": t["type_name"],
                       "wgt": t["wgt"], "redshift": z, "realization_id": rid, "cell": cell,
                       "libid_cadence": entries[C]["libid"], "libid_noise": entries[N]["libid"],
                       "strata": strata, "des_sbmag": sbmag, "peak_mjd": peaks[C], "delta_mag_intrinsic": dmag,
                       "peak_true_fluxcal_r": float(np.max(ftrue[band == "r"])) if np.any(band == "r") else None,
                       "truth": tr, "season_contains_true_peak": None,
                       "rule4": fx.compact_result(r4), "rule3": fx.compact_result(r3)}
                if salt is not None:
                    rec["salt3"] = salt
                    rec["valid_bands"] = keep_bands
                qc = r4["qc"]
                if qc.get("season_start_mjd") is not None:
                    rec["season_contains_true_peak"] = bool(qc["season_start_mjd"] <= tr["t_ref_mjd"] <= qc["season_end_mjd"])
                fout.write(json.dumps(rec, default=float) + "\n")
                n_written += 1
            if (k + 1) % 200 == 0:
                print(f"  objects {k + 1}/{n_obj}", flush=True)

    manifest = {
        "gate": "G1", "script": Path(__file__).name, "mode": mode,
        "analysis_status": "PRODUCTION" if mode == "production" else "NOT_FOR_ANALYSIS",
        "created_utc": datetime.now(timezone.utc).isoformat(), "design": design,
        "derived": {"m_b_native_ref_x0_1": m_b_native_ref, "valid_bands_by_redshift": validity,
                    "colorlaw_check": {"CL_B": float(colorlaw([B_WAVE], coeffs, cl_lo, cl_hi)[0]),
                                       "CL_V": float(colorlaw([V_WAVE], coeffs, cl_lo, cl_hi)[0])}},
        "n_objects": n_obj, "n_branch_records": n_written, "cells": list(CELLS),
        "real_survey_photometry_read": False, "real_survey_labels_read": False,
        "classifier_executed": False, "threshold_tuned": False,
        "inputs_sha256": {**{k: fx.sha256_file(v) for k, v in paths.items()},
                          "sdss_kcor": fx.sha256_file(Path(sdss_kcor)),
                          "stage3c_runner": fx.sha256_file(runner_path),
                          "extract_robust_representation.py": fx.sha256_file(SCRIPTS / "extract_robust_representation.py"),
                          "extractor_sha256": fx.sha256_file(SCRIPTS / design.get("extractor_script", "extract_robust_representation.py")),
                          "run_representation_operator_factorial.py": fx.sha256_file(FACTORIAL_PATH),
                          Path(__file__).name: fx.sha256_file(Path(__file__)),
                          **lib_prov["pippin_population_sha256"], "non1a_list": lib_prov["non1a_list_sha256"]},
        "outputs_sha256": {branches.name: fx.sha256_file(branches)},
        "shard": {"index": shard_i, "count": shard_n},
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
    if design_path is not None:
        manifest["design_file"] = str(design_path)
        manifest["design_file_sha256"] = fx.sha256_file(Path(design_path))
    (outdir / f"factorial_manifest{suffix}.json").write_text(json.dumps(manifest, indent=2, default=float) + "\n")
    return manifest


def check_cc(salt_dir: Path, primary_dir: Path) -> dict:
    """CC branch records of the SALT3 run must equal the primary run's, record for record."""
    def cc_rows(d):
        out = {}
        for f in sorted(d.glob("factorial_branches*.jsonl")):
            for line in f.open():
                r = json.loads(line)
                if r["class"] == "CC":
                    out[(r["template_id"], r["redshift"], r["realization_id"], r["cell"])] = line.strip()
        return out
    a, b = cc_rows(salt_dir), cc_rows(primary_dir)
    diff = [k for k in a if b.get(k) != a[k]]
    return {"n_salt3_cc": len(a), "n_primary_cc": len(b), "n_mismatch": len(diff),
            "pass": len(a) == len(b) and not diff, "first_mismatches": [list(k) for k in diff[:5]]}


def self_check(sndata: Path) -> dict:
    """Colour-law and normalization checks on the model alone (no simulation)."""
    mdir = sndata / SALT3_IA_MODEL["model_dir"]
    coeffs, lo, hi = read_colorlaw(mdir / "salt3_color_correction.dat.gz")
    ph, wave, M0 = read_salt_surface(mdir / "salt3_template_0.dat.gz")
    CL = colorlaw(wave, coeffs, lo, hi)
    bb = np.loadtxt(sndata / SALT3_IA_MODEL["rest_filter"])
    wB = band_weights(wave, bb[:, 0], bb[:, 1], 0.0)
    k0 = int(np.argmax(np.clip(M0, 0, None) @ wB))
    spec0 = np.clip(M0[k0], 0, None)
    # Bessell V from the same SNDATA filter set
    vv = np.loadtxt(sndata / "filters/Bessell90/Bessell90_K09/V.dat")
    wV = band_weights(wave, vv[:, 0], vv[:, 1], 0.0)
    bv = lambda s: -2.5 * math.log10((s @ wB) / (s @ wV))
    red = spec0 * 10 ** (-0.4 * 0.1 * CL)
    # B-band flux must agree with fx.fluxcal_from_spectrum
    direct = fx.fluxcal_from_spectrum(wave, spec0, bb[:, 0], bb[:, 1], 0.0, 1.0)
    out = {"CL_B": float(colorlaw([B_WAVE], coeffs, lo, hi)[0]), "CL_V": float(colorlaw([V_WAVE], coeffs, lo, hi)[0]),
           "peak_phase_B": float(ph[k0]), "delta_BV_for_c_0.1": bv(red) - bv(spec0),
           "band_weights_vs_direct_rel": abs((spec0 @ wB) / direct - 1.0)}
    out["pass"] = bool(abs(out["CL_B"]) < 1e-9 and abs(out["CL_V"] + 1) < 1e-9 and abs(out["peak_phase_B"]) <= 1.0
                       and abs(out["delta_BV_for_c_0.1"] - 0.1) < 0.02 and out["band_weights_vs_direct_rel"] < 1e-3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="G1 diverse-Ia (SALT3) sensitivity factorial (simulation only).")
    ap.add_argument("--mode", choices=["self-check", "smoke", "production"])
    ap.add_argument("--design", type=Path)
    ap.add_argument("--sndata-root", type=Path, default=Path(os.environ.get("SNDATA_ROOT", fx.DEFAULT_SNDATA)))
    ap.add_argument("--outdir", type=Path)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--check-cc", type=Path, metavar="PRIMARY_DIR")
    args = ap.parse_args()
    # run() changes directory to the repository root: make every path absolute first.
    for name in ("design", "outdir", "check_cc", "sndata_root"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())

    if args.mode == "self-check":
        r = self_check(args.sndata_root)
        print(json.dumps(r, indent=2))
        return 0 if r["pass"] else 1
    if args.check_cc:
        if args.outdir is None:
            ap.error("--check-cc needs --outdir (the SALT3 run directory)")
        r = check_cc(args.outdir, args.check_cc)
        out = args.outdir / "cc_reproduction_check.json"
        out.write_text(json.dumps(r, indent=2) + "\n")
        print(json.dumps(r, indent=2))
        return 0 if r["pass"] else 1

    if args.design:
        design = json.loads(args.design.read_text())
    else:
        design = json.loads(json.dumps(fx.DRAFT_DESIGN))
        design["ia_model"] = dict(SALT3_IA_MODEL)
        design["run_label"] = "salt3_sensitivity"
    if args.mode == "production":
        if design.get("status") != "FROZEN":
            raise SystemExit("Production refused: the design is not FROZEN.")
        outdir = args.outdir or fx.RESULTS / ("factorial_production_" + design["run_label"])
    elif args.mode == "smoke":
        design.update(SMOKE_OVERRIDES)
        outdir = args.outdir or fx.RESULTS / "salt3_smoke"
    else:
        ap.error("--mode is required")
    si, sn = (int(x) for x in args.shard.split("/"))
    m = run(design, args.mode, args.sndata_root, outdir, (si, sn), args.design)
    print(f"{m['mode']}: {m['n_objects']} objects, {m['n_branch_records']} records -> {outdir}")
    print("valid bands:", m["derived"]["valid_bands_by_redshift"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
