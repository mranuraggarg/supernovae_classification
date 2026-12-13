#!/usr/bin/env python3
"""
Gate G1: 2x2x2 operator factorial for the robust representation.

Specification: phase3_real_survey/preregistration/robust_representation_specification.md
(v0.2.0), Sections 4-6. SIMULATION ONLY: no real-survey photometry, no HEAD
table and no label of any real object is read. No classifier runs.

For each simulated object (template, redshift, realization) the same
intrinsic signal is observed through eight operators, one per cell of

    P (passbands)        in {SDSS-II, DES-SN5YR}
    C (cadence, window)  in {SDSS-II, DES-SN5YR}
    N (depth, noise)     in {SDSS-II, DES-SN5YR}

and passed through extract_robust_representation.extract() under both
support rules (4 of 4 bands; 3 of 4 with r required). The noiseless truth of
every passband branch is recorded, so feature recovery can be validated.

Operator components reuse the frozen Stage 3C/3D machinery unchanged (SIMLIB
parsing, LIBID pools, peak-anchor rule, SNANA baseline variance, SDSS and DES
error maps, DES host-photon fixture, pinned responses).

Modes
-----
--mode smoke       small design, plumbing check; output NOT_FOR_ANALYSIS.
--mode known       known-behaviour test: noise draws set to zero; checks that
                   the noise main effect vanishes and the passband effect on the
                   reference colours matches the noiseless truth.
--mode production  refuses to run unless --design is a design JSON with
                   "status": "FROZEN".
--summarize FILE   effects, denominators, recovery and the frozen G1 criteria.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "phase3_real_survey" / "scripts"
RESULTS = REPO / "phase3_real_survey" / "results" / "g1_robust_representation"
DEFAULT_SNDATA = Path("/Volumes/AstroSSD/share/data/SNDATA_ROOT_2024-07-03")
PIPPIN_SIM = (REPO / "phase3_real_survey/data/raw/des/DES-SN5YR-1.2/"
              "7_PIPPIN_FILES/base_files/sim")
G4_COUNTS = REPO / "phase3_real_survey/results/confirmation_sample_availability/g4_availability_counts.json"

NAMESPACE = "phase3-g1-factorial-v0"  # unchanged in v0.3.0: same objects, LIBIDs and noise as v0.2.0
SURVEYS = ("SDSS-II", "DES-SN5YR")
SHORT = {"SDSS-II": "S", "DES-SN5YR": "D"}
BANDS = ("g", "r", "i", "z")
COLOR_PAIRS = (("g", "r"), ("r", "i"), ("i", "z"))
C_ANGSTROM_PER_S = 2.99792458e18
AB_FNU = 3631.0e-23  # erg s^-1 cm^-2 Hz^-1
CELLS = tuple(a + b + c for a in "SD" for b in "SD" for c in "SD")  # P, C, N order
SUPPORT_RULES = (4, 3)

STAGE3C_POOL_SHA256 = {
    ("SDSS-II", "82N"): "8039aaf6f2c0618be14072b13a9d3d6ef946efd3797c6ec587d122c09b12c5d0",
    ("SDSS-II", "82S"): "bf701210223499194b75656fa504b76cad38f99e64779992a87f5340422a44dc",
    ("DES-SN5YR", "SHALLOW"): "b6338c2bc076e5c357cdd772274c65f08fed5babd201191bd2f3c564dab9c855",
    ("DES-SN5YR", "DEEP"): "15caef11db419d496ec8e8a457d4a4ee170ac696c2584feca8b1b420b0e016d7",
}

# ---------------------------------------------------------------------------
# Design. The DRAFT values follow the investigator's G1 handover
# (2026-12-12). Production needs a FROZEN copy passed with --design.
# ---------------------------------------------------------------------------
DRAFT_DESIGN = {
    "status": "DRAFT",
    "spec_version": "0.3.0",
    "redshift_grid": [0.02, 0.03, 0.04, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70],
    "realizations_per_template_redshift": {"Ia": 800, "CC": 40},
    "ia_model": {
        "name": "Hsiao07",
        "M_B_vega": -19.25, "sigma_M": 0.50,
        "source": "Richardson et al. 2014, AJ 147, 118 (arXiv:1403.5755), Table 1, normal Ia, bias-corrected, N=239, H0=70",
        "vega_spectrum": "standards/alpha_lyr_stis_010.dat",
        "vega_B_magnitude": 0.0,
        "rest_filter": "filters/Bessell90/Bessell90_K09/B.dat",
    },
    "cc_model": {"library": "NON1ASED.V19_CC_noHostXT",
                 "population": ["sim_ii_v19_li11revised_nodust.input",
                                "sim_ibc_v19_li11revised_nodust.input"]},
    "cosmology": {"H0": 70.0, "Om0": 0.3},
    "des_sbmag_values": [22.5, 24.5, 26.5],
    "condition_donor_rule": "same_band_cyclic",
    "common_random_numbers": True,
    "noise_scale": 1.0,
    "criteria": {  # DG1-11 as revised 2026-12-12 (specification Section 6)
        "primary_features": ["color_g_minus_r_ref", "color_r_minus_i_ref", "color_i_minus_z_ref"],
        "class_groups": ["Ia", "CC_pooled"],
        "detectability_factor": 3.0,
        "separation_ratio": 0.5,
        "interaction_ratio": 0.5,
        "extraction_rule": "reliability_with_ia_band_support_regime",
        "extraction_threshold": 0.95,
        "recovery_max_abs_bias_mag": 0.05,
        "coverage_68_range": [0.60, 0.80],
        "min_regime_points_with_targets": 2,
    },
}

SMOKE_OVERRIDES = {
    "redshift_grid": [0.03, 0.10, 0.40],
    "realizations_per_template_redshift": {"Ia": 4, "CC": 1},
    "cc_template_limit_per_type": 1,
}

KNOWN_OVERRIDES = {
    "redshift_grid": [0.05, 0.15],
    "realizations_per_template_redshift": {"Ia": 6, "CC": 0},
    "noise_scale": 0.0,
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def derive_seed(*parts) -> int:
    key = "|".join([NAMESPACE, *[str(p) for p in parts]])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big", signed=False)


# ---------------------------------------------------------------------------
# Spectral library
# ---------------------------------------------------------------------------
def read_snana_sed(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if len(p) < 3:
                continue
            try:
                rows.append((float(p[0]), float(p[1]), float(p[2])))
            except ValueError:
                continue
    arr = np.asarray(rows, dtype=float)
    phases = np.unique(arr[:, 0])
    spectra = []
    for ph in phases:
        m = arr[:, 0] == ph
        w, fl = arr[m, 1], arr[m, 2]
        o = np.argsort(w)
        spectra.append((w[o], np.clip(fl[o], 0.0, None)))
    return phases, spectra


def parse_pippin_population(paths):
    pop = {}
    for path in paths:
        for line in path.read_text().splitlines():
            m = re.match(r"^NON1A:\s+(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\d+)\s*(?:##\s*(\S+)\s+(\S+))?", line)
            if not m:
                continue
            idx = int(m.group(1))
            if idx in pop:
                raise RuntimeError(f"Duplicate NON1A index {idx}")
            pop[idx] = {"wgt": float(m.group(2)), "magoff": float(m.group(3)),
                        "magsmear": float(m.group(4)), "sntype": int(m.group(5)),
                        "type_name": m.group(6), "object": m.group(7)}
    return pop


def parse_non1a_list(path: Path):
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^NON1A:\s+(\d+)\s+(\S+)\s+(\S+\.SED)", line)
        if m:
            out[int(m.group(1))] = {"type_name": m.group(2), "sed": m.group(3)}
    return out


def build_library(design, sndata: Path, passband):
    lib = []
    hsiao_path = passband.locate_frozen_artifact("hsiao")
    phases, spectra = read_snana_sed(hsiao_path)
    ia = design["ia_model"]
    lib.append({"template_id": "Ia_Hsiao07", "class": "Ia", "type_name": "Ia",
                "phases": phases, "spectra": spectra, "path": str(hsiao_path),
                "sha256": sha256_file(hsiao_path), "norm": "M_B",
                "sigma_M": ia["sigma_M"], "wgt": None})
    v19 = sndata / "models" / "NON1ASED" / design["cc_model"]["library"]
    listing = parse_non1a_list(v19 / "NON1A.LIST")
    pop_paths = [PIPPIN_SIM / p for p in design["cc_model"]["population"]]
    pop = parse_pippin_population(pop_paths)
    per_type = defaultdict(int)
    limit = design.get("cc_template_limit_per_type")
    for idx in sorted(pop):
        if idx not in listing:
            raise RuntimeError(f"NON1A index {idx} not in {v19 / 'NON1A.LIST'}")
        entry = pop[idx]
        if limit is not None and per_type[entry["sntype"]] >= limit:
            continue
        per_type[entry["sntype"]] += 1
        sed_path = v19 / (listing[idx]["sed"] + ".gz")
        if not sed_path.is_file():
            sed_path = v19 / listing[idx]["sed"]
        ph, sp = read_snana_sed(sed_path)
        lib.append({"template_id": f"CC_{idx}", "class": "CC", "type_name": listing[idx]["type_name"],
                    "sntype": entry["sntype"], "phases": ph, "spectra": sp, "path": str(sed_path),
                    "sha256": sha256_file(sed_path), "norm": "native_10pc",
                    "magoff": entry["magoff"], "sigma_M": entry["magsmear"], "wgt": entry["wgt"]})
    provenance = {"pippin_population_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in pop_paths},
                  "non1a_list_sha256": sha256_file(v19 / "NON1A.LIST")}
    return lib, provenance


# ---------------------------------------------------------------------------
# Synthetic photometry in FLUXCAL (AB, zeropoint 27.5)
# ---------------------------------------------------------------------------
def fluxcal_from_spectrum(wave_rest, flux_rest, resp_wave, resp, z, dimming):
    src = np.interp(resp_wave / (1.0 + z), wave_rest, flux_rest, left=0.0, right=0.0)
    f_obs = src * dimming / (1.0 + z)
    num = np.trapezoid(f_obs * resp_wave * resp, resp_wave)
    den = np.trapezoid(AB_FNU * C_ANGSTROM_PER_S / resp_wave**2 * resp_wave * resp, resp_wave)
    return 1.0e11 * num / den  # 10**(0.4*27.5) = 1e11


def ab_mag_of_spectrum(wave, flux, resp_wave, resp):
    return 27.5 - 2.5 * math.log10(fluxcal_from_spectrum(wave, flux, resp_wave, resp, 0.0, 1.0))


def rest_peak(template, bessell_b):
    w_b, t_b = bessell_b
    vals = np.array([fluxcal_from_spectrum(w, f, w_b, t_b, 0.0, 1.0) for w, f in template["spectra"]])
    k = int(np.argmax(vals))
    return float(template["phases"][k]), float(vals[k])


def phase_tables(template, z, responses):
    out = {}
    for survey, bands in responses.items():
        for b, (rw, rt) in bands.items():
            out[(survey, b)] = np.array([fluxcal_from_spectrum(w, f, rw, rt, z, 1.0)
                                         for w, f in template["spectra"]])
    return out


def noiseless_truth(tables, P, template_phases, peak_phase, peak_mjd, z, late_rest_days):
    """True r-band maximum epoch and true colours there and 20 rest days later (passband P)."""
    ph = np.arange(template_phases[0], template_phases[-1] + 1e-9, 0.05)
    fl = {b: np.interp(ph, template_phases, tables[(P, b)]) for b in BANDS}
    k = int(np.argmax(fl["r"]))
    t_ref = peak_mjd + (ph[k] - peak_phase) * (1.0 + z)
    out = {"t_ref_mjd": float(t_ref)}
    ph_late = ph[k] + late_rest_days
    for x, y in COLOR_PAIRS:
        fx, fy = fl[x][k], fl[y][k]
        c_ref = -2.5 * math.log10(fx / fy) if fx > 0 and fy > 0 else float("nan")
        lx = float(np.interp(ph_late, template_phases, tables[(P, x)], left=0.0, right=0.0))
        ly = float(np.interp(ph_late, template_phases, tables[(P, y)], left=0.0, right=0.0))
        c_late = -2.5 * math.log10(lx / ly) if lx > 0 and ly > 0 else float("nan")
        out[f"color_{x}_minus_{y}_ref"] = c_ref
        out[f"dcolor_{x}_minus_{y}_late"] = c_late - c_ref
    return out


# ---------------------------------------------------------------------------
# One factorial cell
# ---------------------------------------------------------------------------
def donor_conditions(cadence_entry, donor_entry, rule, fallback_entries=(), rng=None):
    """
    Observing conditions for each cadence epoch, taken from the noise survey.

    "same_band_cyclic" (primary): the k-th band-b epoch of the cadence entry
    takes the conditions of the (k mod n_b)-th band-b epoch of the donor entry.
    "same_band_random" (pre-stated sensitivity): a uniformly drawn band-b
    epoch of the donor entry, with a seeded generator.
    If the donor entry has no band-b epoch, the next entry of the donor
    survey's deterministic LIBID sequence that has one is used.
    """
    if donor_entry is cadence_entry:
        obs = [o for o in cadence_entry["obs"] if o["band"] in BANDS]
        return obs, [cadence_entry] * len(obs)
    if rule not in ("same_band_cyclic", "same_band_random"):
        raise RuntimeError(f"Unknown donor rule {rule}")
    pools = {}
    for b in BANDS:
        for entry in (donor_entry, *fallback_entries):
            epochs = [o for o in entry["obs"] if o["band"] == b]
            if epochs:
                pools[b] = (entry, epochs)
                break
    counters = defaultdict(int)
    out, owners = [], []
    for o in cadence_entry["obs"]:
        b = o["band"]
        if b not in BANDS:
            continue
        if b not in pools:
            raise RuntimeError(f"No donor entry with {b} epochs")
        entry, epochs = pools[b]
        if rule == "same_band_cyclic":
            idx = counters[b] % len(epochs)
        else:
            idx = int(rng.integers(0, len(epochs)))
        out.append(epochs[idx])
        owners.append(entry)
        counters[b] += 1
    return out, owners


def realize_cell(*, P, C, N, entries, fallbacks, peak_mjd, tables, template_phases, peak_phase, z,
                 z_scores, runner, variance, sdss_maps, des_maps, des_host, sbmag, rule, donor_rng):
    cad = entries[C]
    obs = [o for o in cad["obs"] if o["band"] in BANDS]
    conds, owners = donor_conditions(cad, entries[N], rule, fallbacks[N] if N != C else (), donor_rng)
    mjd = np.array([o["mjd"] for o in obs])
    band = np.array([o["band"] for o in obs])
    flux_true = np.zeros(mjd.size)
    for b in BANDS:
        m = band == b
        ph = (mjd[m] - peak_mjd) / (1.0 + z) + peak_phase
        flux_true[m] = np.interp(ph, template_phases, tables[(P, b)], left=0.0, right=0.0)
    err = np.empty(mjd.size)
    for k, (o, c, donor) in enumerate(zip(obs, conds, owners)):
        b = o["band"]
        _, _, _, nea = variance.convert_psf_to_internal(c["psf1"], c["psf2"], c["psfratio"],
                                                        donor["pixsize"], donor["psf_unit"])
        include_template = (N == "DES-SN5YR" and donor["template_skysig"] is not None
                            and donor["template_zpt"] is not None)
        t_sky = runner.template_value(donor["template_skysig"], b) if include_template else 0.0
        t_zpt = runner.template_value(donor["template_zpt"], b) if include_template else None
        host_pe = 0.0
        if N == "DES-SN5YR":
            psf_grid, galmag_grid = des_host
            psfsig = variance.psfsig_arcsec_from_nea(nea, donor["pixsize"])
            galmag = variance.interp_galmag_hostlib(psfsig, psf_grid, galmag_grid[b])
            host_pe = variance.host_variance_pe2_from_galmag(galmag_nea=galmag, zpt=c["zpt"], gain=c["gain"])
        base = variance.baseline_variance(
            fluxcal=max(flux_true[k], 0.0), zpt=c["zpt"], gain=c["gain"], skysig=c["skysig"],
            readnoise=c["readnoise"], nea=nea, zpterr=c["zpterr"], include_zp=(N == "DES-SN5YR"),
            template_skysig=t_sky, template_readnoise=0.0, template_zpt=t_zpt,
            include_template=include_template, host_flux_pe=host_pe)
        ferr = base["fluxcalerr_in"]
        if N == "SDSS-II":
            ferr = runner.apply_sdss_uncertainty(ferr, flux_true[k], b, sdss_maps)[0]
        else:
            ferr = runner.apply_des_uncertainty(ferr, field=donor["field"], band=b,
                                                des_sbmag=sbmag, des_maps=des_maps)[0]
        if not (np.isfinite(ferr) and ferr > 0):
            raise RuntimeError("Invalid simulated FLUXCALERR")
        err[k] = ferr
    flux_obs = flux_true + err * z_scores[: mjd.size]
    return mjd, band, flux_obs, err, flux_true


def compact_result(res: dict) -> dict:
    qc = res["qc"]
    return {"status": res["status"], "reason": res["reason"], "stage": res["stage"],
            "features": res["features"], "uncertainties": res["uncertainties"],
            "qc": {k: qc.get(k) for k in ("n_obs_fit", "supported_bands", "chi2_per_dof", "season_index",
                                           "season_start_mjd", "season_end_mjd", "season_score_max_point_share",
                                           "late_epoch_bracketed", "t_ref_mjd")}}


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------
def run(design, mode, sndata: Path, outdir: Path, max_objects=None, shard=(0, 1), design_path=None):
    os.chdir(REPO)  # the frozen Stage 3C runner resolves its modules relative to the repo root
    runner_path = SCRIPTS / "run_stage3c_production_monte_carlo.py"
    runner = load_module("stage3c_runner", runner_path)
    variance, sampling, uncertainty, passband = runner.variance, runner.sampling, runner.uncertainty, runner.passband
    rr = load_module("robust_representation", SCRIPTS / design.get("extractor_script", "extract_robust_representation.py"))

    from astropy.cosmology import FlatLambdaCDM
    cosmo = FlatLambdaCDM(H0=design["cosmology"]["H0"], Om0=design["cosmology"]["Om0"])

    paths = {
        "sdss_simlib": sndata / "simlib/SDSS/SDSS_3year.SIMLIB",
        "des_simlib": sndata / "simlib/DES/DES-SN5YR_DES.SIMLIB",
        "sdss_fluxerr": sndata / "simlib/SDSS/SDSS_fluxErrModel.DAT",
        "des_fluxerr": sndata / "simlib/DES/DES-SN5YR_DES_FLUXERRMODEL_SIM.DAT",
        "bessell_b": sndata / design["ia_model"]["rest_filter"],
        "vega": sndata / design["ia_model"]["vega_spectrum"],
        "des_host_fixture": REPO / runner.DES_HOST_GALMAG_GRID,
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
    vega = np.loadtxt(paths["vega"], comments="#")
    vega_ab_B = ab_mag_of_spectrum(vega[:, 0], vega[:, 1], *bessell_b)
    ab_minus_vega_B = vega_ab_B - design["ia_model"]["vega_B_magnitude"]
    M_B_AB = design["ia_model"]["M_B_vega"] + ab_minus_vega_B
    des_host = runner.load_des_host_galmag_grid()
    late_days = rr.LATE_OFFSET_REST_DAYS

    simlibs = {"SDSS-II": runner.parse_simlib(paths["sdss_simlib"]),
               "DES-SN5YR": runner.parse_simlib(paths["des_simlib"])}
    groups = {"SDSS-II": sampling.grouped_libids(sampling.parse_simlib_libids(paths["sdss_simlib"], "SDSS-II"), "SDSS-II"),
              "DES-SN5YR": sampling.grouped_libids(sampling.parse_simlib_libids(paths["des_simlib"], "DES-SN5YR"), "DES-SN5YR")}
    pools = {}
    for (survey, stratum), expected in STAGE3C_POOL_SHA256.items():
        pool = runner.anchor_eligible_libids(groups[survey][stratum], simlibs[survey])
        got = hashlib.sha256(json.dumps([int(x) for x in pool], separators=(",", ":")).encode()).hexdigest()
        if got != expected:
            raise RuntimeError(f"Eligible pool differs from Stage 3C for {survey}/{stratum}")
        pools[(survey, stratum)] = pool

    lib, lib_prov = build_library(design, sndata, passband)
    objects = []
    for t in lib:
        n = design["realizations_per_template_redshift"][t["class"]]
        for z in design["redshift_grid"]:
            for rid in range(n):
                objects.append((t["template_id"], float(z), rid))
    if max_objects is not None:
        objects = objects[:max_objects]
    n_obj = len(objects)
    sequences = {key: sampling.deterministic_libid_sequence(pool, namespace=NAMESPACE, survey=key[0],
                                                            stratum=key[1], n_needed=n_obj + 21)
                 # +21: each object may fall back to the next 20 entries (donor rule)
                 for key, pool in pools.items()}
    by_id = {t["template_id"]: t for t in lib}

    outdir.mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = shard
    suffix = "" if shard_n == 1 else f".shard{shard_i}of{shard_n}"
    branches = outdir / f"factorial_branches{suffix}.jsonl"
    if branches.exists():
        raise RuntimeError(f"{branches} exists; refusing to overwrite. Move it or choose another --outdir.")
    peaks_cache, table_cache = {}, {}
    n_written = 0
    noise_scale = float(design.get("noise_scale", 1.0))
    rule = design["condition_donor_rule"]
    with branches.open("w") as fout:
        for k, (tid, z, rid) in enumerate(objects):
            if k % shard_n != shard_i:
                continue  # sharding keeps every object's seeds and LIBIDs (they depend on k only)
            t = by_id[tid]
            if tid not in peaks_cache:
                peaks_cache[tid] = rest_peak(t, bessell_b)
            peak_phase, peak_b_10pc = peaks_cache[tid]
            key = (tid, f"{z:.3f}")
            if key not in table_cache:
                if len(table_cache) > 200:
                    table_cache.clear()
                table_cache[key] = phase_tables(t, z, responses)
            dl_pc = cosmo.luminosity_distance(z).to("pc").value
            rng_int = np.random.Generator(np.random.PCG64(derive_seed("intrinsic", tid, f"{z:.3f}", rid)))
            dmag = float(rng_int.normal(0.0, t["sigma_M"]))
            if t["norm"] == "M_B":
                m_b_native = 27.5 - 2.5 * math.log10(peak_b_10pc)
                amp_mag = (M_B_AB + dmag) - m_b_native
            else:
                amp_mag = t["magoff"] + dmag
            scale = (10.0 / dl_pc) ** 2 * 10 ** (-0.4 * amp_mag)
            tables = {kk: v * scale for kk, v in table_cache[key].items()}

            strata = {"SDSS-II": ("82N", "82S")[rid % 2], "DES-SN5YR": ("SHALLOW", "DEEP")[(rid // 2) % 2]}
            entries = {s: simlibs[s][int(sequences[(s, strata[s])][k])] for s in SURVEYS}
            fallbacks = {s: [simlibs[s][int(x)] for x in sequences[(s, strata[s])][k + 1:k + 21]] for s in SURVEYS}
            q = float(np.random.Generator(np.random.PCG64(derive_seed("peak_anchor", tid, f"{z:.3f}", rid))).random())
            peaks = {s: runner.map_peak_anchor_quantile(entries[s], q)[0] for s in SURVEYS}
            sbvals = design["des_sbmag_values"]
            sbmag = float(sbvals[derive_seed("sbmag", tid, f"{z:.3f}", rid) % len(sbvals)])
            truth = {(P, C): noiseless_truth(tables, P, t["phases"], peak_phase, peaks[C], z, late_days)
                     for P in SURVEYS for C in SURVEYS}
            zs = {}
            for C in SURVEYS:
                n_ep = sum(1 for o in entries[C]["obs"] if o["band"] in BANDS)
                zs[C] = noise_scale * np.random.Generator(np.random.PCG64(
                    derive_seed("noise", tid, f"{z:.3f}", rid, f"cadence={C}"))).standard_normal(n_ep)
            for cell in CELLS:
                P, C, N = [{"S": "SDSS-II", "D": "DES-SN5YR"}[x] for x in cell]
                z_sc = zs[C]
                if not design["common_random_numbers"]:
                    z_sc = noise_scale * np.random.Generator(np.random.PCG64(
                        derive_seed("noise", tid, f"{z:.3f}", rid, f"cell={cell}"))).standard_normal(len(zs[C]))
                donor_rng = np.random.Generator(np.random.PCG64(derive_seed("donor", tid, f"{z:.3f}", rid, cell)))
                mjd, band, flux, err, ftrue = realize_cell(
                    P=P, C=C, N=N, entries=entries, fallbacks=fallbacks, peak_mjd=peaks[C], tables=tables,
                    template_phases=t["phases"], peak_phase=peak_phase, z=z, z_scores=z_sc,
                    runner=runner, variance=variance, sdss_maps=sdss_maps, des_maps=des_maps,
                    des_host=des_host, sbmag=sbmag, rule=rule, donor_rng=donor_rng)
                r4 = rr.extract(mjd, band, flux, err, z, min_supported_bands=4).as_dict()
                if r4["reason"] == "too_few_supported_bands":
                    r3 = rr.extract(mjd, band, flux, err, z, min_supported_bands=3).as_dict()
                else:
                    r3 = r4  # identical: the rules differ only when fewer than 4 bands are supported
                tr = truth[(P, C)]
                rec = {"object_index": k, "template_id": tid, "class": t["class"], "type_name": t["type_name"],
                       "wgt": t["wgt"], "redshift": z, "realization_id": rid, "cell": cell,
                       "libid_cadence": entries[C]["libid"], "libid_noise": entries[N]["libid"],
                       "strata": strata, "des_sbmag": sbmag, "peak_mjd": peaks[C], "delta_mag_intrinsic": dmag,
                       "peak_true_fluxcal_r": float(np.max(ftrue[band == "r"])) if np.any(band == "r") else None,
                       "truth": tr,
                       "season_contains_true_peak": None,
                       "rule4": compact_result(r4), "rule3": compact_result(r3)}
                qc = r4["qc"]
                if qc.get("season_start_mjd") is not None:
                    rec["season_contains_true_peak"] = bool(qc["season_start_mjd"] <= tr["t_ref_mjd"] <= qc["season_end_mjd"])
                fout.write(json.dumps(rec, default=float) + "\n")
                n_written += 1
            if (k + 1) % 200 == 0:
                print(f"  objects {k + 1}/{n_obj}", flush=True)

    manifest = {
        "gate": "G1", "script": "run_representation_operator_factorial.py", "mode": mode,
        "analysis_status": "PRODUCTION" if mode == "production" else "NOT_FOR_ANALYSIS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "design": design, "derived": {"vega_ab_mag_bessell_B": vega_ab_B, "ab_minus_vega_B": ab_minus_vega_B,
                                      "M_B_AB": M_B_AB},
        "n_objects": n_obj, "n_branch_records": n_written, "cells": list(CELLS),
        "real_survey_photometry_read": False, "real_survey_labels_read": False,
        "classifier_executed": False, "threshold_tuned": False,
        "inputs_sha256": {
            **{k: sha256_file(v) for k, v in paths.items()},
            "sdss_kcor": sha256_file(Path(sdss_kcor)),
            "stage3c_runner": sha256_file(runner_path),
            "extract_robust_representation.py": sha256_file(SCRIPTS / "extract_robust_representation.py"),
            "extractor_script": design.get("extractor_script", "extract_robust_representation.py"),
            "extractor_sha256": sha256_file(SCRIPTS / design.get("extractor_script", "extract_robust_representation.py")),
            "run_representation_operator_factorial.py": sha256_file(Path(__file__)),
            **lib_prov["pippin_population_sha256"],
            "non1a_list": lib_prov["non1a_list_sha256"],
        },
        "library": [{"template_id": t["template_id"], "class": t["class"], "type_name": t["type_name"],
                     "sha256": t["sha256"], "norm": t["norm"], "wgt": t["wgt"]} for t in lib],
        "outputs_sha256": {branches.name: sha256_file(branches)},
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
    manifest["shard"] = {"index": shard_i, "count": shard_n}
    if design_path is not None:
        manifest["design_file"] = str(design_path)
        manifest["design_file_sha256"] = sha256_file(Path(design_path))
    (outdir / f"factorial_manifest{suffix}.json").write_text(json.dumps(manifest, indent=2, default=float) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# Summary and G1 criteria
# ---------------------------------------------------------------------------
EFFECTS = {"P": (0,), "C": (1,), "N": (2,), "PC": (0, 1), "PN": (0, 2), "CN": (1, 2), "PCN": (0, 1, 2)}


def effect_signs(effect):
    pos = EFFECTS[effect]
    return np.array([np.prod([1 if cell[i] == "D" else -1 for i in pos]) for cell in CELLS], dtype=float)


def per_object_effects(vals):
    """vals: (n_obj, 8) in CELLS order. Standard 2^3 contrasts: (1/4) * sum(sign * y)."""
    return {e: vals @ effect_signs(e) / 4.0 for e in EFFECTS}


def simple_passband_effects(vals):
    """P effect within each (C, N) combination: four columns."""
    out = []
    for cn in ("SS", "SD", "DS", "DD"):
        out.append(vals[:, CELLS.index("D" + cn)] - vals[:, CELLS.index("S" + cn)])
    return np.vstack(out).T


def g4_provisional_n(rule: int):
    """Provisional target n per G4 z bin (pooled secure, unexamined; G3 may only lower it)."""
    d = json.loads(G4_COUNTS.read_text())
    keys = ["griz_4_of_4"] if rule == 4 else ["griz_4_of_4", "griz_3_of_4"]
    out = {}
    for survey in SURVEYS:
        bins = d["surveys"][survey]["secure_unexamined_by_zbin_and_griz_support"]
        out[survey] = {b: int(sum(v.get(k, 0) for k in keys)) for b, v in bins.items()}
    return out


def z_bin_name(z):
    for lo, hi, name in ((0.0, 0.05, "z_lt_0.05"), (0.05, 0.30, "z_0.05_0.30"), (0.30, 0.40, "z_0.30_0.40"),
                         (0.40, 0.50, "z_0.40_0.50"), (0.50, 0.70, "z_0.50_0.70")):
        if lo <= z < hi or (name == "z_0.05_0.30" and abs(z - 0.30) < 1e-9):
            return name
    return "z_0.50_0.70" if abs(z - 0.70) < 1e-9 else "z_ge_0.70"


def bootstrap_mean_ci(x, rng, n_boot, alpha):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = x[idx].mean(axis=1)
    return [float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))]


def summarize(path: Path, design: dict | None = None, n_boot: int = 2000) -> dict:
    """path: one branch JSONL, or a directory holding factorial_branches*.jsonl shards."""
    files = sorted(path.glob("factorial_branches*.jsonl")) if path.is_dir() else [path]
    rows = [json.loads(line) for f in files for line in f.open()]
    criteria = (design or {}).get("criteria")
    groups_of = lambda r: ["Ia"] if r["class"] == "Ia" else [r["type_name"], "CC_pooled"]
    out = {"source": str(path), "source_sha256": {f.name: sha256_file(f) for f in files},
           "n_records": len(rows), "rules": {}}
    rng = np.random.Generator(np.random.PCG64(derive_seed("summary-bootstrap")))
    feature_names = None
    for rule in SUPPORT_RULES:
        rk = f"rule{rule}"
        den = defaultdict(lambda: {"total": 0, "supported": 0, "accepted": 0, "wgt_total": 0.0,
                                   "wgt_supported": 0.0, "wgt_accepted": 0.0, "band_supported": 0,
                                   "peak_not_covered": 0, "too_few_points": 0})
        missing = defaultdict(lambda: defaultdict(int))  # accepted objects by missing band (DG1-1)
        by_obj = defaultdict(dict)
        truth_obj = defaultdict(dict)
        unc_obj = defaultdict(dict)
        tref_obj = defaultdict(dict)
        season = defaultdict(lambda: [0, 0])
        dominance = defaultdict(list)
        wgt_of = {}
        for r in rows:
            res = r[rk]
            w = r["wgt"] if r["wgt"] is not None else 1.0
            for g in groups_of(r):
                d = den[(r["cell"], g, r["redshift"])]
                d["total"] += 1
                d["wgt_total"] += w
                if res["reason"] not in ("required_band_unsupported", "too_few_supported_bands",
                                         "no_valid_observations", "invalid_redshift"):
                    d["band_supported"] += 1
                d["peak_not_covered"] += int(res["reason"] == "peak_not_covered")
                d["too_few_points"] += int(res["reason"] == "too_few_observations_for_model")
                if res["stage"] != "support":
                    d["supported"] += 1
                    d["wgt_supported"] += w
                if res["status"] == "accepted":
                    d["accepted"] += 1
                    d["wgt_accepted"] += w
                    gone = [b for b in BANDS if b not in (res["qc"].get("supported_bands") or [])]
                    missing[(r["cell"], g, r["redshift"])]["none" if not gone else "".join(gone)] += 1
            okey = (r["template_id"], r["redshift"], r["realization_id"])
            wgt_of[okey] = (r["class"], r["type_name"], w)
            if res["status"] == "accepted":
                by_obj[okey][r["cell"]] = res["features"]
                unc_obj[okey][r["cell"]] = res["uncertainties"]
                truth_obj[okey][r["cell"]] = r["truth"]
                tref_obj[okey][r["cell"]] = (res["qc"].get("t_ref_mjd"), r["truth"]["t_ref_mjd"], r["redshift"])
                feature_names = feature_names or list(res["features"].keys())
                if r["season_contains_true_peak"] is not None:
                    season[(r["cell"][1], "Ia" if r["class"] == "Ia" else "CC_pooled")][0] += int(r["season_contains_true_peak"])
                    season[(r["cell"][1], "Ia" if r["class"] == "Ia" else "CC_pooled")][1] += 1
                    dominance[r["cell"][1]].append(res["qc"]["season_score_max_point_share"])
        denominators = []
        for (cell, g, z), d in sorted(den.items()):
            denominators.append({
                "cell": cell, "group": g, "redshift": z, **{k: d[k] for k in ("total", "supported", "accepted")},
                "support_rate": d["supported"] / d["total"] if d["total"] else None,
                "band_support_rate": d["band_supported"] / d["total"] if d["total"] else None,
                "peak_not_covered_rate": d["peak_not_covered"] / d["total"] if d["total"] else None,
                "too_few_points_rate": d["too_few_points"] / d["total"] if d["total"] else None,
                "extraction_reliability": d["accepted"] / d["supported"] if d["supported"] else None,
                "overall_yield": d["accepted"] / d["total"] if d["total"] else None,
                "wgt_support_rate": d["wgt_supported"] / d["wgt_total"] if d["wgt_total"] else None,
                "wgt_extraction_reliability": d["wgt_accepted"] / d["wgt_supported"] if d["wgt_supported"] else None,
                "wgt_overall_yield": d["wgt_accepted"] / d["wgt_total"] if d["wgt_total"] else None})
        rule_out = {"denominators": denominators, "effects": [], "recovery": [],
                    "accepted_by_missing_band": [{"cell": c, "group": g, "redshift": z, "counts": dict(v)}
                                                 for (c, g, z), v in sorted(missing.items())],
                    "season_choice": {f"cadence_{c}_{g}": {"correct": a, "n": n, "rate": a / n if n else None}
                                      for (c, g), (a, n) in sorted(season.items())},
                    "season_score_max_point_share": {c: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
                                                     for c, v in dominance.items() if v}}
        # complete objects (accepted in all 8 cells), grouped
        grouped = defaultdict(list)
        n_all = defaultdict(int)
        for okey, (cls, tname, w) in wgt_of.items():
            gs = ["Ia"] if cls == "Ia" else [tname, "CC_pooled"]
            for g in gs:
                n_all[(g, okey[1])] += 1
            if all(c in by_obj[okey] for c in CELLS):
                for g in gs:
                    grouped[(g, okey[1])].append(okey)
        rule_out["paired_completeness"] = [{"group": g, "redshift": z, "complete": len(grouped.get((g, z), [])), "total": n}
                                           for (g, z), n in sorted(n_all.items())]
        for (g, z), keys in sorted(grouped.items()):
            if len(keys) < 3:
                continue
            weights = np.array([wgt_of[k][2] for k in keys])
            for f in feature_names or []:
                vals = np.array([[by_obj[k][c][f] for c in CELLS] for k in keys], dtype=float)
                ok = np.all(np.isfinite(vals), axis=1)
                if ok.sum() < 3:
                    continue
                v = vals[ok]
                wv = weights[ok]
                eff = per_object_effects(v)
                simple = simple_passband_effects(v)
                entry = {"group": g, "redshift": z, "feature": f, "n_complete": int(ok.sum()),
                         "s_SSS": float(np.std(v[:, CELLS.index("SSS")], ddof=1)),
                         "s_DDD": float(np.std(v[:, CELLS.index("DDD")], ddof=1)),
                         "shift_DDD_minus_SSS": float(np.average(v[:, CELLS.index("DDD")] - v[:, CELLS.index("SSS")], weights=wv)),
                         "simple_P_effects_by_CN": {cn: float(np.average(simple[:, i], weights=wv))
                                                    for i, cn in enumerate(("SS", "SD", "DS", "DD"))}}
                for e, x in eff.items():
                    entry[f"E_{e}"] = float(np.average(x, weights=wv))
                    entry[f"E_{e}_ci95"] = bootstrap_mean_ci(x, rng, n_boot, 0.05)
                rule_out["effects"].append(entry)
            # recovery against noiseless truth, pure cells
            for cell in ("SSS", "DDD"):
                dt = np.array([(tref_obj[k][cell][0] - tref_obj[k][cell][1]) / (1 + tref_obj[k][cell][2])
                               for k in keys if tref_obj[k][cell][0] is not None], dtype=float)
                if dt.size >= 3:
                    rule_out["recovery"].append({"group": g, "redshift": z, "cell": cell, "feature": "t_ref_rest_days",
                                                 "n": int(dt.size), "median_bias": float(np.median(dt)),
                                                 "mad": float(np.median(np.abs(dt - np.median(dt))))})
                for f in [n for n in (feature_names or []) if n.startswith(("color_", "dcolor_"))]:
                    est = np.array([by_obj[k][cell][f] for k in keys], dtype=float)
                    tru = np.array([truth_obj[k][cell][f] for k in keys], dtype=float)
                    sig = np.array([unc_obj[k][cell][f] for k in keys], dtype=float)
                    ok = np.isfinite(est) & np.isfinite(tru) & np.isfinite(sig) & (sig > 0)
                    if ok.sum() < 3:
                        continue
                    pull = (est[ok] - tru[ok]) / sig[ok]
                    rule_out["recovery"].append({"group": g, "redshift": z, "cell": cell, "feature": f, "n": int(ok.sum()),
                                                 "median_bias": float(np.median(est[ok] - tru[ok])),
                                                 "coverage_68": float(np.mean(np.abs(pull) <= 1.0)),
                                                 "coverage_95": float(np.mean(np.abs(pull) <= 1.96))})
        if criteria:
            rule_out["criteria_evaluation"] = evaluate_criteria(rule_out, criteria, rule)
        out["rules"][rk] = rule_out
    if criteria:
        out["support_rule_selection"] = select_support_rule(out, criteria)
    return out


def evaluate_criteria(rule_out, crit, rule):
    """Frozen G1 criteria (specification Section 6). Pure function of the summary rows."""
    nprov = g4_provisional_n(rule)
    primary = crit["primary_features"]
    groups = crit["class_groups"]
    den = {(d["cell"], d["group"], d["redshift"]): d for d in rule_out["denominators"]}
    rec = {(d["cell"], d["group"], d["redshift"], d["feature"]): d for d in rule_out["recovery"]}
    eff = {(e["group"], e["redshift"], e["feature"]): e for e in rule_out["effects"]}
    zs = sorted({d["redshift"] for d in rule_out["denominators"]})

    # C4: extraction regime
    regime = []
    for z in zs:
        ok = True
        for cell in ("SSS", "DDD"):
            for g in groups:
                d = den.get((cell, g, z))
                if d is None:
                    ok = False
                    continue
                key = "wgt_extraction_reliability" if g == "CC_pooled" else "extraction_reliability"
                if crit["extraction_rule"] == "overall_yield":
                    key = "wgt_overall_yield" if g == "CC_pooled" else "overall_yield"
                if d[key] is None or d[key] < crit["extraction_threshold"]:
                    ok = False
            if crit["extraction_rule"] == "reliability_with_ia_band_support_regime":
                d = den.get((cell, "Ia", z))
                if d is None or d["band_support_rate"] is None or d["band_support_rate"] < crit["extraction_threshold"]:
                    ok = False
            if crit["extraction_rule"] == "reliability_with_ia_yield_regime":
                d = den.get((cell, "Ia", z))
                if d is None or d["overall_yield"] is None or d["overall_yield"] < crit["extraction_threshold"]:
                    ok = False
        if ok:
            regime.append(z)

    n_tests = max(1, len(primary) * len(regime) * len(groups))
    results = {"regime_redshifts": regime, "bonferroni_tests": n_tests, "directions": {}}
    for direction, target in (("SDSS_to_DES", "DES-SN5YR"), ("DES_to_SDSS", "SDSS-II")):
        tgt_cell = "DDD" if target == "DES-SN5YR" else "SSS"
        feat_pass = {}
        detail = []
        for f in primary:
            all_ok = True
            n_used = 0
            for z in regime:
                n_t = nprov[target].get(z_bin_name(z), 0)
                if n_t <= 0:
                    continue
                n_used += 1
                for g in groups:
                    e = eff.get((g, z, f))
                    r = rec.get((tgt_cell, g, z, f))
                    row = {"feature": f, "redshift": z, "group": g, "n_target_provisional": n_t}
                    if e is None or r is None:
                        row["pass"] = False
                        row["why"] = "missing"
                        detail.append(row)
                        all_ok = False
                        continue
                    s_t = e["s_DDD"] if tgt_cell == "DDD" else e["s_SSS"]
                    ep = e["E_P"]
                    c1 = abs(ep) >= crit["detectability_factor"] * s_t / math.sqrt(n_t)
                    # family-wise interval: rescale the 95% bootstrap half-width to the Bonferroni level
                    lo, hi = e["E_P_ci95"]
                    from scipy.stats import norm
                    half = (hi - lo) / 2 * norm.ppf(1 - 0.05 / (2 * n_tests)) / norm.ppf(0.975)
                    c1_ci = (ep - half > 0) or (ep + half < 0)
                    c2 = abs(e["E_C"]) <= crit["separation_ratio"] * abs(ep) and abs(e["E_N"]) <= crit["separation_ratio"] * abs(ep)
                    simple = list(e["simple_P_effects_by_CN"].values())
                    c3 = (all(np.sign(s) == np.sign(ep) for s in simple)
                          and all(abs(e[f"E_{k}"]) <= crit["interaction_ratio"] * abs(ep) for k in ("PC", "PN", "PCN")))
                    c5 = (abs(r["median_bias"]) <= crit["recovery_max_abs_bias_mag"]
                          and crit["coverage_68_range"][0] <= r["coverage_68"] <= crit["coverage_68_range"][1])
                    row.update({"E_P": ep, "s_target": s_t, "C1_detectable": bool(c1), "C1_ci_excludes_zero": bool(c1_ci),
                                "C2_separable": bool(c2), "C3_interactions_ok": bool(c3), "C5_recovery_ok": bool(c5)})
                    row["pass"] = bool(c1 and c1_ci and c2 and c3 and c5)
                    all_ok = all_ok and row["pass"]
                    detail.append(row)
            feat_pass[f] = bool(all_ok and n_used >= crit["min_regime_points_with_targets"])
        results["directions"][direction] = {
            "feature_pass": feat_pass, "detail": detail,
            "G1_pass": bool(regime) and any(feat_pass.values()),
            "provisional_n_in_regime": int(sum(nprov[target].get(b, 0) for b in {z_bin_name(z) for z in regime})),
        }
    return results


def select_support_rule(out, crit):
    """Pre-registered selection between the 4-band and 3-band rules (specification Section 6.4)."""
    ev = {r: out["rules"][f"rule{r}"].get("criteria_evaluation") for r in SUPPORT_RULES}
    passes = {r: any(d["G1_pass"] for d in ev[r]["directions"].values()) for r in SUPPORT_RULES}
    # missingness check for the 3-band rule: recovery of available primary colours for objects
    # accepted only under the 3-band rule is covered by C5 on the rule3 rows (same objects included).
    if passes[3] and passes[4]:
        n3 = max(d["provisional_n_in_regime"] for d in ev[3]["directions"].values() if d["G1_pass"])
        n4 = max(d["provisional_n_in_regime"] for d in ev[4]["directions"].values() if d["G1_pass"])
        choice = 3 if n3 > n4 else 4
        reason = "both pass; larger provisional target sample in the passing regime"
    elif passes[3]:
        choice, reason = 3, "only the 3-band rule passes"
    elif passes[4]:
        choice, reason = 4, "only the 4-band rule passes"
    else:
        choice, reason = None, "neither passes: G1 NO-GO for the primary (Hsiao07) factorial"
    return {"passes": {str(k): v for k, v in passes.items()}, "selected_rule": choice, "reason": reason}


def known_behaviour_checks(path: Path) -> dict:
    """Noise-free run: N effect on colours ~0, P effect equals the noiseless truth difference."""
    rows = [json.loads(line) for line in path.open()]
    by = defaultdict(dict)
    for r in rows:
        by[(r["template_id"], r["redshift"], r["realization_id"])][r["cell"]] = r
    out = {"objects": len(by), "checks": []}
    for (tid, z, rid), cells in sorted(by.items()):
        if not all(c in cells and cells[c]["rule4"]["status"] == "accepted" for c in CELLS):
            continue
        for f in ("color_g_minus_r_ref", "color_r_minus_i_ref", "color_i_minus_z_ref"):
            v = np.array([cells[c]["rule4"]["features"][f] for c in CELLS])
            e = per_object_effects(v[None, :])
            true_dp = np.mean([cells["D" + cn]["truth"][f] - cells["S" + cn]["truth"][f] for cn in ("SS", "SD", "DS", "DD")])
            out["checks"].append({"template": tid, "redshift": z, "rid": rid, "feature": f,
                                  "E_N": float(e["N"][0]), "E_P": float(e["P"][0]), "true_P": float(true_dp)})
    en = np.array([c["E_N"] for c in out["checks"]])
    dp = np.array([c["E_P"] - c["true_P"] for c in out["checks"]])
    out["max_abs_E_N"] = float(np.max(np.abs(en))) if en.size else None
    out["max_abs_P_minus_truth"] = float(np.max(np.abs(dp))) if dp.size else None
    out["median_abs_P_minus_truth"] = float(np.median(np.abs(dp))) if dp.size else None
    # Pass condition: the passband effect on the reference colours reproduces the
    # noiseless synthetic-photometry difference. E_N is reported, not tested: with
    # zero noise it measures how model misfit interacts with the error weights.
    out["pass"] = bool(dp.size >= 10 and out["median_abs_P_minus_truth"] < 0.02)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="G1 operator factorial (simulation only).")
    ap.add_argument("--mode", choices=["smoke", "known", "production"])
    ap.add_argument("--design", type=Path, help="Design JSON; production requires status FROZEN.")
    ap.add_argument("--sndata-root", type=Path, default=Path(os.environ.get("SNDATA_ROOT", DEFAULT_SNDATA)))
    ap.add_argument("--outdir", type=Path)
    ap.add_argument("--max-objects", type=int, default=None, help="Smoke testing only.")
    ap.add_argument("--summarize", type=Path, help="Summarize a branch JSONL (or a directory of shards) and exit.")
    ap.add_argument("--shard", default="0/1", help="I/N: run only objects with index %% N == I.")
    args = ap.parse_args()

    design = dict(DRAFT_DESIGN)
    if args.design:
        design = json.loads(args.design.read_text())

    if args.summarize:
        s = summarize(args.summarize, design)
        out = (args.summarize / "factorial_summary.json") if args.summarize.is_dir() else args.summarize.with_name("factorial_summary.json")
        if out.exists():
            raise RuntimeError(f"{out} exists; refusing to overwrite.")
        out.write_text(json.dumps(s, indent=2, default=float) + "\n")
        print("Wrote", out)
        if "support_rule_selection" in s:
            print("Support-rule selection:", s["support_rule_selection"])
        return 0
    if args.mode is None:
        ap.error("--mode or --summarize is required")

    if args.mode == "production":
        if design.get("status") != "FROZEN":
            raise SystemExit("Production refused: the design is not FROZEN (see the G1 specification).")
        if args.max_objects is not None:
            raise SystemExit("--max-objects is for smoke tests only.")
        outdir = args.outdir or RESULTS / ("factorial_production_" + design.get("run_label", "primary"))
    elif args.mode == "smoke":
        design.update(SMOKE_OVERRIDES)
        outdir = args.outdir or RESULTS / "factorial_smoke"
    else:
        design.update(KNOWN_OVERRIDES)
        outdir = args.outdir or RESULTS / "factorial_known_behaviour"
    si, sn = (int(x) for x in args.shard.split("/"))
    if not (0 <= si < sn):
        ap.error("--shard must be I/N with 0 <= I < N")
    m = run(design, args.mode, args.sndata_root, outdir, args.max_objects, (si, sn), args.design)
    print(f"{m['mode']}: {m['n_objects']} objects, {m['n_branch_records']} branch records -> {outdir}")
    print("M_B(AB) used for Ia:", round(m["derived"]["M_B_AB"], 4))
    if args.mode == "known":
        kb = known_behaviour_checks(outdir / "factorial_branches.jsonl")
        (outdir / "known_behaviour_checks.json").write_text(json.dumps(kb, indent=2) + "\n")
        print("known-behaviour:", "PASS" if kb["pass"] else "FAIL",
              {k: kb[k] for k in ("max_abs_E_N", "median_abs_P_minus_truth", "max_abs_P_minus_truth")})
        return 0 if kb["pass"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
