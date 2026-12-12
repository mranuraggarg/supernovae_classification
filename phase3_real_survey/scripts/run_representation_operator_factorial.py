#!/usr/bin/env python3
"""
Gate G1: 2x2x2 operator factorial for the robust representation (DRAFT).

Specification: phase3_real_survey/preregistration/robust_representation_specification.md
(v0.1.0 draft), Sections 4-5. SIMULATION ONLY: no real-survey photometry,
no HEAD table and no label of any real object is read. No classifier runs.

For each simulated object (template, redshift, realization) the same
intrinsic signal is observed through eight operators, one per cell of

    P (passbands)        in {SDSS-II, DES-SN5YR}
    C (cadence, window)  in {SDSS-II, DES-SN5YR}
    N (depth, noise)     in {SDSS-II, DES-SN5YR}

and passed through extract_robust_representation.extract(). The pure cells
(P=C=N) are the two real operators; the mixed cells isolate one component.

Operator components reuse the frozen Stage 3C/3D machinery unchanged:
SIMLIB parsing, peak-anchor rule, LIBID pools, SNANA baseline variance,
SDSS FLUXERR maps, DES FLUXERRMODEL_SIM maps, DES host-photon fixture, and the
pinned SDSS and DECam responses. New here, and open for decision (see the
specification): physical amplitudes, the class-mixed library, the
condition-donor rule that separates noise from cadence, and common random
numbers across cells.

Modes
-----
--mode smoke       tiny design, plumbing check only, output flagged
                   NOT_FOR_ANALYSIS; allowed with a DRAFT design.
--mode production  refuses to run unless --design points to a design JSON
                   whose "status" is "FROZEN".
--summarize FILE   factorial main effects and extraction success from a
                   branch JSONL written by this script.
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

NAMESPACE = "phase3-g1-factorial-v0"
SURVEYS = ("SDSS-II", "DES-SN5YR")
SHORT = {"SDSS-II": "S", "DES-SN5YR": "D"}
BANDS = ("g", "r", "i", "z")
C_ANGSTROM_PER_S = 2.99792458e18
AB_FNU = 3631.0e-23  # erg s^-1 cm^-2 Hz^-1

# Stage 3C eligible-pool hashes (run_stage3c_production_monte_carlo.py);
# reproduced here to prove the same frozen pools are used.
STAGE3C_POOL_SHA256 = {
    ("SDSS-II", "82N"): "8039aaf6f2c0618be14072b13a9d3d6ef946efd3797c6ec587d122c09b12c5d0",
    ("SDSS-II", "82S"): "bf701210223499194b75656fa504b76cad38f99e64779992a87f5340422a44dc",
    ("DES-SN5YR", "SHALLOW"): "b6338c2bc076e5c357cdd772274c65f08fed5babd201191bd2f3c564dab9c855",
    ("DES-SN5YR", "DEEP"): "15caef11db419d496ec8e8a457d4a4ee170ac696c2584feca8b1b420b0e016d7",
}

# ---------------------------------------------------------------------------
# Proposed design (status DRAFT). Every entry is an open decision in the
# specification; production requires a FROZEN copy passed with --design.
# ---------------------------------------------------------------------------
DRAFT_DESIGN = {
    "status": "DRAFT",
    "spec_version": "0.1.0-draft",
    "redshift_grid": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70],  # DG1-2
    "realizations_per_template_redshift": {"Ia": 400, "CC": 20},                          # DG1-12
    "ia_model": {"name": "Hsiao07", "M_B_AB": -19.3, "sigma_M": 0.15},                  # DG1-7, DG1-8
    "cc_model": {"library": "NON1ASED.V19_CC_noHostXT",
                 "population": ["sim_ii_v19_li11revised_nodust.input",
                                "sim_ibc_v19_li11revised_nodust.input"]},                 # DG1-7, DG1-8
    "cosmology": {"H0": 70.0, "Om0": 0.3},                                               # DG1-8
    "des_sbmag_values": [22.5, 24.5, 26.5],                                              # DG1-10
    "condition_donor_rule": "same_band_cyclic",                                          # DG1-9
    "common_random_numbers": True,                                                       # DG1-9
}

SMOKE_DESIGN_OVERRIDES = {
    "redshift_grid": [0.10, 0.40],
    "realizations_per_template_redshift": {"Ia": 3, "CC": 1},
    "cc_template_limit_per_type": 1,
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


def build_library(design, sndata: Path, passband, smoke: bool):
    lib = []
    hsiao_path = passband.locate_frozen_artifact("hsiao")
    phases, spectra = read_snana_sed(hsiao_path)
    lib.append({"template_id": "Ia_Hsiao07", "class": "Ia", "type_name": "Ia",
                "phases": phases, "spectra": spectra, "path": str(hsiao_path),
                "sha256": sha256_file(hsiao_path), "norm": "M_B",
                "M_B_AB": design["ia_model"]["M_B_AB"], "sigma_M": design["ia_model"]["sigma_M"],
                "wgt": None})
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


def rest_peak(template, bessell_b):
    w_b, t_b = bessell_b
    vals = np.array([fluxcal_from_spectrum(w, f, w_b, t_b, 0.0, 1.0) for w, f in template["spectra"]])
    k = int(np.argmax(vals))
    return float(template["phases"][k]), float(vals[k])


def phase_tables(template, z, responses, dimming):
    out = {}
    for survey, bands in responses.items():
        for b, (rw, rt) in bands.items():
            out[(survey, b)] = np.array([fluxcal_from_spectrum(w, f, rw, rt, z, dimming)
                                         for w, f in template["spectra"]])
    return out


# ---------------------------------------------------------------------------
# One factorial cell
# ---------------------------------------------------------------------------
def donor_conditions(cadence_entry, donor_entry, rule, fallback_entries=()):
    """
    Map each cadence epoch to an observing-condition record of the donor entry.

    Rule "same_band_cyclic": the k-th epoch of band b in the cadence entry
    takes the conditions of the (k mod n_b)-th band-b epoch of the donor
    entry. If the donor entry has no band-b epoch, the next entry of the
    donor survey's deterministic LIBID sequence that has one is used
    (fallback_entries, in sequence order). Returns the conditions and the
    donor LIBID used for each epoch.
    """
    if donor_entry is cadence_entry:
        obs = [o for o in cadence_entry["obs"] if o["band"] in BANDS]
        return obs, [cadence_entry] * len(obs)
    if rule != "same_band_cyclic":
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
        out.append(epochs[counters[b] % len(epochs)])
        owners.append(entry)
        counters[b] += 1
    return out, owners


def realize_cell(*, P, C, N, entries, fallbacks, peak_mjd, tables, template_phases, peak_phase, z,
                 z_scores, runner, variance, sdss_maps, des_maps, des_host, sbmag, rule):
    cad = entries[C]
    obs = [o for o in cad["obs"] if o["band"] in BANDS]
    conds, owners = donor_conditions(cad, entries[N], rule, fallbacks[N] if N != C else ())
    mjd = np.array([o["mjd"] for o in obs])
    band = np.array([o["band"] for o in obs])
    flux_true = np.zeros(mjd.size)
    for b in BANDS:
        m = band == b
        ph = (mjd[m] - peak_mjd) / (1.0 + z) + peak_phase
        vals = np.interp(ph, template_phases, tables[(P, b)], left=0.0, right=0.0)
        flux_true[m] = vals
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


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------
def run(design, mode, sndata: Path, outdir: Path, max_objects=None):
    os.chdir(REPO)  # the frozen Stage 3C runner resolves its modules relative to the repo root
    runner_path = SCRIPTS / "run_stage3c_production_monte_carlo.py"
    runner = load_module("stage3c_runner", runner_path)
    variance = runner.variance
    sampling = runner.sampling
    uncertainty = runner.uncertainty
    passband = runner.passband
    rr = load_module("robust_representation", SCRIPTS / "extract_robust_representation.py")

    from astropy.cosmology import FlatLambdaCDM
    cosmo = FlatLambdaCDM(H0=design["cosmology"]["H0"], Om0=design["cosmology"]["Om0"])

    paths = {
        "sdss_simlib": sndata / "simlib/SDSS/SDSS_3year.SIMLIB",
        "des_simlib": sndata / "simlib/DES/DES-SN5YR_DES.SIMLIB",
        "sdss_fluxerr": sndata / "simlib/SDSS/SDSS_fluxErrModel.DAT",
        "des_fluxerr": sndata / "simlib/DES/DES-SN5YR_DES_FLUXERRMODEL_SIM.DAT",
        "bessell_b": sndata / "filters/Bessell90/Bessell90_K09/B.dat",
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
    des_host = runner.load_des_host_galmag_grid()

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

    lib, lib_prov = build_library(design, sndata, passband, smoke=(mode == "smoke"))

    # Object list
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
    branches = outdir / "factorial_branches.jsonl"
    if branches.exists():
        raise RuntimeError(f"{branches} exists; refusing to overwrite. Move it or choose another --outdir.")
    cache = {}
    cells = [(P, C, N) for P in SURVEYS for C in SURVEYS for N in SURVEYS]
    n_written = 0
    with branches.open("w") as fout:
        for k, (tid, z, rid) in enumerate(objects):
            t = by_id[tid]
            if (tid, "peak") not in cache:
                cache[(tid, "peak")] = rest_peak(t, bessell_b)
            peak_phase, peak_b_10pc = cache[(tid, "peak")]
            dl_pc = cosmo.luminosity_distance(z).to("pc").value
            dist = (10.0 / dl_pc) ** 2
            rng_int = np.random.Generator(np.random.PCG64(derive_seed("intrinsic", tid, f"{z:.3f}", rid)))
            dmag = rng_int.normal(0.0, t["sigma_M"])
            if t["norm"] == "M_B":
                m_b_native = -2.5 * math.log10(peak_b_10pc) + 27.5
                amp_mag = (t["M_B_AB"] + dmag) - m_b_native
            else:
                amp_mag = t["magoff"] + dmag
            dimming = dist * 10 ** (-0.4 * amp_mag)
            key = (tid, f"{z:.3f}")
            if key not in cache:
                cache.clear() if len(cache) > 400 else None
                cache[(tid, "peak")] = (peak_phase, peak_b_10pc)
                cache[key] = phase_tables(t, z, responses, 1.0)
            tables = {kk: v * dimming for kk, v in cache[key].items()}

            strata = {"SDSS-II": ("82N", "82S")[rid % 2], "DES-SN5YR": ("SHALLOW", "DEEP")[(rid // 2) % 2]}
            entries = {s: simlibs[s][int(sequences[(s, strata[s])][k])] for s in SURVEYS}
            fallbacks = {s: [simlibs[s][int(x)] for x in sequences[(s, strata[s])][k + 1:k + 21]]
                         for s in SURVEYS}
            q = float(np.random.Generator(np.random.PCG64(derive_seed("peak_anchor", tid, f"{z:.3f}", rid))).random())
            peaks = {s: runner.map_peak_anchor_quantile(entries[s], q)[0] for s in SURVEYS}
            sbvals = design["des_sbmag_values"]
            sbmag = float(sbvals[derive_seed("sbmag", tid, f"{z:.3f}", rid) % len(sbvals)])
            zs = {}
            for C in SURVEYS:
                n_ep = sum(1 for o in entries[C]["obs"] if o["band"] in BANDS)
                if design["common_random_numbers"]:
                    zs[C] = np.random.Generator(np.random.PCG64(
                        derive_seed("noise", tid, f"{z:.3f}", rid, f"cadence={C}"))).standard_normal(n_ep)
            for P, C, N in cells:
                if not design["common_random_numbers"]:
                    n_ep = sum(1 for o in entries[C]["obs"] if o["band"] in BANDS)
                    zs[C] = np.random.Generator(np.random.PCG64(
                        derive_seed("noise", tid, f"{z:.3f}", rid, f"cell={P}{C}{N}"))).standard_normal(n_ep)
                mjd, band, flux, err, ftrue = realize_cell(
                    P=P, C=C, N=N, entries=entries, fallbacks=fallbacks, peak_mjd=peaks[C], tables=tables,
                    template_phases=t["phases"], peak_phase=peak_phase, z=z, z_scores=zs[C],
                    runner=runner, variance=variance, sdss_maps=sdss_maps, des_maps=des_maps,
                    des_host=des_host, sbmag=sbmag, rule=design["condition_donor_rule"])
                res = rr.extract(mjd, band, flux, err, z).as_dict()
                rec = {"object_index": k, "template_id": tid, "class": t["class"], "type_name": t["type_name"],
                       "redshift": z, "realization_id": rid, "cell": SHORT[P] + SHORT[C] + SHORT[N],
                       "P": P, "C": C, "N": N, "libid_cadence": entries[C]["libid"],
                       "libid_noise": entries[N]["libid"], "strata": strata, "des_sbmag": sbmag,
                       "peak_mjd": peaks[C], "delta_mag_intrinsic": dmag,
                       "peak_true_fluxcal_r": float(np.max(ftrue[band == "r"])) if np.any(band == "r") else None,
                       "status": res["status"], "reason": res["reason"],
                       "features": res["features"], "uncertainties": res["uncertainties"],
                       "qc": {kk: res["qc"].get(kk) for kk in ("n_obs_fit", "supported_bands", "chi2_per_dof",
                                                                "season_index", "late_epoch_bracketed")}}
                fout.write(json.dumps(rec, default=float) + "\n")
                n_written += 1
            if (k + 1) % 50 == 0:
                print(f"  objects {k + 1}/{n_obj}", flush=True)

    manifest = {
        "gate": "G1",
        "script": "run_representation_operator_factorial.py",
        "mode": mode,
        "analysis_status": "NOT_FOR_ANALYSIS" if mode == "smoke" else "PRODUCTION",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "design": design,
        "n_objects": n_obj,
        "n_branch_records": n_written,
        "cells": ["".join(SHORT[x] for x in c) for c in cells],
        "real_survey_photometry_read": False,
        "real_survey_labels_read": False,
        "classifier_executed": False,
        "threshold_tuned": False,
        "inputs_sha256": {
            **{k: sha256_file(v) for k, v in paths.items()},
            "sdss_kcor": sha256_file(Path(sdss_kcor)),
            "stage3c_runner": sha256_file(runner_path),
            "extract_robust_representation.py": sha256_file(SCRIPTS / "extract_robust_representation.py"),
            "run_representation_operator_factorial.py": sha256_file(Path(__file__)),
            **lib_prov["pippin_population_sha256"],
            "non1a_list": lib_prov["non1a_list_sha256"],
        },
        "library": [{"template_id": t["template_id"], "class": t["class"], "type_name": t["type_name"],
                     "sha256": t["sha256"], "norm": t["norm"], "wgt": t["wgt"]} for t in lib],
        "outputs_sha256": {"factorial_branches.jsonl": sha256_file(branches)},
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (outdir / "factorial_manifest.json").write_text(json.dumps(manifest, indent=2, default=float) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# Summary: factorial main effects and extraction success
# ---------------------------------------------------------------------------
def summarize(path: Path, n_boot: int = 1000) -> dict:
    rows = [json.loads(line) for line in path.open()]
    rr_features = None
    by_obj = defaultdict(dict)
    success = defaultdict(lambda: [0, 0])
    for r in rows:
        group = "Ia" if r["class"] == "Ia" else r["type_name"]
        success[(r["cell"], group, r["redshift"])][1] += 1
        if r["status"] == "accepted":
            success[(r["cell"], group, r["redshift"])][0] += 1
            by_obj[(r["template_id"], r["redshift"], r["realization_id"], group)][r["cell"]] = r["features"]
            rr_features = rr_features or list(r["features"].keys())
    out = {"source": str(path), "source_sha256": sha256_file(path),
           "extraction_success": [{"cell": c, "group": g, "redshift": z, "accepted": a, "total": n}
                                  for (c, g, z), (a, n) in sorted(success.items())],
           "main_effects": []}
    if rr_features is None:
        return out
    cells = [a + b + c for a in "SD" for b in "SD" for c in "SD"]
    factor_pos = {"P": 0, "C": 1, "N": 2}
    grouped = defaultdict(list)
    for (tid, z, rid, g), cd in by_obj.items():
        if all(c in cd for c in cells):
            grouped[(g, z)].append(cd)
    rng = np.random.Generator(np.random.PCG64(derive_seed("summary-bootstrap")))
    for (g, z), objs in sorted(grouped.items()):
        for f in rr_features:
            vals = np.array([[o[c][f] for c in cells] for o in objs], dtype=float)
            ok = np.all(np.isfinite(vals), axis=1)
            vals = vals[ok]
            if vals.shape[0] < 2:
                continue
            entry = {"group": g, "redshift": z, "feature": f, "n_objects_complete": int(vals.shape[0]),
                     "sd_between_objects_DDD": float(np.std(vals[:, cells.index("DDD")], ddof=1)),
                     "total_shift_DDD_minus_SSS_mean": float(np.mean(vals[:, cells.index("DDD")] - vals[:, cells.index("SSS")]))}
            for fac, pos in factor_pos.items():
                hi = [i for i, c in enumerate(cells) if c[pos] == "D"]
                lo = [i for i, c in enumerate(cells) if c[pos] == "S"]
                # pair each D cell with the S cell that differs only in this factor
                diffs = []
                for i in hi:
                    partner = cells.index(cells[i][:pos] + "S" + cells[i][pos + 1:])
                    diffs.append(vals[:, i] - vals[:, partner])
                eff = np.mean(np.vstack(diffs), axis=0)  # per-object main effect
                boot = [np.mean(eff[rng.integers(0, eff.size, eff.size)]) for _ in range(n_boot)]
                entry[f"effect_{fac}_mean"] = float(np.mean(eff))
                entry[f"effect_{fac}_sd"] = float(np.std(eff, ddof=1))
                entry[f"effect_{fac}_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                del lo
            entry["ratio_abs_C_over_P"] = abs(entry["effect_C_mean"]) / abs(entry["effect_P_mean"]) if entry["effect_P_mean"] else None
            entry["ratio_abs_N_over_P"] = abs(entry["effect_N_mean"]) / abs(entry["effect_P_mean"]) if entry["effect_P_mean"] else None
            out["main_effects"].append(entry)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="G1 operator factorial (draft; simulation only).")
    ap.add_argument("--mode", choices=["smoke", "production"])
    ap.add_argument("--design", type=Path, help="Design JSON; production requires status FROZEN.")
    ap.add_argument("--sndata-root", type=Path, default=Path(os.environ.get("SNDATA_ROOT", DEFAULT_SNDATA)))
    ap.add_argument("--outdir", type=Path)
    ap.add_argument("--max-objects", type=int, default=None, help="Smoke testing only.")
    ap.add_argument("--summarize", type=Path, help="Summarize a factorial_branches.jsonl and exit.")
    args = ap.parse_args()

    if args.summarize:
        s = summarize(args.summarize)
        out = args.summarize.with_name("factorial_summary.json")
        if out.exists():
            raise RuntimeError(f"{out} exists; refusing to overwrite.")
        out.write_text(json.dumps(s, indent=2) + "\n")
        print("Wrote", out, "with", len(s["main_effects"]), "effect rows")
        return 0
    if args.mode is None:
        ap.error("--mode or --summarize is required")

    design = dict(DRAFT_DESIGN)
    if args.design:
        design = json.loads(args.design.read_text())
    if args.mode == "production":
        if design.get("status") != "FROZEN":
            raise SystemExit("Production refused: the design is not FROZEN (see the G1 specification).")
        if args.max_objects is not None:
            raise SystemExit("--max-objects is for smoke tests only.")
        outdir = args.outdir or RESULTS / "factorial_production"
    else:
        design.update(SMOKE_DESIGN_OVERRIDES)
        outdir = args.outdir or RESULTS / "factorial_smoke"
    m = run(design, args.mode, args.sndata_root, outdir, args.max_objects)
    print(f"{m['mode']}: {m['n_objects']} objects, {m['n_branch_records']} branch records -> {outdir}")
    print("analysis_status:", m["analysis_status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
