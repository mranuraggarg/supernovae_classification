#!/usr/bin/env python3
"""
Gate G4: availability count for an untouched confirmation sample.

Label discipline (recorded in the audit JSON):
- The ONLY label field read is SNTYPE in each survey HEAD table.
- Each SNTYPE value is converted immediately to one boolean: membership in
  the frozen secure code set (Ia codes and CC codes pooled). The class
  (Ia or CC) and the subtype are never derived, stored, counted or printed.
- From earlier result tables only the object_id column is kept.
- No classifier, feature extractor or model is executed.

Counts are reported by eligibility, redshift bin and griz support only.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import astropy

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "phase3_real_survey" / "scripts"))

import validate_primary_cohort as vpc  # noqa: E402  (frozen cohort rules)

OUTDIR = REPO / "phase3_real_survey" / "results" / "confirmation_sample_availability"
JSON_OUT = OUTDIR / "g4_availability_counts.json"
AUDIT_OUT = OUTDIR / "g4_availability_audit.json"

RAW = REPO / "phase3_real_survey" / "data" / "raw"
SURVEYS = {
    "SDSS-II": {
        "head": RAW / "sdss/SDSS_allCandidates+BOSS/SDSS_allCandidates+BOSS/SDSS_allCandidates+BOSS_HEAD.FITS",
        "phot": RAW / "sdss/SDSS_allCandidates+BOSS/SDSS_allCandidates+BOSS/SDSS_allCandidates+BOSS_PHOT.FITS",
        "secure_codes": frozenset(vpc.SDSS_SECURE_TYPES.keys()),
        "cohort_predictions": REPO / "phase3_real_survey/results/historical_tier1_sdss/stage9d/individual_predictions.csv",
        "cohort_size": 366,
    },
    "DES-SN5YR": {
        "head": RAW / "des/DES-SN5YR-1.2/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_HEAD.FITS.gz",
        "phot": RAW / "des/DES-SN5YR-1.2/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_PHOT.FITS.gz",
        "secure_codes": frozenset(vpc.DES_SECURE_TYPES.keys()),
        "cohort_predictions": REPO / "phase3_real_survey/results/historical_tier1_des/stage8c/individual_predictions.csv",
        "cohort_size": 185,
    },
}

Z_BINS = ["z_lt_0.05", "z_0.05_0.30", "z_0.30_0.40", "z_0.40_0.50", "z_0.50_0.70", "z_ge_0.70"]

LABEL_FIELD_LOG: list[dict] = []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_id(value) -> str:
    s = vpc.decode(value)
    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def z_bin(z):
    if z is None:
        return "no_redshift"
    if z < vpc.Z_MIN:
        return "z_lt_0.05"
    if z <= vpc.Z_MAX:
        return "z_0.05_0.30"
    if z <= 0.40:
        return "z_0.30_0.40"
    if z <= 0.50:
        return "z_0.40_0.50"
    if z <= 0.70:
        return "z_0.50_0.70"
    return "z_ge_0.70"


def is_secure(code_value, secure_codes: frozenset) -> bool:
    """Collapse one SNTYPE value straight to the secure-eligibility flag."""
    try:
        code = int(float(vpc.decode(code_value)))
    except Exception:
        return False
    return code in secure_codes


def examined_ids() -> tuple[set[str], dict[str, int]]:
    """Union of object_id over every per-object CSV under results/ (object_id column only)."""
    ids: set[str] = set()
    per_file: dict[str, int] = {}
    for path in sorted((REPO / "phase3_real_survey" / "results").rglob("*.csv")):
        if OUTDIR in path.parents:
            continue
        header = pd.read_csv(path, nrows=0).columns
        if "object_id" not in header:
            continue
        col = pd.read_csv(path, usecols=["object_id"], dtype=str)["object_id"]
        file_ids = {norm_id(v) for v in col.dropna()}
        per_file[str(path.relative_to(REPO))] = len(file_ids)
        ids |= file_ids
    return ids, per_file


def band_support(rows, mjdcol, fluxcol, errcol, bandcol, ignored: set[int]) -> int:
    """Number of literal lowercase griz bands with >=1 S/N>=3 active epoch (frozen rule)."""
    mjd = np.asarray(rows[mjdcol], dtype=float)
    flux = np.asarray(rows[fluxcol], dtype=float)
    ferr = np.asarray(rows[errcol], dtype=float)
    bands = np.asarray([vpc.decode(v) for v in rows[bandcol]], dtype=object)
    keep = np.ones(len(rows), dtype=bool)
    for i in ignored:
        keep[i] = False
    ok = keep & np.isfinite(mjd) & np.isfinite(flux) & np.isfinite(ferr) & (ferr > 0)
    flux, ferr, bands = flux[ok], ferr[ok], bands[ok]
    active = (flux > 0) & (ferr > 0) & (flux / ferr >= vpc.SNR_THRESHOLD)
    return sum(bool(np.any(active & (bands == b))) for b in "griz")


def audit_survey(survey: str, cfg: dict, examined: set[str]) -> dict:
    hh, hdu_h = vpc.first_table(cfg["head"])
    ph, hdu_p = vpc.first_table(cfg["phot"])
    try:
        head, phot = hdu_h.data, hdu_p.data
        hcols = list(hdu_h.columns.names)
        pcols = list(hdu_p.columns.names)
        idcol = vpc.resolve(hcols, ["SNID", "CID"])
        typecol = vpc.resolve(hcols, ["SNTYPE", "TYPE"])
        fakecol = vpc.resolve(hcols, ["FAKE"])
        pmincol = vpc.resolve(hcols, ["PTROBS_MIN"])
        pmaxcol = vpc.resolve(hcols, ["PTROBS_MAX"])
        mjdcol = vpc.resolve(pcols, ["MJD"])
        bandcol = vpc.resolve(pcols, ["FLT", "BAND", "FILTER"])
        fluxcol = vpc.resolve(pcols, ["FLUXCAL"])
        errcol = vpc.resolve(pcols, ["FLUXCALERR", "FLUXCAL_ERR"])

        LABEL_FIELD_LOG.append({
            "survey": survey,
            "file": str(cfg["head"].relative_to(REPO)),
            "column": typecol,
            "use": "boolean membership in frozen secure code set (Ia and CC codes pooled); class never derived",
            "secure_code_set_size": len(cfg["secure_codes"]),
            "read_at_utc": datetime.now(timezone.utc).isoformat(),
        })

        ignore_map = {}
        if survey == "SDSS-II":
            ignore_map, _ = vpc.build_ignore_map(head, hcols, phot, pcols)

        cohort_ids = {
            norm_id(v)
            for v in pd.read_csv(cfg["cohort_predictions"], usecols=["object_id"], dtype=str)["object_id"]
        }

        counts = Counter()
        grid = {}  # z_bin -> Counter of n_bands_supported for secure & unexamined
        reconstructed: set[str] = set()
        untouched_secure: list[str] = []
        head_ids: set[str] = set()

        for hrow in head:
            counts["head_total"] += 1
            cid_raw = vpc.decode(hrow[idcol])
            cid = norm_id(hrow[idcol])
            head_ids.add(cid)
            if fakecol is not None and int(hrow[fakecol]) != 0:
                counts["fake_flag_nonzero"] += 1
            secure = is_secure(hrow[typecol], cfg["secure_codes"])
            if not secure:
                counts["not_secure_eligible"] += 1
                continue
            counts["secure_eligible"] += 1

            z, _ = vpc.get_redshift(hrow, hcols)
            zb = z_bin(z)

            pmin, pmax = int(hrow[pmincol]), int(hrow[pmaxcol])
            if pmin < 1 or pmax < pmin or pmax > len(phot):
                nb = -1
                counts["secure_invalid_pointer"] += 1
            else:
                nb = band_support(
                    phot[pmin - 1:pmax], mjdcol, fluxcol, errcol, bandcol,
                    ignore_map.get(cid_raw, set()),
                )

            if zb == "z_0.05_0.30" and nb == 4:
                reconstructed.add(cid)

            if cid in examined:
                counts["secure_examined"] += 1
                continue
            counts["secure_unexamined"] += 1
            untouched_secure.append(cid)
            grid.setdefault(zb, Counter())[
                "griz_4_of_4" if nb == 4 else "griz_3_of_4" if nb == 3 else
                "griz_le_2_of_4" if nb >= 0 else "invalid_pointer"
            ] += 1

        examined_in_survey = examined & head_ids
        integrity = {
            "reconstructed_primary_cohort_size": len(reconstructed),
            "expected_primary_cohort_size": cfg["cohort_size"],
            "reconstructed_equals_prediction_table_ids": reconstructed == cohort_ids,
            "examined_ids_matching_this_survey": len(examined_in_survey),
            "examined_ids_beyond_primary_cohort": len(examined_in_survey - cohort_ids),
        }
        integrity["pass"] = (
            integrity["reconstructed_primary_cohort_size"] == cfg["cohort_size"]
            and integrity["reconstructed_equals_prediction_table_ids"]
        )
        bin_order = Z_BINS + ["no_redshift"]
        return {
            "counts": dict(counts),
            "secure_unexamined_by_zbin_and_griz_support": {
                b: dict(grid[b]) for b in bin_order if b in grid
            },
            "integrity": integrity,
            "secure_unexamined_id_list_sha256": hashlib.sha256(
                "\n".join(sorted(untouched_secure)).encode()
            ).hexdigest(),
        }
    finally:
        hh.close()
        ph.close()


def main():
    if OUTDIR.exists() and any(OUTDIR.iterdir()):
        raise SystemExit(f"Refusing to overwrite existing outputs in {OUTDIR}")
    OUTDIR.mkdir(parents=True, exist_ok=True)

    examined, per_file = examined_ids()
    results = {s: audit_survey(s, cfg, examined) for s, cfg in SURVEYS.items()}

    JSON_OUT.write_text(json.dumps({
        "gate": "G4",
        "purpose": "availability count of secure, unexamined objects; eligibility only, no class counts",
        "examined_id_sources": per_file,
        "examined_id_union_size": len(examined),
        "surveys": results,
    }, indent=2))

    inputs = [vpc.__file__, __file__]
    for cfg in SURVEYS.values():
        inputs += [cfg["head"], cfg["phot"], cfg["cohort_predictions"]]
    inputs.append(vpc.locate_sdss_ignore())
    AUDIT_OUT.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "label_fields_read": LABEL_FIELD_LOG,
        "label_values_stored_or_reported": False,
        "class_counts_reported": False,
        "classifier_executed": False,
        "feature_extractor_executed": False,
        "threshold_tuned": False,
        "inputs_sha256": {str(Path(p).resolve().relative_to(REPO)): sha256(Path(p)) for p in inputs},
        "outputs_sha256": {JSON_OUT.name: sha256(JSON_OUT)},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "astropy": astropy.__version__,
        },
    }, indent=2))

    for s, r in results.items():
        print(f"== {s}")
        print("  counts:", r["counts"])
        print("  integrity:", r["integrity"])
        print("  secure & unexamined, by z bin and griz S/N>=3 support:")
        for b, c in r["secure_unexamined_by_zbin_and_griz_support"].items():
            print(f"    {b:14s} total={sum(c.values()):5d}  {dict(c)}")
    print("examined object_id union size:", len(examined))
    print("wrote", JSON_OUT.relative_to(REPO))
    print("wrote", AUDIT_OUT.relative_to(REPO))


if __name__ == "__main__":
    main()
