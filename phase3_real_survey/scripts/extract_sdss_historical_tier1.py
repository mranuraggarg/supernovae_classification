#!/usr/bin/env python3
"""Stage 9C: SDSS-II historical Tier-1 features; no classifier execution.

Run from repository root. Reuses the frozen cohort validator's definitions,
SDSS IGNORE matching, and the historical Tier-1 extraction implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from astropy.io import fits

from extract_des_historical_tier1 import FEATURES, DEFAULT_BACKUP
from validate_historical_tier1_adapter import prepare_observations
import validate_primary_cohort as cohort_rules


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def required(columns, candidates):
    name = cohort_rules.resolve(list(columns), candidates)
    if name is None:
        raise RuntimeError(f'Missing required FITS column, candidates={candidates}')
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical-root', type=Path, default=DEFAULT_BACKUP)
    parser.add_argument('--output-dir', type=Path, default=Path('phase3_real_survey/results/historical_tier1_sdss'))
    args = parser.parse_args()

    root = args.historical_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Historical root not found: {root}')
    sys.path.insert(0, str(root))
    from feature_pipeline.schemas import SPCCRawEvent, SPCCRawObservation
    from feature_pipeline.extraction.spcc_features import extract_native_features

    data_root = cohort_rules.SDSS_ROOT
    head_path = cohort_rules.find_first(data_root, ['SDSS_allCandidates+BOSS_HEAD.FITS', 'SDSS_allCandidates+BOSS_HEAD.FITS.gz'])
    phot_path = cohort_rules.find_first(data_root, ['SDSS_allCandidates+BOSS_PHOT.FITS', 'SDSS_allCandidates+BOSS_PHOT.FITS.gz'])
    if head_path is None or phot_path is None:
        raise FileNotFoundError('Original SDSS-II HEAD/PHOT FITS products not found')
    ignore_path = cohort_rules.locate_sdss_ignore()

    with fits.open(head_path, memmap=True) as hh, fits.open(phot_path, memmap=True) as ph:
        head = hh[1].data
        phot = ph[1].data
        hcols, pcols = hh[1].columns.names, ph[1].columns.names
        id_col = required(hcols, ['SNID', 'CID'])
        type_col = required(hcols, ['SNTYPE', 'TYPE'])
        pmin_col = required(hcols, ['PTROBS_MIN'])
        pmax_col = required(hcols, ['PTROBS_MAX'])
        mjd_col = required(pcols, ['MJD'])
        band_col = required(pcols, ['FLT', 'BAND', 'FILTER'])
        flux_col = required(pcols, ['FLUXCAL'])
        ferr_col = required(pcols, ['FLUXCALERR', 'FLUXCAL_ERR'])

        ignore_map, ignore_audit = cohort_rules.build_ignore_map(head, list(hcols), phot, list(pcols))
        if (ignore_audit['parsed'] != 152 or ignore_audit['applied'] != 149
                or ignore_audit['absent_release_cid'] != 3
                or ignore_audit['unmatched_present'] or ignore_audit['ambiguous']):
            raise RuntimeError(f'SDSS IGNORE mapping differs from validated baseline: {ignore_audit}')

        accepted = []
        results = []
        failures = []
        counts = Counter()
        kept_negative = 0
        kept_low_snr = 0
        kept_observations = 0
        for hrow in head:
            class_info = cohort_rules.secure_class('SDSS-II', hrow[type_col])
            if class_info is None:
                continue
            z, _ = cohort_rules.get_redshift(hrow, list(hcols))
            if z is None or not (cohort_rules.Z_MIN <= z <= cohort_rules.Z_MAX):
                continue
            pmin, pmax = int(hrow[pmin_col]), int(hrow[pmax_col])
            if pmin < 1 or pmax < pmin or pmax > len(phot):
                continue
            rows = phot[pmin - 1:pmax]
            cid = cohort_rules.decode(hrow[id_col])
            mjd = np.asarray(rows[mjd_col], dtype=float)
            flux = np.asarray(rows[flux_col], dtype=float)
            ferr = np.asarray(rows[ferr_col], dtype=float)
            # Match validator literally: do not lowercase or remap cohort bands.
            bands = np.asarray([cohort_rules.decode(x) for x in rows[band_col]], dtype=object)
            keep = np.ones(len(rows), dtype=bool)
            for local_idx in ignore_map.get(cid, set()):
                keep[local_idx] = False
            structural = keep & np.isfinite(mjd) & np.isfinite(flux) & np.isfinite(ferr) & (ferr > 0)
            snr_pass = structural & (flux > 0) & (flux / np.where(ferr > 0, ferr, np.inf) >= cohort_rules.SNR_THRESHOLD)
            if not all(np.any(snr_pass & (bands == b)) for b in 'griz'):
                continue
            accepted.append(cid)
            counts[class_info[0]] += 1
            # Structural validity and griz selection are observation-level only.
            # SNR threshold above selects objects; it never removes epochs here.
            feature_mask = structural & np.isin(bands, ['g', 'r', 'i', 'z'])
            kept_negative += int(np.sum(feature_mask & (flux < 0)))
            kept_low_snr += int(np.sum(feature_mask & (flux / np.where(ferr > 0, ferr, np.inf) < 3)))
            kept_observations += int(feature_mask.sum())
            observations = [
                SPCCRawObservation(mjd=float(mjd[j]), band=str(bands[j]), flux=float(flux[j]), flux_err=float(ferr[j]))
                for j in np.flatnonzero(feature_mask)
            ]
            try:
                cleaned = prepare_observations(observations)
                if not cleaned:
                    raise ValueError('No valid observations')
                # Historical compatibility metadata are sentinels, never labels.
                event = SPCCRawEvent(
                    survey='SPCC', snid=int(cid), sn_type=None, sim_type='Ia',
                    sim_z=0.1, ra=0.0, decl=0.0, mwebv=0.0,
                    hostid=None, hostz=None, spec=None, observations=cleaned,
                )
                extracted = extract_native_features(event)
                result = {'object_id': int(cid)}
                result.update({name: float(extracted[name]) for name in FEATURES})
                results.append(result)
            except Exception as exc:
                failures.append({'object_id': cid, 'reason': repr(exc)})

    if len(accepted) != len(set(accepted)):
        raise AssertionError('Duplicate cohort IDs')
    if counts != Counter({'Ia': 305, 'CC': 61}) or len(accepted) != 366:
        raise AssertionError(f'Cohort mismatch: {dict(counts)}, N={len(accepted)}')
    if failures or len(results) != 366:
        raise AssertionError(f'Extraction failed for {len(failures)} objects: {failures[:5]}')
    if len({row['object_id'] for row in results}) != 366:
        raise AssertionError('Duplicate feature-table object IDs')
    values = np.array([[row[name] for name in FEATURES] for row in results], dtype=float)
    if values.shape != (366, 16) or not np.isfinite(values).all():
        raise AssertionError('Feature shape or finiteness failed')
    if {str(row['object_id']) for row in results} != set(accepted):
        raise AssertionError('Extracted IDs do not equal selected cohort')

    results.sort(key=lambda row: row['object_id'])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    table_path = out / 'sdss_historical_tier1_16.csv'
    audit_path = out / 'extraction_audit.json'
    with table_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['object_id'] + FEATURES)
        writer.writeheader()
        writer.writerows(results)
    audit = {
        'stage': 'SDSS-II historical Tier-1 feature extraction',
        'classifier_executed': False, 'sdss_labels_used_as_features': False,
        'spectroscopic_labels_used_for_cohort_selection_only': True,
        'feature_count': len(FEATURES), 'features': FEATURES,
        'cohort_count': len(accepted), 'class_counts': dict(counts),
        'successful_extractions': len(results), 'failed_extractions': failures,
        'all_features_finite': True, 'negative_flux_observations_retained': kept_negative,
        'low_snr_observations_retained': kept_low_snr,
        'total_feature_input_observations': kept_observations,
        'sdss_ignore': ignore_audit, 'historical_root': str(root),
        'inputs_sha256': {'head': digest(head_path), 'phot': digest(phot_path), 'ignore': digest(ignore_path)},
        'feature_table_sha256': digest(table_path),
    }
    audit_path.write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({k: audit[k] for k in ('cohort_count', 'class_counts', 'successful_extractions', 'all_features_finite', 'negative_flux_observations_retained', 'low_snr_observations_retained', 'sdss_ignore')}, indent=2))
    print(f'Feature table: {table_path}\nAudit: {audit_path}\nEXTRACTION STATUS: PASS (no classifier executed)')


if __name__ == '__main__':
    main()
