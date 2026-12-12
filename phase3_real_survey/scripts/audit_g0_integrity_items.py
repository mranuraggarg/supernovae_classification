#!/usr/bin/env python3
"""Gate G0: audit entries for type codes, the SPCC count, AP tie handling and the FLUXCALERR rule.

Four independent checks, each written to one section of a single audit JSON:

A. Type codes. The secure-type mappings used by the cohort validator, the SDSS evaluator and the
   committed prediction tables are compared with each other and with the release documentation:
   the DES-SN5YR_DES.README SNTYPE table (parsed from the local file, with its NEVT counts checked
   against the HEAD FITS) and Sako et al. (2018) Table 3 for SDSS-II (transcribed below; the HEAD
   FITS counts are checked against it).
B. SPCC count. Every local SPCC record that states or implies an object count is counted, and the
   object-ID sets are compared, to locate any 21,318-record version.
C. AP tie handling. The historical Phase 2 ``average_precision_numpy`` (loaded from the archived
   script by AST, not re-implemented) is compared with scikit-learn's ``average_precision_score``
   on the SPCC historical test split, the DES predictions and the SDSS predictions, with tie
   statistics and the range the historical formula can take over orderings of tied scores.
D. FLUXCALERR. For the SDSS cohort, observations with finite FLUXCALERR <= 0 are counted; the 16
   features are recomputed under the historical rule (finite only) and compared with the committed
   features; frozen-model probabilities and threshold-0.5 predictions are compared (no labels read
   in this section). The same counts are given for DES and SPCC for context.

No threshold is tuned, nothing is retrained, and no label-derived quantity is fitted. Section C uses
labels that earlier stages already used to report AP; it reports formula differences only.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from astropy.io import fits  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
import xgboost as xgb  # noqa: E402

import validate_primary_cohort as cohort_rules  # noqa: E402
import evaluate_sdss_historical_tier1 as sdss_eval  # noqa: E402
from extract_des_historical_tier1 import FEATURES  # noqa: E402
from validate_historical_tier1_adapter import prepare_observations  # noqa: E402
from trace_historical_tier1_light_curves import sdss_events, des_events  # noqa: E402
from feature_pipeline.extraction.spcc_features import extract_native_features  # noqa: E402
from feature_pipeline.schemas import SPCCRawEvent, SPCCRawObservation  # noqa: E402

OUTPUT = REPO / 'phase3_real_survey/results/historical_tier1_diagnostics/g0_integrity'
ART = REPO / 'phase3_real_survey/artifacts/historical_tier1_compact_16'
SPCC_TABLE = REPO / 'data/processed/phase2_tier1_compact_baseline.csv'
SPCC_FULL_TABLE = REPO / 'data/processed/spcc_features_tier1.csv'
SPCC_RAW = REPO / 'data/spcc/raw'
DES_PRED = REPO / 'phase3_real_survey/results/historical_tier1_des/stage8c/individual_predictions.csv'
SDSS_PRED = REPO / 'phase3_real_survey/results/historical_tier1_sdss/stage9d/individual_predictions.csv'
DES_TABLE = REPO / 'phase3_real_survey/results/historical_tier1_des/des_historical_tier1_16.csv'
SDSS_TABLE = REPO / 'phase3_real_survey/results/historical_tier1_sdss/sdss_historical_tier1_16.csv'
DES_README = REPO / 'phase3_real_survey/data/raw/des/DES-SN5YR-1.2/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES.README'
DES_HEAD = REPO / 'phase3_real_survey/data/raw/des/DES-SN5YR-1.2/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_HEAD.FITS.gz'
HISTORICAL_AP_SOURCE = REPO / 'archive/phase2/scripts/phase2_tier1_finalize_compact_baseline.py'
OTHER_AP_SOURCES = [REPO / f'archive/phase2/scripts/{n}' for n in (
    'phase2_tier2_common.py', 'phase2_tier1_interpretability.py',
    'phase2_tier4_compact_vs_full_uncertainty.py', 'phase2_tier1_benchmarks.py')]

# Sako et al., "The Data Release of the SDSS-II Supernova Survey", Table 3 ("Number of SN Candidates
# by type category"), columns Type | Type Code | Number, as rendered by ar5iv for arXiv:1401.3317
# (an early-2014 preprint version; published as PASP 130, 064002, 2018). Footnote a: confirmed with
# spectra from observers unaffiliated with SDSS. Obtained through an automated page summary, not
# verbatim text; the rows sum to 10,257 against a printed total of 10,258. The code meanings are the
# object of this check; the Number column is compared with the HEAD FITS for information only and
# is expected to differ where the preprint pre-dates the final SNANA release.
SAKO18_TABLE3 = {
    'Unknown': ([0], 1584), 'Variable': ([5], 3225), 'pSNII': ([101], 1841), 'pSNIbc': ([102], 24),
    'pSNIa': ([103], 677), 'zSNII': ([104], 411), 'zSNIbc': ([105], 62), 'zSNIa': ([106], 907),
    'AGN': ([110], 906), 'SLSN': ([114], 3), 'SNIb': ([111, 115], 8), 'SNIc': ([112], 11),
    'SNII': ([113, 117], 62), 'SNIa?': ([119], 36), 'SNIa': ([118, 120], 500),
}
SAKO18_SECURE = {'SNIa': 'Ia', 'SNIb': 'CC', 'SNIc': 'CC', 'SNII': 'CC'}
DES_SECURE_README = {'SNIa': 'Ia', 'SNIIb': 'CC', 'SNII': 'CC', 'SNIb': 'CC', 'SNIc': 'CC', 'SNIbc': 'CC'}

REPORTED_AP = {'SPCC_test': 0.9277608810161294, 'DES': 0.9178118156649734, 'SDSS': 0.948}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- A. type codes

def type_codes() -> dict:
    # DES README table: lines like "    1:     SNIa       353"
    des_doc = {}
    in_table = False
    for line in DES_README.read_text().splitlines():
        if line.strip().startswith('SNTYPE:'):
            in_table = True
            continue
        if in_table:
            m = re.match(r'^\s*(\d+):\s+(\S+)\s+(\d+)', line)
            if m:
                des_doc[int(m.group(1))] = (m.group(2), int(m.group(3)))
            elif line.strip() == '' or line.startswith('DOCUMENTATION_END'):
                if des_doc:
                    break
    with fits.open(DES_HEAD, memmap=False) as h:
        des_counts = Counter(int(x) for x in h[1].data['SNTYPE'])
    des_doc_mapping = {code: DES_SECURE_README[name] for code, (name, _) in des_doc.items() if name in DES_SECURE_README}
    des_code_mapping = {code: cls for code, (cls, _) in cohort_rules.DES_SECURE_TYPES.items()}

    head_path = cohort_rules.find_first(cohort_rules.SDSS_ROOT, ['SDSS_allCandidates+BOSS_HEAD.FITS',
                                                                  'SDSS_allCandidates+BOSS_HEAD.FITS.gz'])
    with fits.open(head_path, memmap=True) as h:
        cols = h[1].columns.names
        type_col = 'SNTYPE' if 'SNTYPE' in cols else 'TYPE'
        sdss_counts = Counter(int(x) for x in h[1].data[type_col])
    sdss_doc_mapping = {c: SAKO18_SECURE[name] for name, (codes, _) in SAKO18_TABLE3.items()
                        if name in SAKO18_SECURE for c in codes}
    sdss_code_mapping = {code: cls for code, (cls, _) in cohort_rules.SDSS_SECURE_TYPES.items()}
    evaluator_mapping = {code: ('Ia' if v == 1 else 'CC') for code, v in sdss_eval.SDSS_TYPES.items()}
    table3_vs_fits = {name: {'codes': codes, 'table3': n, 'head_fits': sum(sdss_counts.get(c, 0) for c in codes)}
                      for name, (codes, n) in SAKO18_TABLE3.items()}

    def pred_consistency(path, mapping):
        df = pd.read_csv(path)
        implied = df.SNTYPE.map(lambda c: 1 if mapping.get(int(c)) == 'Ia' else (0 if mapping.get(int(c)) == 'CC' else -1))
        return {'rows': int(len(df)), 'codes_present': dict(Counter(int(c) for c in df.SNTYPE)),
                'all_codes_secure': bool((implied >= 0).all()),
                'y_true_matches_documented_mapping': bool((implied == df.y_true_Ia).all())}

    return {
        'DES': {
            'readme': str(DES_README.relative_to(REPO)), 'readme_table': {k: list(v) for k, v in des_doc.items()},
            'head_fits_counts': dict(sorted(des_counts.items())),
            'readme_nevt_matches_head_fits': {k: des_counts.get(k, 0) == n for k, (_, n) in des_doc.items()},
            'documented_secure_mapping': des_doc_mapping, 'code_mapping': des_code_mapping,
            'code_matches_documentation': des_doc_mapping == des_code_mapping,
            'excluded_documented_types': {k: v[0] for k, v in des_doc.items() if k not in des_code_mapping},
            'stage8c_predictions': pred_consistency(DES_PRED, des_code_mapping),
        },
        'SDSS': {
            'documentation': 'Sako et al. Table 3, arXiv:1401.3317 preprint render (README01.DATA points to the DR paper Table 3); counts informational',
            'table3_vs_head_fits': table3_vs_fits,
            'table3_counts_match_head_fits': all(v['table3'] == v['head_fits'] for v in table3_vs_fits.values()),
            'head_fits_codes_not_in_table3': {c: n for c, n in sdss_counts.items()
                                              if all(c not in codes for codes, _ in SAKO18_TABLE3.values())},
            'documented_secure_mapping': sdss_doc_mapping, 'validator_mapping': sdss_code_mapping,
            'evaluator_mapping': evaluator_mapping,
            'validator_matches_documentation': sdss_doc_mapping == sdss_code_mapping,
            'evaluator_matches_validator': evaluator_mapping == sdss_code_mapping,
            'excluded_documented_types': {name: codes for name, (codes, _) in SAKO18_TABLE3.items() if name not in SAKO18_SECURE},
            'stage9d_predictions': pred_consistency(SDSS_PRED, sdss_code_mapping),
        },
    }


# ---------------------------------------------------------------- B. SPCC count

def spcc_count() -> dict:
    dat_files = sorted(SPCC_RAW.glob('DES_SN*.DAT'))
    dat_ids = {int(p.stem.replace('DES_SN', '')) for p in dat_files}
    list_ids = [int(Path(line.strip()).stem.replace('DES_SN', '')) for line in
                (SPCC_RAW / 'SIMGEN_PUBLIC_DES.LIST').read_text().split() if line.strip()]
    dump_ids = [int(line.split()[1]) for line in (SPCC_RAW / 'SIMGEN_PUBLIC_DES.DUMP').read_text().splitlines()
                if line.startswith('SN:')]
    readme = (SPCC_RAW / 'SIMGEN_PUBLIC_DES.README').read_text()
    readme_total = int(re.search(r'has\s+(\d+)\s+total SN candidates', readme).group(1))
    readme_combined = int(re.search(r'COMBINED\s*:\s*NGEN=\d+\s*->\s*(\d+)', readme).group(1))
    ignore_lines = [l for l in (SPCC_RAW / 'SIMGEN_PUBLIC_DES.IGNORE').read_text().splitlines() if l.strip()]
    key_counts = {}
    for key in sorted(SPCC_RAW.glob('*.KEY')):
        ids = [int(l.split()[1]) for l in key.read_text().splitlines() if l.startswith('SN:')]
        key_counts[key.name] = {'rows': len(ids), 'unique': len(set(ids)), 'subset_of_raw': set(ids) <= dat_ids}
    compact = pd.read_csv(SPCC_TABLE, usecols=['snid', 'label_name'])
    full = pd.read_csv(SPCC_FULL_TABLE, usecols=['snid'])
    unblind = {}
    for path in sorted((REPO / 'data/spcc').glob('unblind_*.csv')):
        ids = pd.read_csv(path, header=None, usecols=[0])[0]
        unblind[path.name] = {'unique_objects': int(ids.nunique()), 'same_ids_as_raw': set(ids.astype(int)) == dat_ids}
    verification = json.loads((ART / 'verification.json').read_text())
    preprocessing = json.loads((ART / 'preprocessing.json').read_text())
    counts = {
        'raw_DES_SN_DAT_files': len(dat_files), 'LIST_entries': len(list_ids), 'DUMP_SN_rows': len(dump_ids),
        'README_total': readme_total, 'README_combined_after_cuts': readme_combined,
        'compact_feature_table_rows': int(len(compact)), 'full_feature_table_rows': int(len(full)),
        'artifact_verification_total': verification['total_objects'],
        'artifact_train_plus_test': preprocessing['training_rows'] + preprocessing['test_rows'],
    }
    id_sets_equal = {
        'LIST_vs_raw': set(list_ids) == dat_ids, 'DUMP_vs_raw': set(dump_ids) == dat_ids,
        'compact_table_vs_raw': set(compact.snid.astype(int)) == dat_ids,
        'full_table_vs_raw': set(full.snid.astype(int)) == dat_ids,
    }
    duplicates = {'LIST': len(list_ids) - len(set(list_ids)), 'DUMP': len(dump_ids) - len(set(dump_ids)),
                  'compact_table': int(compact.snid.duplicated().sum())}
    breakdown = {k: int(v) for k, v in compact.label_name.value_counts().items()}
    return {
        'counts': counts, 'id_sets_equal': id_sets_equal, 'duplicate_ids': duplicates,
        'IGNORE_nonempty_lines': len(ignore_lines), 'KEY_files': key_counts, 'unblind_csvs': unblind,
        'class_breakdown': breakdown, 'Ia': breakdown.get('Ia', 0), 'non_Ia': int(len(compact)) - breakdown.get('Ia', 0),
        'any_source_equal_21318': any(v == 21318 for v in counts.values())
                                  or any(v['unique_objects'] == 21318 for v in unblind.values()),
    }


# ---------------------------------------------------------------- C. AP tie handling

def load_function(path: Path, name: str):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {'np': np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)  # noqa: S102
    return namespace[name], ast.dump(node)


def tie_statistics(y: np.ndarray, p: np.ndarray) -> dict:
    values, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    tied_groups = np.flatnonzero(counts > 1)
    mixed = [g for g in tied_groups if len(set(y[inverse == g])) > 1]
    return {'n': int(len(p)), 'distinct_scores': int(len(values)), 'tied_groups': int(len(tied_groups)),
            'objects_in_tied_groups': int(counts[tied_groups].sum()),
            'mixed_class_tied_groups': int(len(mixed)),
            'objects_in_mixed_class_groups': int(sum(counts[g] for g in mixed)),
            'largest_tied_group': int(counts.max())}


def ap_with_tie_order(hist_ap, y, p, positives_first: bool) -> float:
    # Lexsort: primary key -p (descending score); secondary puts positives first or last inside ties.
    secondary = -y if positives_first else y
    order = np.lexsort((secondary, -p))
    # Feed scores that preserve this exact order, so argsort inside hist_ap cannot reorder ties.
    ranks = np.empty(len(p))
    ranks[order] = np.arange(len(p), 0, -1, dtype=float)
    return float(hist_ap(y, ranks))


def ap_comparison(name: str, y: np.ndarray, p: np.ndarray, hist_ap) -> dict:
    hist = float(hist_ap(y, p))
    skl = float(average_precision_score(y, p))
    return {
        'historical_formula': hist, 'sklearn': skl, 'difference_hist_minus_sklearn': hist - skl,
        'reported_value': REPORTED_AP.get(name),
        'historical_tie_order_range': [ap_with_tie_order(hist_ap, y, p, False), ap_with_tie_order(hist_ap, y, p, True)],
        'ties': tie_statistics(y, p),
    }


def spcc_test_predictions(booster, config):
    spcc = pd.read_csv(SPCC_TABLE)  # default parser, as the historical pipeline read it
    labels = (spcc['label_id'].to_numpy() == 1).astype(np.int8)
    rng = np.random.default_rng(42)
    test = []
    for label in (0, 1):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        test.extend(idx[:round(0.20 * len(idx))])
    test = np.array(sorted(test), dtype=int)
    assert len(test) == 4264 and int(labels[test].sum()) == 1018
    p = sdss_eval.probabilities(booster, spcc.iloc[test].reset_index(drop=True), config)
    return labels[test].astype(int), p


def ap_tie_handling(booster, config) -> dict:
    hist_ap, hist_dump = load_function(HISTORICAL_AP_SOURCE, 'average_precision_numpy')
    others = {p.name: load_function(p, 'average_precision_numpy')[1] == hist_dump for p in OTHER_AP_SOURCES}
    y_spcc, p_spcc = spcc_test_predictions(booster, config)
    des = pd.read_csv(DES_PRED, float_precision='round_trip')
    sdss = pd.read_csv(SDSS_PRED, float_precision='round_trip')
    return {
        'historical_source': str(HISTORICAL_AP_SOURCE.relative_to(REPO)),
        'other_archived_copies_identical': others,
        'sklearn_version': sklearn.__version__,
        'note': ('historical formula: np.argsort(-scores) (quicksort, not stable) then step-sum over '
                 'positives, so tied scores are ranked in an implementation-defined order; sklearn '
                 'evaluates precision once per distinct threshold, so tied scores enter together.'),
        'SPCC_test': ap_comparison('SPCC_test', y_spcc, p_spcc, hist_ap),
        'DES': ap_comparison('DES', des.y_true_Ia.to_numpy(int), des.probability_Ia.to_numpy(float), hist_ap),
        'SDSS': ap_comparison('SDSS', sdss.y_true_Ia.to_numpy(int), sdss.probability_Ia.to_numpy(float), hist_ap),
    }


# ---------------------------------------------------------------- D. FLUXCALERR rule

def features_for(obs) -> np.ndarray:
    cleaned = prepare_observations([SPCCRawObservation(mjd=m, band=b, flux=f, flux_err=e) for m, b, f, e in obs])
    event = SPCCRawEvent(survey='SPCC', snid=0, sn_type=None, sim_type='Ia', sim_z=0.1, ra=0.0, decl=0.0,
                         mwebv=0.0, hostid=None, hostz=None, spec=None, observations=cleaned)
    out = extract_native_features(event)
    return np.array([out[f] for f in FEATURES], dtype=np.float64)


def sdss_historical_rule_observations(ids: set[str]):
    """As sdss_events (Stage 9G mirror of the adapter), but with the historical finite-only rule."""
    root = cohort_rules.SDSS_ROOT
    head_path = cohort_rules.find_first(root, ['SDSS_allCandidates+BOSS_HEAD.FITS', 'SDSS_allCandidates+BOSS_HEAD.FITS.gz'])
    phot_path = cohort_rules.find_first(root, ['SDSS_allCandidates+BOSS_PHOT.FITS', 'SDSS_allCandidates+BOSS_PHOT.FITS.gz'])
    with fits.open(head_path, memmap=True) as hh, fits.open(phot_path, memmap=True) as ph:
        head, phot = hh[1].data, ph[1].data
        hcols, pcols = list(hh[1].columns.names), list(ph[1].columns.names)
        ignore_map, _ = cohort_rules.build_ignore_map(head, hcols, phot, pcols)
        for hrow in head:
            cid = cohort_rules.decode(hrow['SNID'])
            if cid not in ids:
                continue
            rows = phot[int(hrow['PTROBS_MIN']) - 1:int(hrow['PTROBS_MAX'])]
            mjd = np.asarray(rows['MJD'], float)
            flux = np.asarray(rows['FLUXCAL'], float)
            ferr = np.asarray(rows['FLUXCALERR'], float)
            bands = np.asarray([cohort_rules.decode(x) for x in rows['FLT']], dtype=object)
            keep = np.ones(len(rows), bool)
            for j in ignore_map.get(cid, set()):
                keep[j] = False
            mask = keep & np.isfinite(mjd) & np.isfinite(flux) & np.isfinite(ferr) & np.isin(bands, ['g', 'r', 'i', 'z'])
            extra = mask & (ferr <= 0)
            yield cid, [(float(mjd[j]), str(bands[j]), float(flux[j]), float(ferr[j])) for j in np.flatnonzero(mask)], {
                'n_nonpositive_err': int(extra.sum()), 'n_zero_err': int((extra & (ferr == 0)).sum()),
                'n_negative_err': int((extra & (ferr < 0)).sum()),
                'bands': dict(Counter(str(b) for b in bands[extra])),
                'flux_of_nonpositive_err': [float(x) for x in flux[extra]][:20]}


def fluxcalerr_rule(booster, config) -> dict:
    committed = pd.read_csv(SDSS_TABLE, dtype={'object_id': str}, float_precision='round_trip').set_index('object_id')
    ids = set(committed.index)
    current = {cid: obs for cid, obs, _, _ in sdss_events(ids) if cid != 'inputs'}
    rows, per_object = [], {}
    for cid, obs_hist, info in sdss_historical_rule_observations(ids):
        f_cur = features_for(current[cid])
        f_hist = features_for(obs_hist)
        ref = committed.loc[cid, FEATURES].to_numpy(dtype=np.float64)
        rows.append({'object_id': cid, **{f: v for f, v in zip(FEATURES, f_hist)}})
        changed = [FEATURES[j] for j in np.flatnonzero(f_hist.view(np.uint64) != f_cur.view(np.uint64))]
        if info['n_nonpositive_err'] or changed:
            per_object[cid] = {**info, 'features_changed': changed,
                               'max_abs_feature_change': float(np.max(np.abs(f_hist - f_cur)))}
        assert np.array_equal(f_cur.view(np.uint64), ref.view(np.uint64)), f'adapter mirror differs for {cid}'
    hist_df = pd.DataFrame(rows).set_index('object_id').loc[committed.index].reset_index()
    p_cur = sdss_eval.probabilities(booster, committed.reset_index(), config)
    p_hist = sdss_eval.probabilities(booster, hist_df, config)
    pred_changes = int(((p_cur >= 0.5) != (p_hist >= 0.5)).sum())

    # Context: non-positive FLUXCALERR among feature-input observations in DES and SPCC.
    des_ids = set(pd.read_csv(DES_TABLE, dtype={'object_id': str}).object_id)
    des_nonpos = sum(sum(1 for _, _, _, e in obs if np.isfinite(e) and e <= 0)
                     for cid, obs, _, _ in des_events(des_ids) if cid != 'inputs')
    spcc_total = spcc_nonpos = 0
    for path in glob.glob(str(SPCC_RAW / 'DES_SN*.DAT')):
        with open(path) as handle:
            for line in handle:
                if line.startswith('OBS:'):
                    fields = line.split()
                    if fields[2] in 'griz':
                        spcc_total += 1
                        spcc_nonpos += float(fields[5]) <= 0
    total_nonpos = sum(v['n_nonpositive_err'] for v in per_object.values())
    return {
        'rules': {'adapter': 'finite(mjd, flux, ferr) and ferr > 0', 'historical': 'finite(mjd, flux, ferr)'},
        'SDSS': {
            'objects': len(ids), 'objects_with_nonpositive_err_obs': sum(1 for v in per_object.values() if v['n_nonpositive_err']),
            'nonpositive_err_observations': total_nonpos,
            'zero_err_observations': sum(v['n_zero_err'] for v in per_object.values()),
            'negative_err_observations': sum(v['n_negative_err'] for v in per_object.values()),
            'objects_with_any_feature_change': sum(1 for v in per_object.values() if v['features_changed']),
            'feature_change_counts': dict(Counter(f for v in per_object.values() for f in v['features_changed'])),
            'max_abs_probability_change': float(np.max(np.abs(p_hist - p_cur))),
            'threshold_0p5_prediction_changes': pred_changes,
            'per_object': per_object,
        },
        'DES': {'nonpositive_err_feature_input_observations': int(des_nonpos),
                'note': 'DES adapter already applies the historical finite-only rule'},
        'SPCC_raw': {'griz_observations': spcc_total, 'nonpositive_err_observations': int(spcc_nonpos),
                     'note': 'parsed from OBS: rows, column FLUXCALERR'},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()

    checksums = json.loads((ART / 'checksums.json').read_text())
    model_path = ART / sdss_eval.MODEL_FILE
    if sha256(model_path) != sdss_eval.EXPECTED_SHA256 or sha256(model_path) != checksums['preserved_model_sha256']:
        raise ValueError('Frozen model SHA-256 mismatch')
    if sha256(ART / 'preprocessing.json') != checksums['preprocessing_sha256']:
        raise ValueError('Frozen preprocessing SHA-256 mismatch')
    config = json.loads((ART / 'preprocessing.json').read_text())
    booster = xgb.Booster()
    booster.load_model(str(model_path))

    audit = {
        'stage': 'G0 integrity audit items',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'classifier_executed': True, 'classifier_retrained': False, 'threshold_tuned': False,
        'labels_used_for_fitting': False,
        'model_sha256': sha256(model_path),
        'inputs_sha256': {str(p.relative_to(REPO)): sha256(p) for p in
                          (SPCC_TABLE, DES_PRED, SDSS_PRED, DES_TABLE, SDSS_TABLE, DES_README, HISTORICAL_AP_SOURCE)},
        'A_type_codes': type_codes(),
        'B_spcc_count': spcc_count(),
        'C_ap_tie_handling': ap_tie_handling(booster, config),
        'D_fluxcalerr_rule': fluxcalerr_rule(booster, config),
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                     'xgboost': xgb.__version__, 'sklearn': sklearn.__version__},
        'script_sha256': sha256(Path(__file__)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'integrity_items_audit.json'
    path.write_text(json.dumps(audit, indent=2, default=str) + '\n')

    a, b, c, d = (audit[k] for k in ('A_type_codes', 'B_spcc_count', 'C_ap_tie_handling', 'D_fluxcalerr_rule'))
    print(json.dumps({
        'A': {'DES_matches_readme': a['DES']['code_matches_documentation'],
              'DES_nevt_match': all(a['DES']['readme_nevt_matches_head_fits'].values()),
              'SDSS_validator_matches_table3': a['SDSS']['validator_matches_documentation'],
              'SDSS_evaluator_matches_validator': a['SDSS']['evaluator_matches_validator'],
              'SDSS_table3_counts_match_fits': a['SDSS']['table3_counts_match_head_fits'],
              'pred_tables': [a['DES']['stage8c_predictions']['y_true_matches_documented_mapping'],
                              a['SDSS']['stage9d_predictions']['y_true_matches_documented_mapping']]},
        'B': {**b['counts'], 'id_sets_equal': b['id_sets_equal'], 'any_21318': b['any_source_equal_21318']},
        'C': {k: {kk: c[k][kk] for kk in ('historical_formula', 'sklearn', 'reported_value', 'historical_tie_order_range')}
              | {'mixed_tie_groups': c[k]['ties']['mixed_class_tied_groups']} for k in ('SPCC_test', 'DES', 'SDSS')},
        'D': {k: v for k, v in d['SDSS'].items() if k != 'per_object'} | {'DES': d['DES'], 'SPCC': d['SPCC_raw']},
        'audit': str(path.relative_to(REPO)),
    }, indent=2, default=str))


if __name__ == '__main__':
    main()
