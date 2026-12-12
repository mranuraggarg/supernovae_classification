#!/usr/bin/env python3
"""Stage 9D: frozen SPCC -> SDSS-II direct-transfer inference.

Run from repository root in astro-ml. Reproduce archived DES probabilities
BEFORE evaluating SDSS. No training, refitting, or threshold selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from astropy.io import fits

BASE = Path('phase3_real_survey')
ART = BASE / 'artifacts/historical_tier1_compact_16'
SDSS_FEATURES = BASE / 'results/historical_tier1_sdss/sdss_historical_tier1_16.csv'
DES_FEATURES = BASE / 'results/historical_tier1_des/des_historical_tier1_16.csv'
DES_REFERENCE = BASE / 'results/historical_tier1_des/stage8c/individual_predictions.csv'
OUTPUT = BASE / 'results/historical_tier1_sdss/stage9d'
HEAD_ROOT = BASE / 'data/raw/sdss'
MODEL_FILE = 'phase2_tier1_compact_baseline_xgb.json'
EXPECTED_SHA256 = 'b961bd8f756e7d5976a22dcf549a7ed3873096caff777b7dc811c53ec885967f'
SDSS_TYPES = {118: 1, 120: 1, 111: 0, 115: 0, 112: 0, 113: 0, 117: 0}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require_unique(df: pd.DataFrame, name: str) -> None:
    if 'object_id' not in df or df.object_id.isna().any() or df.object_id.duplicated().any():
        raise ValueError(f'{name}: missing or duplicate object_id')


def load_features(path: Path, feature_names: list[str], n: int) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={'object_id': str})
    require_unique(df, str(path))
    if len(df) != n or list(df.columns) != ['object_id', *feature_names]:
        raise ValueError(f'{path}: unexpected shape or feature order: {df.shape}, {list(df.columns)}')
    if not np.isfinite(df[feature_names].to_numpy(dtype=np.float64)).all():
        raise ValueError(f'{path}: nonfinite feature values')
    return df


def probabilities(booster: xgb.Booster, df: pd.DataFrame, config: dict) -> np.ndarray:
    names = config['feature_names']
    raw = df[names].to_numpy(dtype=np.float32)
    mean = np.asarray(config['mean'], dtype=np.float32)
    std = np.asarray(config['std'], dtype=np.float32)
    if raw.shape[1] != 16 or mean.shape != (16,) or std.shape != (16,) or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid frozen preprocessing configuration')
    standardized = (raw - mean) / std
    if not np.isfinite(standardized).all():
        raise ValueError('Nonfinite standardized features')
    dm = xgb.DMatrix(standardized, feature_names=names)
    p = np.asarray(booster.predict(dm), dtype=np.float64)
    if p.shape != (len(df),) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Invalid model probability output')
    return p


def sdss_labels(ids: set[str]) -> pd.DataFrame:
    paths = list(HEAD_ROOT.rglob('SDSS_allCandidates+BOSS_HEAD.FITS')) + list(HEAD_ROOT.rglob('SDSS_allCandidates+BOSS_HEAD.FITS.gz'))
    if len(paths) != 1:
        raise RuntimeError(f'Expected one SDSS HEAD FITS, found {len(paths)}: {paths}')
    path = paths[0]
    rows = []
    with fits.open(path, memmap=True) as hdul:
        data = hdul[1].data
        cols = set(hdul[1].columns.names)
        id_col = 'SNID' if 'SNID' in cols else 'CID'
        type_col = 'SNTYPE' if 'SNTYPE' in cols else 'TYPE'
        if id_col not in cols or type_col not in cols:
            raise RuntimeError('SDSS HEAD lacks ID or spectroscopic type column')
        for row in data:
            raw_id = row[id_col]
            oid = (raw_id.decode() if isinstance(raw_id, bytes) else str(raw_id)).strip()
            if oid not in ids:
                continue
            stype = int(row[type_col])
            if stype not in SDSS_TYPES:
                raise ValueError(f'Nonsecure SDSS type {stype} for object {oid}')
            rows.append({'object_id': oid, 'SNTYPE': stype, 'y_true_Ia': SDSS_TYPES[stype]})
    labels = pd.DataFrame(rows)
    require_unique(labels, 'SDSS HEAD labels')
    if set(labels.object_id) != ids or len(labels) != 366 or int(labels.y_true_Ia.sum()) != 305:
        raise ValueError('SDSS label join or class count mismatch')
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--des-tolerance', type=float, default=1e-6,
                        help='Maximum absolute difference permitted against archived DES probabilities')
    args = parser.parse_args()
    if not (0 < args.des_tolerance <= 1e-5):
        raise ValueError('DES reproducibility tolerance must be in (0, 1e-5]')

    model_path = ART / MODEL_FILE
    checksums = json.loads((ART / 'checksums.json').read_text())
    expected = checksums['preserved_model_sha256']
    actual = sha256(model_path)
    if actual != expected or actual != EXPECTED_SHA256:
        raise ValueError(f'Frozen model SHA-256 mismatch: {actual}')
    config_path = ART / 'preprocessing.json'
    if sha256(config_path) != checksums['preprocessing_sha256']:
        raise ValueError('Frozen preprocessing SHA-256 mismatch')
    config = json.loads(config_path.read_text())
    if config.get('dtype') != 'float32' or config.get('positive_class_value') != 1:
        raise ValueError('Unexpected preprocessing dtype or positive class')
    names = config['feature_names']
    booster = xgb.Booster()
    booster.load_model(str(model_path))

    # Mandatory control: independently regenerate DES probabilities before touching SDSS.
    des = load_features(DES_FEATURES, names, 185)
    archived = pd.read_csv(DES_REFERENCE, dtype={'object_id': str})
    require_unique(archived, 'Archived DES predictions')
    if len(archived) != 185 or set(archived.object_id) != set(des.object_id):
        raise ValueError('DES reference IDs do not match extracted features')
    des_probs = probabilities(booster, des, config)
    reference = archived.set_index('object_id').loc[des.object_id]
    differences = np.abs(des_probs - reference['probability_Ia'].to_numpy(dtype=np.float64))
    max_diff = float(np.max(differences))
    des_pred = (des_probs >= 0.5).astype(int)
    if max_diff > args.des_tolerance or not np.array_equal(des_pred, reference['y_pred_Ia'].to_numpy(dtype=int)):
        raise AssertionError(f'DES reproduction failed: max absolute probability difference {max_diff:.9g}; '
                             f'classification agreement {np.mean(des_pred == reference["y_pred_Ia"].to_numpy(dtype=int)):.6f}')
    print(f'DES reproduction PASS: n=185; max |delta p|={max_diff:.9g}; threshold=0.5')

    sdss = load_features(SDSS_FEATURES, names, 366)
    labels = sdss_labels(set(sdss.object_id))
    p = probabilities(booster, sdss, config)
    result = sdss[['object_id']].merge(labels, on='object_id', how='left', validate='one_to_one')
    if result[['SNTYPE', 'y_true_Ia']].isna().any().any():
        raise AssertionError('Missing SDSS spectroscopic labels')
    result['probability_Ia'] = p
    result['y_pred_Ia'] = (p >= 0.5).astype(int)
    result = result[['object_id', 'SNTYPE', 'y_true_Ia', 'probability_Ia', 'y_pred_Ia']]
    y = result.y_true_Ia.to_numpy(dtype=int)
    pred = result.y_pred_Ia.to_numpy(dtype=int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    audit = {
        'stage': '9D frozen SPCC-to-SDSS-II direct transfer',
        'classifier_retrained': False, 'preprocessing_refitted': False,
        'threshold': 0.5, 'model_sha256': actual,
        'preprocessing_sha256': sha256(config_path),
        'sdss_features_sha256': sha256(SDSS_FEATURES),
        'des_features_sha256': sha256(DES_FEATURES),
        'des_reference_sha256': sha256(DES_REFERENCE),
        'des_reproduction_max_abs_probability_difference': max_diff,
        'des_reproduction_tolerance': args.des_tolerance,
        'sdss_objects': len(result), 'sdss_Ia': int(y.sum()), 'sdss_CC': int((y == 0).sum()),
        'confusion_matrix': {'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / 'individual_predictions.csv'
    result.to_csv(output_path, index=False, float_format='%.17g')
    audit['individual_predictions_sha256'] = sha256(output_path)
    (args.output_dir / 'evaluation_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({'SDSS': {'n': len(result), 'Ia': int(y.sum()), 'CC': int((y == 0).sum()),
                               'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp},
                      'outputs': [str(output_path), str(args.output_dir / 'evaluation_audit.json')]}, indent=2))
    print('STAGE 9D: COMPLETE; direct transfer only; no instrument normalization')


if __name__ == '__main__':
    main()
