#!/usr/bin/env python3
"""Stage 9F: class-conditional diagnostic of the 16 historical Tier-1 features.

Run from repository root in astro-ml.

Descriptive diagnostic only. The frozen classifier is NOT executed; archived
Stage 8C (DES) and Stage 9D (SDSS-II) individual predictions are read and their
SHA-256 checked against the Stage 9D evaluation audit. No threshold, recalibration,
retraining, or feature correction is derived here.

The model file is read only to list tree split thresholds (model_split_support.csv);
no prediction is computed.

Comparisons
  A. DES Ia            vs SDSS Ia
  B. DES CC            vs SDSS CC
  C. SDSS Ia TP (108)  vs SDSS Ia FN (197)
  (supplementary) DES Ia TP vs DES Ia FN

Standardized shifts are expressed in the frozen SPCC training coordinates,
Z = (median - mu_SPCC) / sigma_SPCC, using preprocessing.json. SPCC reference
groups (full table, and 0.05 <= sim_z <= 0.30) are reported for orientation only;
they are not training-split reconstructions.

Effect sizes: Cliff's delta = P(B > A) - P(B < A). Mann-Whitney U p-values are
two-sided, uncorrected, with Benjamini-Hochberg q within each comparison; they are
descriptive. In comparison C the outcome is a deterministic function of these
features through the classifier, so association is expected and is not causal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

BASE = Path('phase3_real_survey')
ART = BASE / 'artifacts/historical_tier1_compact_16'
DES_FEATURES = BASE / 'results/historical_tier1_des/des_historical_tier1_16.csv'
DES_PRED = BASE / 'results/historical_tier1_des/stage8c/individual_predictions.csv'
SDSS_FEATURES = BASE / 'results/historical_tier1_sdss/sdss_historical_tier1_16.csv'
SDSS_PRED = BASE / 'results/historical_tier1_sdss/stage9d/individual_predictions.csv'
SDSS_AUDIT = BASE / 'results/historical_tier1_sdss/stage9d/evaluation_audit.json'
SPCC_TABLE = Path('data/processed/phase2_tier1_compact_baseline.csv')
DEFAULT_OUT = BASE / 'results/historical_tier1_diagnostics/stage9f'
THRESHOLD = 0.5
EXPECTED = {'DES': (134, 51), 'SDSS': (305, 61)}
EXPECTED_SDSS_IA = {'TP': 108, 'FN': 197}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_survey(name: str, feat_path: Path, pred_path: Path, features: list[str]) -> pd.DataFrame:
    feats = pd.read_csv(feat_path, dtype={'object_id': str})
    preds = pd.read_csv(pred_path, dtype={'object_id': str})
    if list(feats.columns) != ['object_id', *features]:
        raise ValueError(f'{feat_path}: feature order differs from preprocessing.json')
    for df, p in ((feats, feat_path), (preds, pred_path)):
        if df.object_id.duplicated().any():
            raise ValueError(f'{p}: duplicate object_id')
    if set(feats.object_id) != set(preds.object_id):
        raise ValueError(f'{name}: feature and prediction object sets differ')
    df = preds.merge(feats, on='object_id', validate='one_to_one')
    if not np.isfinite(df[features].to_numpy()).all():
        raise ValueError(f'{name}: nonfinite features')
    if not ((df.probability_Ia >= THRESHOLD).astype(int) == df.y_pred_Ia).all():
        raise ValueError(f'{name}: stored predictions inconsistent with 0.5 threshold')
    n_ia, n_cc = int((df.y_true_Ia == 1).sum()), int((df.y_true_Ia == 0).sum())
    if (n_ia, n_cc) != EXPECTED[name]:
        raise ValueError(f'{name}: class counts {(n_ia, n_cc)} != {EXPECTED[name]}')
    outcome = np.select(
        [(df.y_true_Ia == 1) & (df.y_pred_Ia == 1), (df.y_true_Ia == 1) & (df.y_pred_Ia == 0),
         (df.y_true_Ia == 0) & (df.y_pred_Ia == 0), (df.y_true_Ia == 0) & (df.y_pred_Ia == 1)],
        ['TP', 'FN', 'TN', 'FP'], default='?')
    df.insert(0, 'survey', name)
    df.insert(5, 'outcome', outcome)
    return df


def summarize(values: np.ndarray, mu: float, sigma: float) -> dict:
    q25, med, q75 = np.percentile(values, [25, 50, 75])
    return {'n': int(values.size), 'median': med, 'q25': q25, 'q75': q75, 'iqr': q75 - q25,
            'z_median': (med - mu) / sigma, 'frac_exact_zero': float(np.mean(values == 0.0))}


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(b > a) - P(b < a), computed from Mann-Whitney U (handles ties)."""
    u_b = stats.mannwhitneyu(b, a, alternative='two-sided').statistic
    return float(2.0 * u_b / (a.size * b.size) - 1.0)


def bh(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    ranked = p[order] * p.size / np.arange(1, p.size + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    config = json.loads((ART / 'preprocessing.json').read_text())
    features = config['feature_names']
    mu = dict(zip(features, config['mean']))
    sigma = {f: (s if s != 0 else config['zero_std_replacement']) for f, s in zip(features, config['std'])}

    audit9d = json.loads(SDSS_AUDIT.read_text())
    hashes = {str(p): sha256(p) for p in (DES_FEATURES, DES_PRED, SDSS_FEATURES, SDSS_PRED,
                                           ART / 'preprocessing.json', SPCC_TABLE)}
    checks = {
        'sdss_features': (hashes[str(SDSS_FEATURES)], audit9d['sdss_features_sha256']),
        'sdss_predictions': (hashes[str(SDSS_PRED)], audit9d['individual_predictions_sha256']),
        'des_features': (hashes[str(DES_FEATURES)], audit9d['des_features_sha256']),
        'des_predictions': (hashes[str(DES_PRED)], audit9d['des_reference_sha256']),
        'preprocessing': (hashes[str(ART / 'preprocessing.json')], audit9d['preprocessing_sha256']),
    }
    for k, (got, want) in checks.items():
        if got != want:
            raise RuntimeError(f'{k}: sha256 {got} != Stage 9D audit {want}')

    des = load_survey('DES', DES_FEATURES, DES_PRED, features)
    sdss = load_survey('SDSS', SDSS_FEATURES, SDSS_PRED, features)
    sdss_ia_counts = sdss[sdss.y_true_Ia == 1].outcome.value_counts().to_dict()
    if {k: sdss_ia_counts.get(k, 0) for k in EXPECTED_SDSS_IA} != EXPECTED_SDSS_IA:
        raise ValueError(f'SDSS Ia outcomes {sdss_ia_counts} != {EXPECTED_SDSS_IA}')

    spcc = pd.read_csv(SPCC_TABLE)
    spcc_ia = spcc.label_name == 'Ia'
    spcc_lowz = spcc.sim_z.between(0.05, 0.30)

    groups: dict[str, pd.DataFrame] = {
        'SPCC Ia (all)': spcc[spcc_ia],
        'SPCC non-Ia (all)': spcc[~spcc_ia],
        'SPCC Ia (0.05<=z<=0.30)': spcc[spcc_ia & spcc_lowz],
        'SPCC non-Ia (0.05<=z<=0.30)': spcc[~spcc_ia & spcc_lowz],
        'DES Ia': des[des.y_true_Ia == 1],
        'DES CC': des[des.y_true_Ia == 0],
        'DES Ia TP': des[des.outcome == 'TP'],
        'DES Ia FN': des[des.outcome == 'FN'],
        'SDSS Ia': sdss[sdss.y_true_Ia == 1],
        'SDSS CC': sdss[sdss.y_true_Ia == 0],
        'SDSS Ia TP': sdss[sdss.outcome == 'TP'],
        'SDSS Ia FN': sdss[sdss.outcome == 'FN'],
    }
    summary = pd.DataFrame([
        {'group': g, 'feature': f, **summarize(df[f].to_numpy(float), mu[f], sigma[f])}
        for g, df in groups.items() for f in features])

    comparisons = [
        ('A: DES Ia -> SDSS Ia', 'DES Ia', 'SDSS Ia', True),
        ('B: DES CC -> SDSS CC', 'DES CC', 'SDSS CC', True),
        ('C: SDSS Ia TP -> SDSS Ia FN', 'SDSS Ia TP', 'SDSS Ia FN', True),
        ('S: DES Ia TP -> DES Ia FN', 'DES Ia TP', 'DES Ia FN', False),
    ]
    rows = []
    for label, ga, gb, primary in comparisons:
        block = []
        for f in features:
            a, b = groups[ga][f].to_numpy(float), groups[gb][f].to_numpy(float)
            ma, mb = np.median(a), np.median(b)
            iqr_a = np.subtract(*np.percentile(a, [75, 25]))
            iqr_b = np.subtract(*np.percentile(b, [75, 25]))
            pooled_iqr = np.sqrt((iqr_a ** 2 + iqr_b ** 2) / 2)
            block.append({
                'comparison': label, 'primary': primary, 'group_a': ga, 'group_b': gb, 'feature': f,
                'n_a': a.size, 'n_b': b.size, 'median_a': ma, 'median_b': mb,
                'z_median_a': (ma - mu[f]) / sigma[f], 'z_median_b': (mb - mu[f]) / sigma[f],
                'delta_z_spcc': (mb - ma) / sigma[f],
                'delta_median_over_pooled_iqr': (mb - ma) / pooled_iqr if pooled_iqr > 0 else np.nan,
                'cliffs_delta': cliffs_delta(a, b),
                'ks_statistic': stats.ks_2samp(a, b).statistic,
                'mwu_p': stats.mannwhitneyu(b, a, alternative='two-sided').pvalue,
            })
        q = bh(np.array([r['mwu_p'] for r in block]))
        for r, qi in zip(block, q):
            r['bh_q_within_comparison'] = qi
        rows.extend(sorted(block, key=lambda r: -abs(r['cliffs_delta'])))
    comp = pd.DataFrame(rows)

    obj = pd.concat([des, sdss], ignore_index=True)
    for f in features:
        obj[f'z_{f}'] = (obj[f] - mu[f]) / sigma[f]

    # Model support: read (not execute) the frozen trees. Standardized values beyond
    # a feature's largest split threshold all fall on the same branch everywhere.
    model_path = ART / 'phase2_tier1_compact_baseline_xgb.json'
    model_hash = sha256(model_path)
    if model_hash != audit9d['model_sha256']:
        raise RuntimeError(f'model sha256 {model_hash} != Stage 9D audit')
    hashes[str(model_path)] = model_hash
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    trees = booster.trees_to_dataframe()
    trees = trees[trees.Feature != 'Leaf'].copy()
    trees['name'] = trees.Feature.map(lambda x: features[int(x[1:])] if x[0] == 'f' and x[1:].isdigit() else x)
    total_gain = trees.Gain.sum()
    support = []
    for f in features:
        t = trees[trees.name == f]
        zmin, zmax = t.Split.min(), t.Split.max()
        row = {'feature': f, 'n_splits': len(t), 'gain_share': t.Gain.sum() / total_gain,
               'min_split_z': zmin, 'max_split_z': zmax}
        for g in ('DES Ia', 'DES CC', 'SDSS Ia', 'SDSS CC', 'SDSS Ia TP', 'SDSS Ia FN'):
            z = (groups[g][f].to_numpy(float) - mu[f]) / sigma[f]
            row[f'frac_above_max_split[{g}]'] = float(np.mean(z >= zmax))
            row[f'frac_below_min_split[{g}]'] = float(np.mean(z < zmin))
        support.append(row)
    support = pd.DataFrame(support).sort_values('gain_share', ascending=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outs = {
        'summary': args.output_dir / 'feature_group_summary.csv',
        'comparisons': args.output_dir / 'feature_comparisons.csv',
        'objects': args.output_dir / 'object_level_features.csv',
        'model_support': args.output_dir / 'model_split_support.csv',
    }
    summary.to_csv(outs['summary'], index=False, float_format='%.10g')
    comp.to_csv(outs['comparisons'], index=False, float_format='%.10g')
    obj.to_csv(outs['objects'], index=False, float_format='%.17g')
    support.to_csv(outs['model_support'], index=False, float_format='%.10g')

    audit = {
        'stage': '9F historical Tier-1 16-feature class-conditional diagnostic',
        'classifier_executed': False, 'model_trees_read_for_split_support': True, 'threshold_tuned': False, 'recalibrated': False,
        'features_modified': False, 'standardization_source': 'frozen SPCC preprocessing.json',
        'input_sha256': hashes,
        'stage9d_hash_checks_passed': sorted([*checks, 'model']),
        'group_sizes': {g: int(len(df)) for g, df in groups.items()},
        'outputs_sha256': {str(p): sha256(p) for p in outs.values()},
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__,
                     'scipy': __import__('scipy').__version__, 'xgboost': xgb.__version__},
    }
    (args.output_dir / 'diagnostic_audit.json').write_text(json.dumps(audit, indent=2) + '\n')

    pd.set_option('display.width', 200)
    cols = ['feature', 'z_median_a', 'z_median_b', 'delta_z_spcc', 'cliffs_delta', 'bh_q_within_comparison']
    for label, *_ in comparisons:
        print(f'\n== {label} ==')
        print(comp.loc[comp.comparison == label, cols].to_string(index=False, float_format=lambda x: f'{x:8.3f}'))
    print(f'\nWrote {", ".join(str(p) for p in outs.values())}, diagnostic_audit.json')


if __name__ == '__main__':
    main()
