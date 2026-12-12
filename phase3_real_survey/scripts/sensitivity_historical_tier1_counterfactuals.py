#!/usr/bin/env python3
"""Stage 9H: frozen-model sensitivity to observing-process counterfactuals.

Run from repository root in astro-ml.

DIAGNOSTIC, NOT A CORRECTION. The frozen SPCC model, preprocessing and 0.5
threshold are used unchanged through the exact Stage 9D inference function.
Only the feature vectors are altered, each by one pre-specified change to how
the light curve is sampled or summarised. No counterfactual uses spectroscopic
labels, PEAKMJD, redshift, or any fitted quantity; all are applied identically
to every object of a survey (Ia and CC). The SDSS/DES labels have already been
examined in Stages 9D-9G, so any score change reported here is exploratory and
is not evidence of a validated transformation.

Baseline: features recomputed from raw photometry must equal the frozen tables
(<=1e-12) and baseline probabilities must reproduce the archived predictions
(<=1e-6) before any counterfactual is evaluated.

SDSS counterfactuals (Stage 9G: SDSS bands are simultaneous; maxima are noisy)
  S1 same_epoch_i_minus_z : peak_color_i_minus_z := i-z at the r-maximum epoch
  S2 same_epoch_r_minus_i : peak_color_r_minus_i := r-i at the r-maximum epoch
  S3 same_epoch_colours   : g-r, r-i, i-z all at the r-maximum epoch
  S4 r_peak_epoch_summary : S3, plus i/z peak fluxes and i/z times of peak taken
                            at the r-maximum epoch
  S5 des_like_grid        : re-extract after offsetting band MJDs by 0, 1, 2, 3
                            minutes (g, r, i, z), reproducing DES's
                            non-simultaneous grid; photometry unchanged
  S6 des_like_grid + S4   : S5 features with the S4 peak-epoch substitutions
  Same-epoch values are used only where both bands were observed at that epoch;
  otherwise the frozen value is kept (counted in the audit).

DES counterfactual (Stage 9G: misses span an extra season)
  D1 single_season        : re-extract using only the observing season (gaps
                            > 100 d) containing the r-band maximum
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_sdss_historical_tier1 import ART, EXPECTED_SHA256, MODEL_FILE, probabilities  # noqa: E402
from extract_des_historical_tier1 import DEFAULT_BACKUP, FEATURES  # noqa: E402
from trace_historical_tier1_light_curves import FEATURE_TABLES, des_events, sdss_events  # noqa: E402
from validate_historical_tier1_adapter import prepare_observations  # noqa: E402

BASE = Path('phase3_real_survey')
PRED_TABLES = {
    'DES': BASE / 'results/historical_tier1_des/stage8c/individual_predictions.csv',
    'SDSS': BASE / 'results/historical_tier1_sdss/stage9d/individual_predictions.csv',
}
DEFAULT_OUT = BASE / 'results/historical_tier1_diagnostics/stage9h'
BANDS = ('g', 'r', 'i', 'z')
DES_LIKE_OFFSETS_DAYS = {'g': 0.0, 'r': 1 / 1440, 'i': 2 / 1440, 'z': 3 / 1440}
SEASON_GAP_DAYS = 100.0
THRESHOLD = 0.5
COUNTERFACTUALS = {
    'SDSS': ['baseline', 'S1_same_epoch_i_minus_z', 'S2_same_epoch_r_minus_i', 'S3_same_epoch_colours',
             'S4_r_peak_epoch_summary', 'S5_des_like_grid', 'S6_des_like_grid_plus_S4'],
    'DES': ['baseline', 'D1_single_season'],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pos_log(x: float) -> float:
    return float(np.log10(1.0 + max(float(x), 0.0)))


def colour(a: float, b: float) -> float:
    return float(np.clip(-2.5 * np.log10(max(a, 1e-6) / max(b, 1e-6)), -5.0, 5.0))


class Extractor:
    def __init__(self, root: Path):
        sys.path.insert(0, str(root.resolve()))
        from feature_pipeline.extraction.spcc_features import extract_native_features
        from feature_pipeline.interpolation.spcc_native_reconstruct import reconstruct_bandwise_grid
        from feature_pipeline.schemas import SPCCRawEvent, SPCCRawObservation
        self.extract, self.reconstruct = extract_native_features, reconstruct_bandwise_grid
        self.Event, self.Obs = SPCCRawEvent, SPCCRawObservation

    def event(self, cid: str, obs):
        cleaned = prepare_observations([self.Obs(mjd=m, band=b, flux=f, flux_err=e) for m, b, f, e in obs])
        return self.Event(survey='SPCC', snid=int(cid), sn_type=None, sim_type='Ia', sim_z=0.1, ra=0.0, decl=0.0,
                          mwebv=0.0, hostid=None, hostz=None, spec=None, observations=cleaned)

    def features(self, cid: str, obs) -> dict:
        out = self.extract(self.event(cid, obs))
        return {f: float(out[f]) for f in FEATURES}

    def r_peak_epoch(self, cid: str, obs) -> dict:
        """Grid values at the r-band maximum epoch; NaN where a band is not observed there."""
        ev = self.event(cid, obs)
        art = self.reconstruct(ev)
        grid = np.array(art.reconstructed_sequence, float)
        keys = {(row[0], row[1]) for row in art.raw_sequence}
        ir = int(np.argmax(grid[:, 2]))
        t = grid[ir, 0]
        return {'t': float(t), **{b: (float(grid[ir, 1 + k]) if (t, b) in keys else np.nan) for k, b in enumerate(BANDS)}}


def sdss_counterfactuals(cid, obs, ex: Extractor, base: dict) -> tuple[dict, dict]:
    pk = ex.r_peak_epoch(cid, obs)
    used = {}

    def same_epoch_colours(feats: dict, which=('g', 'r', 'i', 'z')) -> dict:
        out = dict(feats)
        for a, b in zip(which[:-1], which[1:]):
            name = f'peak_color_{a}_minus_{b}'
            ok = np.isfinite(pk[a]) and np.isfinite(pk[b])
            used[name] = used.get(name, True) and ok
            if ok:
                out[name] = colour(pk[a], pk[b])
        return out

    def peak_epoch_summary(feats: dict, time_shift: float = 0.0) -> dict:
        out = same_epoch_colours(feats)
        for b in ('i', 'z'):
            if np.isfinite(pk[b]):
                out[f'{b}_peak_flux'] = pos_log(pk[b])
                out[f'{b}_time_of_peak'] = pk['t'] + time_shift
        return out

    s1 = dict(base)
    if np.isfinite(pk['i']) and np.isfinite(pk['z']):
        s1['peak_color_i_minus_z'] = colour(pk['i'], pk['z'])
    s2 = dict(base)
    if np.isfinite(pk['r']) and np.isfinite(pk['i']):
        s2['peak_color_r_minus_i'] = colour(pk['r'], pk['i'])
    des_obs = [(m + DES_LIKE_OFFSETS_DAYS[b], b, f, e) for m, b, f, e in obs]
    s5 = ex.features(cid, des_obs)
    # Express the r-maximum epoch in the offset grid's own time origin.
    t0, t0_des = min(o[0] for o in obs), min(o[0] for o in des_obs)
    s6 = peak_epoch_summary(s5)
    for b in ('i', 'z'):
        if np.isfinite(pk[b]):
            s6[f'{b}_time_of_peak'] = pk['t'] + t0 + DES_LIKE_OFFSETS_DAYS[b] - t0_des
    rows = {
        'baseline': base, 'S1_same_epoch_i_minus_z': s1, 'S2_same_epoch_r_minus_i': s2,
        'S3_same_epoch_colours': same_epoch_colours(base), 'S4_r_peak_epoch_summary': peak_epoch_summary(base),
        'S5_des_like_grid': s5, 'S6_des_like_grid_plus_S4': s6,
    }
    return rows, {'all_same_epoch_bands_observed': bool(all(np.isfinite(pk[b]) for b in BANDS))}


def des_counterfactuals(cid, obs, ex: Extractor, base: dict) -> tuple[dict, dict]:
    mjd = np.array([o[0] for o in obs])
    r = [(o[0], o[2]) for o in obs if o[1] == 'r']
    t_rmax = max(r, key=lambda x: x[1])[0]
    order = np.sort(np.unique(mjd))
    starts = np.concatenate([[order[0]], order[1:][np.diff(order) > SEASON_GAP_DAYS]])
    ends = np.concatenate([order[:-1][np.diff(order) > SEASON_GAP_DAYS], [order[-1]]])
    k = int(np.flatnonzero((starts <= t_rmax) & (t_rmax <= ends))[0])
    keep = [o for o in obs if starts[k] <= o[0] <= ends[k]]
    bands_present = {o[1] for o in keep}
    d1 = ex.features(cid, keep) if bands_present >= set(BANDS) else dict(base)
    return {'baseline': base, 'D1_single_season': d1}, {
        'n_seasons': int(len(starts)), 'season_index_kept': k,
        'single_season_all_bands': bool(bands_present >= set(BANDS)), 'n_obs_dropped': len(obs) - len(keep)}


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pred = (p >= THRESHOLD).astype(int)
    return {'F1': f1_score(y, pred), 'AP': average_precision_score(y, p), 'ROC_AUC': roc_auc_score(y, p),
            'TP': int(((pred == 1) & (y == 1)).sum()), 'FN': int(((pred == 0) & (y == 1)).sum()),
            'TN': int(((pred == 0) & (y == 0)).sum()), 'FP': int(((pred == 1) & (y == 0)).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--historical-root', type=Path, default=DEFAULT_BACKUP)
    ap.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    model_path = ART / MODEL_FILE
    if sha256(model_path) != EXPECTED_SHA256:
        raise RuntimeError('Frozen model SHA-256 mismatch')
    config = json.loads((ART / 'preprocessing.json').read_text())
    if config['feature_names'] != FEATURES:
        raise RuntimeError('Feature order mismatch')
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    ex = Extractor(args.historical_root)

    long_rows, audit_objects, summary_rows, metric_rows, checks = [], [], [], [], {}
    for survey, gen, builder in (('DES', des_events, des_counterfactuals), ('SDSS', sdss_events, sdss_counterfactuals)):
        frozen = pd.read_csv(FEATURE_TABLES[survey], dtype={'object_id': str}).set_index('object_id')
        preds = pd.read_csv(PRED_TABLES[survey], dtype={'object_id': str}).set_index('object_id')
        feats = {cf: {} for cf in COUNTERFACTUALS[survey]}
        max_feat_diff = 0.0
        for cid, obs, meta, _ in gen(set(frozen.index)):
            if cid == 'inputs':
                continue
            base = ex.features(cid, obs)
            max_feat_diff = max(max_feat_diff, max(abs(base[f] - frozen.at[cid, f]) for f in FEATURES))
            rows, info = builder(cid, obs, ex, base)
            for cf, r in rows.items():
                feats[cf][cid] = r
            audit_objects.append({'survey': survey, 'object_id': cid, **info})
        if max_feat_diff > 1e-12:
            raise RuntimeError(f'{survey}: recomputed features differ from frozen table by {max_feat_diff}')
        ids = sorted(feats['baseline'])
        y = preds.loc[ids, 'y_true_Ia'].to_numpy(int)
        probs = {}
        for cf in COUNTERFACTUALS[survey]:
            df = pd.DataFrame.from_dict(feats[cf], orient='index').loc[ids, FEATURES]
            probs[cf] = probabilities(booster, df, config)
        base_diff = float(np.max(np.abs(probs['baseline'] - preds.loc[ids, 'probability_Ia'].to_numpy(float))))
        checks[survey] = {'recomputed_feature_max_abs_difference': max_feat_diff,
                          'baseline_probability_max_abs_difference': base_diff}
        if base_diff > 1e-6:
            raise RuntimeError(f'{survey}: baseline probabilities differ from archived by {base_diff}')

        outcome = preds.loc[ids, 'y_true_Ia'].map({1: 'Ia', 0: 'CC'}).to_numpy() + ' ' + np.where(
            probs['baseline'] >= THRESHOLD, 'pred-Ia', 'pred-nonIa')
        for cf in COUNTERFACTUALS[survey]:
            p, p0 = probs[cf], probs['baseline']
            metric_rows.append({'survey': survey, 'counterfactual': cf, **metrics(y, p)})
            for j, cid in enumerate(ids):
                long_rows.append({'survey': survey, 'object_id': cid, 'counterfactual': cf, 'y_true_Ia': int(y[j]),
                                  'baseline_group': outcome[j], 'probability_Ia': p[j], 'delta_vs_baseline': p[j] - p0[j],
                                  **{f: feats[cf][cid][f] for f in FEATURES}})
            for grp in sorted(set(outcome)):
                m = outcome == grp
                summary_rows.append({
                    'survey': survey, 'counterfactual': cf, 'baseline_group': grp, 'n': int(m.sum()),
                    'median_probability': float(np.median(p[m])), 'median_delta': float(np.median(p[m] - p0[m])),
                    'frac_increased': float(np.mean(p[m] > p0[m] + 1e-12)),
                    'frac_decreased': float(np.mean(p[m] < p0[m] - 1e-12)),
                    'n_crossing_to_pred_Ia': int(((p0[m] < THRESHOLD) & (p[m] >= THRESHOLD)).sum()),
                    'n_crossing_to_pred_nonIa': int(((p0[m] >= THRESHOLD) & (p[m] < THRESHOLD)).sum()),
                })

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    outputs = {'predictions': out / 'counterfactual_predictions.csv', 'summary': out / 'counterfactual_group_summary.csv',
               'metrics': out / 'counterfactual_metrics.csv', 'objects': out / 'counterfactual_object_audit.csv'}
    pd.DataFrame(long_rows).to_csv(outputs['predictions'], index=False, float_format='%.10g')
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(outputs['summary'], index=False, float_format='%.6g')
    met = pd.DataFrame(metric_rows)
    met.to_csv(outputs['metrics'], index=False, float_format='%.6g')
    objaud = pd.DataFrame(audit_objects)
    objaud.to_csv(outputs['objects'], index=False)
    audit = {
        'stage': '9H frozen-model sensitivity to observing-process counterfactuals',
        'status': 'diagnostic; exploratory (target labels previously examined); not a correction',
        'model_retrained': False, 'preprocessing_refitted': False, 'threshold': THRESHOLD,
        'counterfactual_inputs_use_labels': False, 'counterfactual_inputs_use_peakmjd_or_redshift': False,
        'reproduction_checks': checks, 'des_like_offsets_days': DES_LIKE_OFFSETS_DAYS,
        'season_gap_days': SEASON_GAP_DAYS,
        'sdss_objects_with_all_bands_at_r_peak_epoch': int(objaud.loc[objaud.survey == 'SDSS', 'all_same_epoch_bands_observed'].sum()),
        'des_single_season_fallback_to_baseline': int((objaud.loc[objaud.survey == 'DES', 'single_season_all_bands'] == False).sum()),  # noqa: E712
        'model_sha256': EXPECTED_SHA256,
        'outputs_sha256': {str(p): sha256(p) for p in outputs.values()},
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'xgboost': xgb.__version__},
    }
    (out / 'sensitivity_audit.json').write_text(json.dumps(audit, indent=2) + '\n')

    pd.set_option('display.width', 220)
    print('Reproduction checks:', json.dumps(checks))
    print('\nMetrics (diagnostic):\n', met.round(3).to_string(index=False))
    print('\nGroup summary:\n', summary.round(3).to_string(index=False))
    print(f"\nSDSS objects with all bands at r-max epoch: {audit['sdss_objects_with_all_bands_at_r_peak_epoch']}/366;"
          f" DES single-season fallbacks: {audit['des_single_season_fallback_to_baseline']}")


if __name__ == '__main__':
    main()
