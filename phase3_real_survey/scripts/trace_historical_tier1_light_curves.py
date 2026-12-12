#!/usr/bin/env python3
"""Stage 9G: trace Stage 9F feature associations back to individual light curves.

Run from repository root in astro-ml.

Diagnostic only. The frozen classifier is not loaded. The original DES-SN5YR and
SDSS-II photometry is re-read with the exact observation selection of the Stage 9C
and DES historical adapters, passed through the historical reconstruction, and the
16 features are recomputed and required to equal the frozen feature tables.

Per object it records what the features were built from:
  * redshift (REDSHIFT_HELIO etc., via the frozen cohort validator) and MWEBV;
  * the shared-grid structure: unique epochs, per-band observed entries, and the
    zero-filled fraction of each band (Stage 9A mechanism);
  * observed-only r mean flux, to measure the zero-fill dilution of r_mean_flux;
  * observing seasons, and whether band maxima fall on the first/last grid epoch;
  * the extractor's band maxima expressed as rest-frame phase relative to the
    release PEAKMJD, plus the observed rest-frame phase coverage.

PEAKMJD is a survey light-curve-fit product. It is used here only to describe
where the extractor's maxima fall; it never enters a feature or a correction.

Redshift control for SDSS Ia TP vs FN: redshift-binned tables, Spearman partial
correlations with probability_Ia given redshift, and nearest-redshift TP matching
for each FN (with replacement). All statistics are descriptive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.io import fits  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_primary_cohort as cohort_rules  # noqa: E402
from extract_des_historical_tier1 import DEFAULT_BACKUP, FEATURES, decode_band  # noqa: E402
from validate_historical_tier1_adapter import prepare_observations  # noqa: E402

BASE = Path('phase3_real_survey')
DES_ROOT = BASE / 'data/raw/des/DES-SN5YR-1.2/0_DATA/DES-SN5YR_DES'
FEATURE_TABLES = {
    'DES': BASE / 'results/historical_tier1_des/des_historical_tier1_16.csv',
    'SDSS': BASE / 'results/historical_tier1_sdss/sdss_historical_tier1_16.csv',
}
STAGE9F_OBJECTS = BASE / 'results/historical_tier1_diagnostics/stage9f/object_level_features.csv'
SPCC_TABLE = Path('data/processed/phase2_tier1_compact_baseline.csv')
DEFAULT_OUT = BASE / 'results/historical_tier1_diagnostics/stage9g'
BANDS = ('g', 'r', 'i', 'z')
SEASON_GAP_DAYS = 100.0
Z_BINS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
# Validated categorical slots 1-4 (dataviz reference palette); paired with markers.
BAND_STYLE = {'g': ('#257de0', 'o'), 'r': ('#f47230', 's'), 'i': ('#00b894', '^'), 'z': ('#f2a600', 'D')}
OUTCOME_STYLE = {'TP': ('#257de0', 'o'), 'FN': ('#f47230', 's')}
REFERENCE_GREY = '#9c9c9c'
TEXT_SECONDARY = '#666666'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def signed_log(x: float) -> float:
    return float(np.sign(x) * np.log10(1.0 + abs(x)))


def sdss_events(ids: set[str]):
    """Mirror extract_sdss_historical_tier1.py observation selection exactly."""
    root = cohort_rules.SDSS_ROOT
    head_path = cohort_rules.find_first(root, ['SDSS_allCandidates+BOSS_HEAD.FITS', 'SDSS_allCandidates+BOSS_HEAD.FITS.gz'])
    phot_path = cohort_rules.find_first(root, ['SDSS_allCandidates+BOSS_PHOT.FITS', 'SDSS_allCandidates+BOSS_PHOT.FITS.gz'])
    with fits.open(head_path, memmap=True) as hh, fits.open(phot_path, memmap=True) as ph:
        head, phot = hh[1].data, ph[1].data
        hcols, pcols = list(hh[1].columns.names), list(ph[1].columns.names)
        ignore_map, ignore_audit = cohort_rules.build_ignore_map(head, hcols, phot, pcols)
        if ignore_audit['applied'] != 149 or ignore_audit['ambiguous'] or ignore_audit['unmatched_present']:
            raise RuntimeError(f'SDSS IGNORE mapping differs from Stage 9C: {ignore_audit}')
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
            structural = keep & np.isfinite(mjd) & np.isfinite(flux) & np.isfinite(ferr) & (ferr > 0)
            mask = structural & np.isin(bands, list(BANDS))
            obs = [(float(mjd[j]), str(bands[j]), float(flux[j]), float(ferr[j])) for j in np.flatnonzero(mask)]
            z, _ = cohort_rules.get_redshift(hrow, hcols)
            yield cid, obs, {'redshift': z, 'mwebv': float(hrow['MWEBV']), 'peakmjd': float(hrow['PEAKMJD'])}, {
                'n_ignore_removed': int((~keep).sum()),
                'n_nonpositive_err_removed': int((keep & np.isfinite(ferr) & (ferr <= 0) & np.isin(bands, list(BANDS))).sum()),
            }
    yield 'inputs', None, {'head': str(head_path), 'phot': str(phot_path)}, None


def des_events(ids: set[str]):
    """Mirror extract_des_historical_tier1.py observation selection exactly."""
    head_path, phot_path = DES_ROOT / 'DES-SN5YR_DES_HEAD.FITS.gz', DES_ROOT / 'DES-SN5YR_DES_PHOT.FITS.gz'
    with fits.open(head_path, memmap=False) as h:
        head = h[1].data.copy()
        hcols = list(h[1].columns.names)
    with fits.open(phot_path, memmap=False) as h:
        phot = h[1].data.copy()
    for hrow in head:
        cid = str(int(hrow['SNID']))
        if cid not in ids:
            continue
        rows = phot[int(hrow['PTROBS_MIN']) - 1:int(hrow['PTROBS_MAX'])]
        obs = [(float(r['MJD']), decode_band(r['BAND']), float(r['FLUXCAL']), float(r['FLUXCALERR']))
               for r in rows if decode_band(r['BAND']) in BANDS]
        z, _ = cohort_rules.get_redshift(hrow, hcols)
        yield cid, obs, {'redshift': z, 'mwebv': float(hrow['MWEBV']), 'peakmjd': float(hrow['PEAKMJD'])}, {
            'n_ignore_removed': 0, 'n_nonpositive_err_removed': 0}
    yield 'inputs', None, {'head': str(head_path), 'phot': str(phot_path)}, None


def trace_object(cid, raw_obs, meta, schemas, reconstruct, extract):
    SPCCRawEvent, SPCCRawObservation = schemas
    cleaned = prepare_observations([SPCCRawObservation(mjd=m, band=b, flux=f, flux_err=e) for m, b, f, e in raw_obs])
    event = SPCCRawEvent(survey='SPCC', snid=int(cid), sn_type=None, sim_type='Ia', sim_z=0.1, ra=0.0, decl=0.0,
                         mwebv=0.0, hostid=None, hostz=None, spec=None, observations=cleaned)
    feats = extract(event)
    artifact = reconstruct(event)
    grid = np.array(artifact.reconstructed_sequence, float)
    t0 = cleaned[0].mjd
    times = grid[:, 0]
    if not np.isclose(times[0], 0.0) or not np.isclose(times[-1] + t0, max(o.mjd for o in cleaned)):
        raise RuntimeError(f'{cid}: unexpected grid time origin (time_norm must be 1.0)')
    # Observed (time, band) cells, from the raw sequence; a zero-filled cell is absent here.
    raw_keys = {(row[0], row[1]) for row in artifact.raw_sequence}
    observed_cells = np.array([[(t, b) in raw_keys for b in BANDS] for t in times])
    keys = Counter((o.mjd, o.band) for o in cleaned)
    n_rows = len(times)
    z = meta['redshift']
    rec = {'object_id': cid, 'redshift': z, 'mwebv': meta['mwebv'], 'peakmjd': meta['peakmjd'],
           'first_mjd': t0, 'n_observations': len(cleaned), 'n_grid_epochs': n_rows,
           'n_duplicate_time_band_overwritten': int(sum(v - 1 for v in keys.values())),
           'n_nights': int(np.unique(np.floor([o.mjd for o in cleaned])).size)}
    gaps = np.diff(np.sort(times))
    rec['n_seasons'] = int(1 + np.sum(gaps > SEASON_GAP_DAYS))
    rec['frac_epochs_all_four_bands'] = float(np.mean(observed_cells.all(axis=1)))
    rec['peakmjd_in_window_days'] = meta['peakmjd'] - t0
    rec['first_obs_rest_phase'] = (t0 - meta['peakmjd']) / (1 + z)
    rec['last_obs_rest_phase'] = (t0 + times.max() - meta['peakmjd']) / (1 + z)
    for k, b in enumerate(BANDS):
        flux, err = grid[:, 1 + k], grid[:, 5 + k]
        observed = observed_cells[:, k]
        n_b = int(observed.sum())
        rec[f'{b}_n_observed'] = n_b
        rec[f'{b}_zero_fill_frac'] = 1.0 - n_b / n_rows
        ip = int(np.argmax(flux))
        rec[f'{b}_peak_snr'] = float(flux[ip] / err[ip]) if observed[ip] and err[ip] > 0 else np.nan
        rec[f'{b}_peak_is_zero_fill'] = bool(not observed[ip])
        rec[f'{b}_peak_at_first_epoch'] = bool(ip == 0)
        rec[f'{b}_peak_at_last_epoch'] = bool(ip == n_rows - 1)
        rec[f'{b}_peak_rest_phase'] = (t0 + times[ip] - meta['peakmjd']) / (1 + z)
        if b == 'r':
            rec['r_mean_flux_observed_only'] = signed_log(float(flux[observed].mean())) if n_b else np.nan
    # Same-epoch colours at the r-band maximum row (defined only where both bands were
    # observed at that exact epoch: SDSS drift-scan epochs; essentially never for DES).
    ir = int(np.argmax(grid[:, 2]))
    def same_epoch(ka, kb):
        if not (observed_cells[ir, ka] and observed_cells[ir, kb]):
            return np.nan
        return float(-2.5 * np.log10(max(grid[ir, 1 + ka], 1e-6) / max(grid[ir, 1 + kb], 1e-6)))
    rec['same_epoch_color_g_minus_r_at_r_peak'] = same_epoch(0, 1)
    rec['same_epoch_color_r_minus_i_at_r_peak'] = same_epoch(1, 2)
    rec['same_epoch_color_i_minus_z_at_r_peak'] = same_epoch(2, 3)
    for k, b in ((2, 'i'), (3, 'z')):
        rec[f'{b}_peak_excess_over_r_peak_epoch_sigma'] = (
            float((grid[:, 1 + k].max() - grid[ir, 1 + k]) / grid[ir, 5 + k])
            if observed_cells[ir, k] and grid[ir, 5 + k] > 0 else np.nan)
    rec['r_minus_i_peak_time_offset_days'] = feats['r_time_of_peak'] - feats['i_time_of_peak']
    rec['i_minus_z_peak_time_offset_days'] = feats['i_time_of_peak'] - feats['z_time_of_peak']
    lc = pd.DataFrame([(o.mjd, o.band, o.flux, o.flux_err) for o in cleaned], columns=['mjd', 'band', 'flux', 'flux_err'])
    return rec, {f: float(feats[f]) for f in FEATURES}, lc


def partial_spearman(x, y, covariate):
    rx, ry, rc = (stats.rankdata(v) for v in (x, y, covariate))
    res = [v - np.polyval(np.polyfit(rc, v, 1), rc) for v in (rx, ry)]
    return float(stats.pearsonr(*res).statistic)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--historical-root', type=Path, default=DEFAULT_BACKUP)
    ap.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    sys.path.insert(0, str(args.historical_root.resolve()))
    from feature_pipeline.extraction.spcc_features import extract_native_features
    from feature_pipeline.interpolation.spcc_native_reconstruct import reconstruct_bandwise_grid
    from feature_pipeline.schemas import SPCCRawEvent, SPCCRawObservation

    s9f = pd.read_csv(STAGE9F_OBJECTS, dtype={'object_id': str})
    base_cols = ['survey', 'object_id', 'SNTYPE', 'y_true_Ia', 'probability_Ia', 'y_pred_Ia', 'outcome']
    records, max_diff, input_paths, light_curves, removed = [], {}, {}, {}, {}
    for survey, gen in (('DES', des_events), ('SDSS', sdss_events)):
        frozen = pd.read_csv(FEATURE_TABLES[survey], dtype={'object_id': str}).set_index('object_id')
        ids = set(frozen.index)
        diffs, seen, rem = [], set(), Counter()
        for cid, obs, meta, extra in gen(ids):
            if cid == 'inputs':
                input_paths[survey] = meta
                continue
            rec, feats, lc = trace_object(cid, obs, meta, (SPCCRawEvent, SPCCRawObservation),
                                          reconstruct_bandwise_grid, extract_native_features)
            diffs.append(max(abs(feats[f] - frozen.at[cid, f]) for f in FEATURES))
            rec.update({'survey': survey, **extra})
            rem.update(extra)
            records.append(rec)
            light_curves[(survey, cid)] = lc
            seen.add(cid)
        if seen != ids:
            raise RuntimeError(f'{survey}: traced {len(seen)} of {len(ids)} cohort objects')
        max_diff[survey] = float(max(diffs))
        removed[survey] = dict(rem)
        if max_diff[survey] > 1e-12:
            raise RuntimeError(f'{survey}: recomputed features differ from frozen table by {max_diff[survey]}')

    trace = pd.DataFrame(records)
    obj = s9f[base_cols + FEATURES].merge(trace, on=['survey', 'object_id'], validate='one_to_one')
    if len(obj) != 551 or obj.redshift.isna().any():
        raise RuntimeError('Trace merge failed or missing redshift')
    if not obj.redshift.between(cohort_rules.Z_MIN, cohort_rules.Z_MAX).all():
        raise RuntimeError('Redshift outside frozen cohort support')
    obj['r_mean_flux_zero_fill_dilution'] = obj['r_mean_flux'] - obj['r_mean_flux_observed_only']
    obj['group'] = np.where(obj.y_true_Ia == 1, obj.survey + ' Ia', obj.survey + ' CC')
    obj.loc[(obj.survey == 'SDSS') & (obj.y_true_Ia == 1), 'group'] = 'SDSS Ia ' + obj.outcome
    obj.loc[(obj.survey == 'DES') & (obj.y_true_Ia == 1), 'group'] = 'DES Ia ' + obj.outcome

    metrics = ['redshift', 'mwebv', 'n_grid_epochs', 'n_nights', 'n_seasons', 'frac_epochs_all_four_bands',
               *[f'{b}_zero_fill_frac' for b in BANDS], 'r_mean_flux', 'r_mean_flux_observed_only',
               'r_mean_flux_zero_fill_dilution', 'first_obs_rest_phase', 'last_obs_rest_phase',
               *[f'{b}_peak_rest_phase' for b in BANDS], *[f'{b}_peak_snr' for b in BANDS],
               'r_minus_i_peak_time_offset_days', 'i_minus_z_peak_time_offset_days',
               'peak_color_r_minus_i', 'same_epoch_color_r_minus_i_at_r_peak',
               'peak_color_i_minus_z', 'same_epoch_color_i_minus_z_at_r_peak',
               'i_peak_excess_over_r_peak_epoch_sigma', 'z_peak_excess_over_r_peak_epoch_sigma', 'probability_Ia']
    flags = [*[f'{b}_peak_at_first_epoch' for b in BANDS], *[f'{b}_peak_at_last_epoch' for b in BANDS],
             *[f'{b}_peak_is_zero_fill' for b in BANDS]]
    order = ['DES Ia TP', 'DES Ia FN', 'DES CC', 'SDSS Ia TP', 'SDSS Ia FN', 'SDSS CC']
    summary = pd.concat([obj.groupby('group')[metrics].median().T,
                         obj.groupby('group')[flags].mean().T.rename(index=lambda x: f'fraction_{x}')])[order]
    summary.loc['n_objects'] = obj.group.value_counts()[order]

    sia = obj[(obj.survey == 'SDSS') & (obj.y_true_Ia == 1)].copy()
    sia['z_bin'] = pd.cut(sia.redshift, Z_BINS, include_lowest=True)
    zbin_rows = []
    for zb, g in sia.groupby('z_bin', observed=True):
        row = {'z_bin': str(zb), 'n': len(g), 'n_TP': int((g.outcome == 'TP').sum()), 'n_FN': int((g.outcome == 'FN').sum())}
        row['FN_fraction'] = row['n_FN'] / row['n']
        for m in ('probability_Ia', 'peak_color_r_minus_i', 'peak_color_i_minus_z', 'r_peak_rest_phase',
                  'i_peak_rest_phase', 'r_peak_flux', 'r_mean_flux'):
            for oc in ('TP', 'FN'):
                vals = g.loc[g.outcome == oc, m]
                row[f'{m}_median_{oc}'] = float(vals.median()) if len(vals) else np.nan
        zbin_rows.append(row)
    zbins = pd.DataFrame(zbin_rows)

    cands = [*FEATURES, 'mwebv', 'first_obs_rest_phase', *[f'{b}_peak_rest_phase' for b in BANDS],
             *[f'{b}_peak_snr' for b in BANDS], *[f'{b}_zero_fill_frac' for b in BANDS], 'n_grid_epochs',
             'same_epoch_color_g_minus_r_at_r_peak', 'same_epoch_color_r_minus_i_at_r_peak',
             'same_epoch_color_i_minus_z_at_r_peak', 'i_peak_excess_over_r_peak_epoch_sigma',
             'z_peak_excess_over_r_peak_epoch_sigma']
    def corr_row(v):
        g = sia[[v, 'probability_Ia', 'redshift']].dropna()
        return {'variable': v, 'n': len(g),
                'spearman_with_probability': float(stats.spearmanr(g[v], g.probability_Ia).statistic),
                'spearman_with_redshift': float(stats.spearmanr(g[v], g.redshift).statistic),
                'partial_spearman_with_probability_given_redshift': partial_spearman(
                    g[v].to_numpy(float), g.probability_Ia.to_numpy(float), g.redshift.to_numpy(float))}
    partial = pd.DataFrame([corr_row(v) for v in cands]).sort_values('partial_spearman_with_probability_given_redshift', key=abs, ascending=False)
    z_prob = float(stats.spearmanr(sia.redshift, sia.probability_Ia).statistic)

    tp, fn = sia[sia.outcome == 'TP'].reset_index(drop=True), sia[sia.outcome == 'FN'].reset_index(drop=True)
    match_idx = np.abs(fn.redshift.to_numpy()[:, None] - tp.redshift.to_numpy()[None, :]).argmin(axis=1)
    matched = pd.DataFrame({'variable': cands + ['redshift']})
    paired = {v: fn[v].to_numpy(float) - tp[v].to_numpy(float)[match_idx] for v in matched.variable}
    paired = {v: d[np.isfinite(d)] for v, d in paired.items()}
    matched['n_pairs'] = [int(paired[v].size) for v in matched.variable]
    matched['median_FN_minus_matched_TP'] = [float(np.median(paired[v])) for v in matched.variable]
    matched['frac_FN_greater'] = [float(np.mean(paired[v] > 0)) for v in matched.variable]
    matched['wilcoxon_p'] = [float(stats.wilcoxon(paired[v]).pvalue) if np.any(paired[v] != 0) else 1.0
                             for v in matched.variable]
    matched['max_abs_redshift_mismatch'] = float(np.max(np.abs(paired['redshift'])))

    out = args.output_dir
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    outputs = {
        'objects': out / 'object_trace.csv',
        'group_summary': out / 'trace_group_medians.csv',
        'sdss_ia_redshift_bins': out / 'sdss_ia_redshift_bins.csv',
        'sdss_ia_partial_correlations': out / 'sdss_ia_partial_correlations.csv',
        'sdss_ia_redshift_matched': out / 'sdss_ia_redshift_matched_fn_vs_tp.csv',
    }
    obj.to_csv(outputs['objects'], index=False, float_format='%.10g')
    summary.to_csv(outputs['group_summary'], float_format='%.6g')
    zbins.to_csv(outputs['sdss_ia_redshift_bins'], index=False, float_format='%.6g')
    partial.to_csv(outputs['sdss_ia_partial_correlations'], index=False, float_format='%.6g')
    matched.to_csv(outputs['sdss_ia_redshift_matched'], index=False, float_format='%.6g')

    spcc = pd.read_csv(SPCC_TABLE)
    spcc_ia = spcc[(spcc.label_name == 'Ia') & spcc.sim_z.between(0.05, 0.30)]
    figs = make_figures(obj, sia, tp, fn, match_idx, spcc_ia, light_curves, out / 'figures')

    audit = {
        'stage': '9G light-curve tracing of Stage 9F feature associations',
        'classifier_loaded': False, 'features_modified': False, 'threshold_tuned': False,
        'peakmjd_use': 'descriptive phase reference only; not a feature or correction',
        'recomputed_feature_max_abs_difference': max_diff,
        'observations_removed_before_extraction': removed,
        'season_gap_days': SEASON_GAP_DAYS,
        'sdss_ia_spearman_redshift_vs_probability': z_prob,
        'redshift_matching': {'n_FN': len(fn), 'n_TP_pool': len(tp), 'with_replacement': True,
                              'unique_TP_used': int(np.unique(match_idx).size)},
        'input_paths': input_paths,
        'input_sha256': {str(p): sha256(p) for p in (*FEATURE_TABLES.values(), STAGE9F_OBJECTS, SPCC_TABLE)},
        'outputs_sha256': {str(p): sha256(p) for p in [*outputs.values(), *figs]},
        'historical_root': str(args.historical_root.resolve()),
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': __import__('scipy').__version__,
                     'matplotlib': matplotlib.__version__},
    }
    (out / 'trace_audit.json').write_text(json.dumps(audit, indent=2) + '\n')

    pd.set_option('display.width', 220)
    print('Recomputed feature max |diff|:', max_diff)
    print('\nGroup medians:\n', summary.round(3).to_string())
    print(f'\nSDSS Ia Spearman(redshift, p_Ia) = {z_prob:.3f}')
    print('\nSDSS Ia by redshift bin:\n', zbins[['z_bin', 'n', 'n_TP', 'n_FN', 'FN_fraction',
          'peak_color_r_minus_i_median_TP', 'peak_color_r_minus_i_median_FN',
          'r_peak_rest_phase_median_TP', 'r_peak_rest_phase_median_FN']].round(3).to_string(index=False))
    print('\nPartial correlations (top 12):\n', partial.head(12).round(3).to_string(index=False))
    print('\nRedshift-matched FN - TP:\n', matched.round(3).to_string(index=False))
    print(f'\nWrote {len(outputs)} tables, {len(figs)} figures, trace_audit.json to {out}')


def style_axis(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#cccccc')
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.grid(True, color='#eeeeee', linewidth=0.6)
    ax.set_axisbelow(True)


def make_figures(obj, sia, tp, fn, match_idx, spcc_ia, light_curves, figdir: Path) -> list[Path]:
    paths = []
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelcolor': '#191919'})

    # 1. SDSS Ia features vs redshift, with redshift-matched SPCC Ia reference.
    panels = [('probability_Ia', 'Frozen-model P(Ia)', None), ('peak_color_r_minus_i', 'peak_color_r_minus_i', (-1.5, 1.5)),
              ('peak_color_i_minus_z', 'peak_color_i_minus_z', (-1.5, 1.5)),
              ('r_peak_rest_phase', 'r-band max, rest-frame phase (d)', (-20, 40))]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    for ax, (col, label, ylim) in zip(axes.flat, panels):
        style_axis(ax)
        if col in spcc_ia.columns:
            ax.scatter(spcc_ia.sim_z, spcc_ia[col], s=10, color=REFERENCE_GREY, alpha=0.35, linewidths=0,
                       label='SPCC Ia, 0.05–0.30 (training-domain reference)')
        for oc, (color, marker) in OUTCOME_STYLE.items():
            g = sia[sia.outcome == oc]
            ax.scatter(g.redshift, g[col], s=22, color=color, marker=marker, edgecolors='white', linewidths=0.6,
                       label=f'SDSS Ia {oc} (n={len(g)})')
        if col == 'probability_Ia':
            ax.axhline(0.5, color=TEXT_SECONDARY, linestyle='--', linewidth=1)
            ax.text(0.302, 0.5, 'threshold 0.5', color=TEXT_SECONDARY, fontsize=7, va='bottom', ha='right')
        ax.set_xlabel('Heliocentric redshift')
        ax.set_ylabel(label)
        if ylim:
            ax.set_ylim(*ylim)
            n_out = int((~sia[col].between(*ylim)).sum())
            ax.text(0.99, 0.02, f'{n_out} SDSS Ia outside axis range', transform=ax.transAxes,
                    color=TEXT_SECONDARY, fontsize=7, ha='right', va='bottom')
    handles, labels = axes.flat[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle('Stage 9G — SDSS-II Ia: missed (FN) vs caught (TP) against redshift', y=1.1, fontsize=10)
    p = figdir / 'sdss_ia_features_vs_redshift.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    paths.append(p)

    # 2. Zero-fill structure by survey and class.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    groups = ['DES Ia TP', 'DES Ia FN', 'DES CC', 'SDSS Ia TP', 'SDSS Ia FN', 'SDSS CC']
    ax = axes[0]
    style_axis(ax)
    x = np.arange(len(groups))
    w = 0.2
    for k, b in enumerate(BANDS):
        color, _ = BAND_STYLE[b]
        med = [obj.loc[obj.group == g, f'{b}_zero_fill_frac'].median() for g in groups]
        ax.bar(x + (k - 1.5) * w, med, width=w - 0.02, color=color, label=f'{b} band', edgecolor='white', linewidth=1)
    for gi, g in enumerate(groups):
        if obj.loc[obj.group == g, [f'{b}_zero_fill_frac' for b in BANDS]].median().max() == 0:
            ax.text(gi, 0.02, '0 in all\nbands', ha='center', va='bottom', fontsize=7, color=TEXT_SECONDARY)
    ax.set_xticks(x, [f'{g}\n(n={int((obj.group == g).sum())})' for g in groups], fontsize=7)
    ax.set_ylabel('Median fraction of grid epochs zero-filled')
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc='upper right')
    ax = axes[1]
    style_axis(ax)
    for survey, (color, marker) in zip(('DES', 'SDSS'), OUTCOME_STYLE.values()):
        g = obj[obj.survey == survey]
        ax.scatter(g.r_mean_flux_observed_only, g.r_mean_flux, s=16, color=color, marker=marker,
                   edgecolors='white', linewidths=0.5, label=f'{survey} (n={len(g)})')
    lim = [obj[['r_mean_flux', 'r_mean_flux_observed_only']].min().min(), obj[['r_mean_flux', 'r_mean_flux_observed_only']].max().max()]
    ax.plot(lim, lim, color=TEXT_SECONDARY, linewidth=1, linestyle='--')
    ax.text(lim[1], lim[1], 'no dilution', color=TEXT_SECONDARY, fontsize=7, ha='right', va='bottom')
    ax.set_xlabel('r mean flux, observed epochs only (signed log10)')
    ax.set_ylabel('r_mean_flux as extracted (zero-filled grid)')
    ax.legend(frameon=False, fontsize=7)
    fig.suptitle('Stage 9G — shared-grid zero-filling by survey and class', fontsize=10)
    p = figdir / 'zero_fill_structure.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    paths.append(p)

    # 3. Extractor (per-band maxima) vs same-epoch colours for SDSS Ia.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    for ax, (b1, b2) in zip(axes, (('r', 'i'), ('i', 'z'))):
        style_axis(ax)
        for oc, (color, marker) in OUTCOME_STYLE.items():
            g = sia[sia.outcome == oc]
            ax.scatter(g[f'same_epoch_color_{b1}_minus_{b2}_at_r_peak'], g[f'peak_color_{b1}_minus_{b2}'], s=20,
                       color=color, marker=marker, edgecolors='white', linewidths=0.5, label=f'SDSS Ia {oc} (n={len(g)})')
        lo, hi = -1.6, 1.6
        ax.plot([lo, hi], [lo, hi], color=TEXT_SECONDARY, linestyle='--', linewidth=1)
        ax.text(hi, hi, 'equal', color=TEXT_SECONDARY, fontsize=7, ha='right', va='bottom')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f'{b1}−{b2} at the r-band-maximum epoch (same exposure)')
        ax.set_ylabel(f'peak_color_{b1}_minus_{b2} (independent band maxima)')
    axes[0].legend(frameon=False, fontsize=7, loc='upper left')
    fig.suptitle('Stage 9G — SDSS-II Ia: extractor colour vs same-epoch colour', fontsize=10)
    p = figdir / 'sdss_ia_async_vs_same_epoch_colours.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    paths.append(p)

    # 4. Redshift-matched SDSS Ia FN/TP light-curve pairs at FN redshift quartiles.
    picks = []
    for q in (0.2, 0.5, 0.8):
        i = int(np.argsort(fn.redshift.to_numpy())[int(q * (len(fn) - 1))])
        picks.append((fn.iloc[i], tp.iloc[match_idx[i]]))
    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 3.2 * len(picks)), constrained_layout=True, sharex=False)
    for r, (f_row, t_row) in enumerate(picks):
        for c, row in enumerate((t_row, f_row)):
            ax = axes[r, c]
            style_axis(ax)
            lc = light_curves[('SDSS', row.object_id)]
            for b in BANDS:
                color, marker = BAND_STYLE[b]
                d = lc[lc.band == b]
                ax.errorbar(d.mjd - row.peakmjd, d.flux, yerr=d.flux_err, fmt=marker, ms=4, color=color,
                            ecolor=color, elinewidth=0.6, alpha=0.9, label=f'{b}')
                tpk = row[f'{b}_peak_rest_phase'] * (1 + row.redshift)
                ax.axvline(tpk, color=color, linewidth=0.8, alpha=0.6)
            ax.axvline(0, color='#191919', linewidth=1, linestyle=':')
            span = lc.flux.max() - lc.flux.min()
            ax.set_ylim(lc.flux.min() - 0.12 * span, lc.flux.max() + 0.12 * span)  # error bars may be clipped
            ax.axhline(0, color='#cccccc', linewidth=0.8)
            ax.set_title(f'SDSS {row.object_id}  {row.outcome}  z={row.redshift:.3f}  P(Ia)={row.probability_Ia:.2f}\n'
                         f'r−i={row.peak_color_r_minus_i:.2f}  i−z={row.peak_color_i_minus_z:.2f}  '
                         f'r max at rest phase {row.r_peak_rest_phase:+.1f} d', fontsize=8, color='#191919')
            ax.set_xlabel('MJD − PEAKMJD (observed days)')
            ax.set_ylabel('FLUXCAL')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, [f'{lb} band' for lb in labels], loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle('Stage 9G — redshift-matched SDSS Ia: caught (left) vs missed (right). '
                 'Vertical lines: extractor band maxima; dotted: release PEAKMJD', fontsize=9)
    p = figdir / 'sdss_ia_matched_light_curves.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    paths.append(p)
    return paths


if __name__ == '__main__':
    main()
