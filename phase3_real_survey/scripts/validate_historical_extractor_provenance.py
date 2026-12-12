#!/usr/bin/env python3
"""Gate G0: verify that the historical Tier-1 extractor is reproducible from the repository alone.

Checks, in order:

1. Static provenance: per-file SHA-256 of every source file in the external backup
   ``feature_pipeline/`` and the in-repository ``feature_pipeline/`` (``__pycache__`` and
   ``.DS_Store`` excluded), plus whether each in-repo file is tracked by git and unmodified
   relative to HEAD.
2. Functional provenance, SPCC: rebuild the 21,319-row SPCC feature table from the raw SPCC
   ``DES_SN*.DAT`` files with the in-repo pipeline, and compare it bit-for-bit with the frozen
   ``data/processed/phase2_tier1_compact_baseline.csv`` (the table the frozen model was trained on).
3. Functional provenance, DES and SDSS: run the existing DES and SDSS adapters with
   ``--historical-root`` set to the repository (into a temporary directory) and compare the
   resulting 16-feature tables byte-for-byte with the committed tables.

No classifier is executed. No labels are used except the SPCC simulation type, which is part of
the frozen SPCC table being reproduced (label_name/label_id columns).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BACKUP = Path('/Volumes/AstroSSD/share/github/supernovae_classification.backup.20260510-200046')
SPCC_RAW_GLOB = 'data/spcc/raw/DES_SN*.DAT'
SPCC_FROZEN_TABLE = REPO / 'data/processed/phase2_tier1_compact_baseline.csv'
DES_TABLE = REPO / 'phase3_real_survey/results/historical_tier1_des/des_historical_tier1_16.csv'
SDSS_TABLE = REPO / 'phase3_real_survey/results/historical_tier1_sdss/sdss_historical_tier1_16.csv'
SCRIPTS = REPO / 'phase3_real_survey/scripts'
OUTPUT = REPO / 'phase3_real_survey/results/historical_tier1_diagnostics/g0_integrity'
PY = sys.executable

FEATURES = [
    'z_peak_flux', 'r_mean_flux', 'peak_color_g_minus_r', 'i_peak_flux', 'peak_color_r_minus_i',
    'peak_color_i_minus_z', 'g_mean_flux', 'r_peak_flux', 'z_std_flux', 'i_amplitude', 'i_std_flux',
    'time_span', 'z_time_of_peak', 'i_time_of_peak', 'r_time_of_peak', 'r_std_flux',
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def source_files(root: Path) -> dict[str, str]:
    out = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.name == '.DS_Store':
            continue
        out[str(path.relative_to(root))] = sha256(path)
    return out


def git(*args: str) -> str:
    return subprocess.run(['git', *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def static_comparison() -> dict:
    backup = source_files(BACKUP / 'feature_pipeline')
    repo = source_files(REPO / 'feature_pipeline')
    tracked = set(git('ls-files', 'feature_pipeline').split())
    dirty = set(line[3:] for line in git('status', '--porcelain', '--', 'feature_pipeline').splitlines())
    rows = []
    for name in sorted(set(backup) | set(repo)):
        repo_rel = f'feature_pipeline/{name}'
        rows.append({
            'file': name,
            'backup_sha256': backup.get(name),
            'repo_sha256': repo.get(name),
            'identical': backup.get(name) is not None and backup.get(name) == repo.get(name),
            'git_tracked': repo_rel in tracked,
            'git_clean': repo_rel not in dirty,
        })
    return {
        'files': rows,
        'n_backup_files': len(backup),
        'n_repo_files': len(repo),
        'all_identical': all(r['identical'] for r in rows),
        'all_tracked_and_clean': all(r['git_tracked'] and r['git_clean'] for r in rows),
        'git_head': git('rev-parse', 'HEAD').strip(),
    }


SPCC_WORKER = r'''
import sys, json
import numpy as np
root = sys.argv[1]; glob_pattern = sys.argv[2]; out = sys.argv[3]
sys.path.insert(0, root)
import feature_pipeline
from feature_pipeline.extraction.spcc_features import build_native_feature_rows
rows, summary = build_native_feature_rows(input_glob=glob_pattern)
features = json.loads(sys.argv[4])
np.savez(out,
         snid=np.array([r["snid"] for r in rows], dtype=np.int64),
         label_name=np.array([r["label_name"] for r in rows]),
         label_id=np.array([r["label_id"] for r in rows], dtype=np.int64),
         sim_z=np.array([r["sim_z"] for r in rows], dtype=np.float64),
         X=np.array([[r[f] for f in features] for r in rows], dtype=np.float64))
print(json.dumps({"module_file": feature_pipeline.__file__, "raw_file_count": summary["raw_file_count"],
                  "feature_row_count": summary["feature_row_count"],
                  "label_distribution": summary["label_distribution"]}))
'''


def spcc_functional(tmp: Path) -> dict:
    import pandas as pd

    out = tmp / 'spcc_repo_features.npz'
    proc = subprocess.run([PY, '-c', SPCC_WORKER, str(REPO), SPCC_RAW_GLOB, str(out), json.dumps(FEATURES)],
                          cwd=REPO, check=True, capture_output=True, text=True)
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if not Path(info['module_file']).resolve().is_relative_to(REPO.resolve()):
        raise AssertionError(f'feature_pipeline imported from outside the repository: {info["module_file"]}')
    rebuilt = np.load(out)
    # round_trip parsing: pandas' default fast float parser can be off by 1 ulp, which would
    # mask exact equality. The CSV stores Python repr() floats, which round-trip exactly.
    frozen = pd.read_csv(SPCC_FROZEN_TABLE, float_precision='round_trip')
    order = np.argsort(rebuilt['snid'], kind='stable')
    frozen_sorted = frozen.sort_values('snid', kind='stable').reset_index(drop=True)
    same_ids = np.array_equal(rebuilt['snid'][order], frozen_sorted['snid'].to_numpy(dtype=np.int64))
    same_row_order = np.array_equal(rebuilt['snid'], frozen['snid'].to_numpy(dtype=np.int64))
    result = {
        'repo_module_file': info['module_file'],
        'raw_glob': SPCC_RAW_GLOB,
        'raw_file_count': info['raw_file_count'],
        'rebuilt_rows': info['feature_row_count'],
        'frozen_rows': int(len(frozen)),
        'frozen_table_sha256': sha256(SPCC_FROZEN_TABLE),
        'rebuilt_label_distribution': info['label_distribution'],
        'same_object_ids': bool(same_ids),
        'same_row_order': bool(same_row_order),
    }
    if not same_ids:
        result['bit_identical_features'] = False
        return result
    X_new = rebuilt['X'][order]
    X_old = frozen_sorted[FEATURES].to_numpy(dtype=np.float64)
    per_feature = {}
    for j, name in enumerate(FEATURES):
        a, b = X_new[:, j], X_old[:, j]
        per_feature[name] = {
            'bit_identical': bool(np.array_equal(a.view(np.uint64), b.view(np.uint64))),
            'max_abs_diff': float(np.max(np.abs(a - b))),
        }
    result['per_feature'] = per_feature
    result['bit_identical_features'] = all(v['bit_identical'] for v in per_feature.values())
    result['labels_identical'] = bool(
        np.array_equal(rebuilt['label_id'][order], frozen_sorted['label_id'].to_numpy(dtype=np.int64))
        and (rebuilt['label_name'][order] == frozen_sorted['label_name'].to_numpy(dtype=str)).all())
    result['sim_z_identical'] = bool(np.array_equal(rebuilt['sim_z'][order],
                                                    frozen_sorted['sim_z'].to_numpy(dtype=np.float64)))
    return result


def adapter_functional(tmp: Path) -> dict:
    out = {}
    for survey, script, table, name in [
        ('DES', 'extract_des_historical_tier1.py', DES_TABLE, 'des_historical_tier1_16.csv'),
        ('SDSS', 'extract_sdss_historical_tier1.py', SDSS_TABLE, 'sdss_historical_tier1_16.csv'),
    ]:
        target = tmp / survey.lower()
        proc = subprocess.run([PY, str(SCRIPTS / script), '--historical-root', str(REPO), '--output-dir', str(target)],
                              cwd=REPO, capture_output=True, text=True)
        produced = target / name
        out[survey] = {
            'script': f'phase3_real_survey/scripts/{script}',
            'returncode': proc.returncode,
            'stderr_tail': proc.stderr[-2000:],
            'committed_table': str(table.relative_to(REPO)),
            'committed_sha256': sha256(table),
            'rebuilt_sha256': sha256(produced) if produced.exists() else None,
        }
        out[survey]['byte_identical'] = out[survey]['rebuilt_sha256'] == out[survey]['committed_sha256']
        audit = target / 'extraction_audit.json'
        if audit.exists():
            out[survey]['rebuilt_historical_root'] = json.loads(audit.read_text()).get('historical_root')
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()

    static = static_comparison()
    with tempfile.TemporaryDirectory(prefix='g0_provenance_') as tmpdir:
        tmp = Path(tmpdir)
        spcc = spcc_functional(tmp)
        adapters = adapter_functional(tmp)

    passed = bool(static['all_identical'] and static['all_tracked_and_clean']
                  and spcc['bit_identical_features'] and spcc.get('labels_identical')
                  and all(v['byte_identical'] for v in adapters.values()))
    import pandas, xgboost  # noqa: E401  (versions only)
    audit = {
        'stage': 'G0 historical extractor provenance',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'classifier_executed': False, 'threshold_tuned': False, 'labels_used_for_fitting': False,
        'backup_root': str(BACKUP), 'repo_root': str(REPO),
        'static_comparison': static,
        'spcc_functional': spcc,
        'adapter_functional': adapters,
        'pass': passed,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'pandas': pandas.__version__, 'xgboost': xgboost.__version__},
        'script_sha256': sha256(Path(__file__)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'extractor_provenance_audit.json'
    path.write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({
        'static_all_identical': static['all_identical'],
        'static_all_tracked_and_clean': static['all_tracked_and_clean'],
        'n_source_files': static['n_repo_files'],
        'spcc_rows': [spcc['rebuilt_rows'], spcc['frozen_rows']],
        'spcc_bit_identical': spcc['bit_identical_features'],
        'spcc_labels_identical': spcc.get('labels_identical'),
        'spcc_same_row_order': spcc['same_row_order'],
        'adapters_byte_identical': {k: v['byte_identical'] for k, v in adapters.items()},
        'pass': passed, 'audit': str(path.relative_to(REPO)),
    }, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == '__main__':
    main()
