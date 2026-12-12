#!/usr/bin/env python3
"""Gate G0: show that the 16 historical features do not depend on event metadata.

The DES and SDSS adapters pass fixed placeholder metadata (survey='SPCC', sim_type='Ia',
sim_z=0.1, ra=decl=mwebv=0) to the historical extractor because its event schema requires them.
This script perturbs every metadata field and requires the 16 model features to be
bit-identical (compared as IEEE-754 bit patterns) to the placeholder baseline.

Objects tested:
- all 185 DES and 366 SDSS-II cohort objects, with observations selected exactly as in the
  adapters (via the Stage 9G ``des_events``/``sdss_events`` mirrors);
- a fixed, label-blind sample of SPCC raw events (every 20th file in sorted order), with their
  own metadata perturbed.

Also recorded:
- a static AST inventory of which event attributes ``extract_native_features`` reads, and
- whether the placeholder baseline reproduces the committed DES/SDSS feature tables exactly.

The extractor is imported from the repository copy of ``feature_pipeline`` (verified identical to
the external backup by validate_historical_extractor_provenance.py). No classifier is executed;
no labels are read.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import platform
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import feature_pipeline  # noqa: E402
from feature_pipeline.extraction.spcc_features import extract_native_features  # noqa: E402
from feature_pipeline.loaders.spcc_raw import iter_spcc_files, load_spcc_raw_event  # noqa: E402
from feature_pipeline.policies import KEY_TYPES  # noqa: E402
from feature_pipeline.schemas import SPCCRawEvent, SPCCRawObservation  # noqa: E402
from extract_des_historical_tier1 import FEATURES  # noqa: E402
from validate_historical_tier1_adapter import prepare_observations  # noqa: E402
from trace_historical_tier1_light_curves import des_events, sdss_events  # noqa: E402

OUTPUT = REPO / 'phase3_real_survey/results/historical_tier1_diagnostics/g0_integrity'
DES_TABLE = REPO / 'phase3_real_survey/results/historical_tier1_des/des_historical_tier1_16.csv'
SDSS_TABLE = REPO / 'phase3_real_survey/results/historical_tier1_sdss/sdss_historical_tier1_16.csv'
SPCC_RAW_GLOB = str(REPO / 'data/spcc/raw/DES_SN*.DAT')
SPCC_STRIDE = 20

PLACEHOLDER = dict(survey='SPCC', sn_type=None, sim_type='Ia', sim_z=0.1, ra=0.0, decl=0.0, mwebv=0.0,
                   hostid=None, hostz=None, spec=None)

# Each variant overrides some metadata fields. All sim_type values accepted by the extractor
# (KEY_TYPES) are included; unknown values are tested separately as interface failures.
VARIANTS = (
    [{'sim_type': t} for t in KEY_TYPES]
    + [{'sim_z': z} for z in (0.0, 0.05, 0.3, 0.75, 1.5, -1.0, float('nan'), None)]
    + [{'survey': s} for s in ('DES', 'SDSS', 'SDSS-II', 'DES-SN5YR', None, '')]
    + [{'snid': 0}, {'snid': -1}, {'snid': 10**12}]
    + [{'sn_type': 1}, {'sn_type': 120}, {'sn_type': 0}]
    + [{'ra': 52.5, 'decl': -27.5}, {'ra': 359.9, 'decl': 89.9}, {'ra': float('nan'), 'decl': float('nan')}]
    + [{'mwebv': 0.5}, {'mwebv': float('nan')}]
    + [{'hostid': 12345, 'hostz': (0.2, 0.01), 'spec': (0.2, 0.001)}]
    + [{'sim_type': 'II', 'sim_z': 1.2, 'survey': 'DES', 'ra': 10.0, 'decl': 10.0, 'mwebv': 0.1,
        'snid': 7, 'sn_type': 29, 'hostz': (1.2, 0.1), 'spec': (1.2, 0.01)}]
)
UNKNOWN_SIM_TYPES = (None, 'CC', 'Ia?', '')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def feature_bits(event) -> np.ndarray:
    out = extract_native_features(event)
    return np.array([out[name] for name in FEATURES], dtype=np.float64).view(np.uint64)


def describe(variant: dict) -> str:
    return json.dumps({k: 'nan' if isinstance(v, float) and math.isnan(v) else v for k, v in variant.items()},
                      default=str)


def static_attribute_inventory() -> dict:
    import feature_pipeline.extraction.spcc_features as module
    tree = ast.parse(Path(module.__file__).read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'extract_native_features')
    attrs = sorted({n.attr for n in ast.walk(func)
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'event'})
    # Where do the metadata attributes flow? They are written only to non-model dict keys.
    sinks = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                for sub in ast.walk(value):
                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == 'event':
                        sinks.setdefault(sub.attr, []).append(getattr(key, 'value', None))
    return {'event_attributes_read': attrs, 'dict_keys_receiving_event_attributes': sinks,
            'model_features_receiving_metadata': sorted({k for ks in sinks.values() for k in ks if k in FEATURES}),
            'note': 'reconstruct_bandwise_grid and normalize_event_observations read only event.observations'}


def run_object(base_event, label: str, results: dict) -> None:
    base = feature_bits(base_event)
    for variant in VARIANTS:
        key = describe(variant)
        bucket = results.setdefault(key, {'tested': 0, 'identical': 0, 'differing_objects': []})
        bucket['tested'] += 1
        if np.array_equal(feature_bits(replace(base_event, **variant)), base):
            bucket['identical'] += 1
        elif len(bucket['differing_objects']) < 10:
            bucket['differing_objects'].append(label)


def unknown_type_behaviour(event) -> dict:
    out = {}
    for value in UNKNOWN_SIM_TYPES:
        try:
            extract_native_features(replace(event, sim_type=value))
            out[repr(value)] = 'accepted'
        except Exception as exc:  # noqa: BLE001 — record the interface behaviour
            out[repr(value)] = f'{type(exc).__name__}: {exc}'
    return out


def survey_block(name: str, generator, table: Path) -> tuple[dict, dict]:
    import pandas as pd
    committed = pd.read_csv(table, dtype={'object_id': str}, float_precision='round_trip').set_index('object_id')
    results, n, reproduced, example = {}, 0, 0, None
    for cid, obs, _meta, _counts in generator:
        if cid == 'inputs':
            continue
        cleaned = prepare_observations([SPCCRawObservation(mjd=m, band=b, flux=f, flux_err=e) for m, b, f, e in obs])
        event = SPCCRawEvent(snid=int(cid), observations=cleaned, **PLACEHOLDER)
        n += 1
        base = feature_bits(event)
        ref = committed.loc[cid, FEATURES].to_numpy(dtype=np.float64).view(np.uint64)
        reproduced += int(np.array_equal(base, ref))
        run_object(event, f'{name}:{cid}', results)
        example = example or event
    summary = {'objects': n, 'baseline_reproduces_committed_table_bitwise': reproduced,
               'committed_table': str(table.relative_to(REPO)), 'committed_table_sha256': sha256(table),
               'unknown_sim_type_behaviour': unknown_type_behaviour(example)}
    return summary, results


def spcc_block() -> tuple[dict, dict]:
    files = iter_spcc_files(SPCC_RAW_GLOB)[::SPCC_STRIDE]
    results, n = {}, 0
    for path in files:
        raw = load_spcc_raw_event(path)
        # Same numerical preparation as the historical clean_event (sort, finite filter).
        event = replace(raw, observations=prepare_observations(raw.observations))
        if event.sim_type not in KEY_TYPES or not event.observations:
            continue
        # Baseline is the event's own SPCC metadata; variants overwrite it.
        run_object(event, f'SPCC:{event.snid}', results)
        # Also compare own metadata vs the adapters' placeholder metadata.
        key = '{"own SPCC metadata -> adapter placeholder": true}'
        bucket = results.setdefault(key, {'tested': 0, 'identical': 0, 'differing_objects': []})
        bucket['tested'] += 1
        if np.array_equal(feature_bits(replace(event, **PLACEHOLDER)), feature_bits(event)):
            bucket['identical'] += 1
        n += 1
    return {'objects': n, 'selection': f'every {SPCC_STRIDE}th sorted raw file (label-blind)',
            'raw_glob': SPCC_RAW_GLOB}, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()

    if not Path(feature_pipeline.__file__).resolve().is_relative_to(REPO):
        raise AssertionError(f'feature_pipeline not imported from repo: {feature_pipeline.__file__}')

    des_ids = set(__import__('pandas').read_csv(DES_TABLE, dtype={'object_id': str}).object_id)
    sdss_ids = set(__import__('pandas').read_csv(SDSS_TABLE, dtype={'object_id': str}).object_id)
    blocks = {}
    blocks['DES'] = survey_block('DES', des_events(des_ids), DES_TABLE)
    blocks['SDSS'] = survey_block('SDSS', sdss_events(sdss_ids), SDSS_TABLE)
    blocks['SPCC'] = spcc_block()

    total_tests = sum(b['tested'] for _, res in blocks.values() for b in res.values())
    total_identical = sum(b['identical'] for _, res in blocks.values() for b in res.values())
    inventory = static_attribute_inventory()
    passed = (total_tests == total_identical and not inventory['model_features_receiving_metadata']
              and blocks['DES'][0]['baseline_reproduces_committed_table_bitwise'] == 185
              and blocks['SDSS'][0]['baseline_reproduces_committed_table_bitwise'] == 366)
    import pandas
    audit = {
        'stage': 'G0 placeholder-metadata independence',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'classifier_executed': False, 'threshold_tuned': False, 'labels_used': False,
        'feature_pipeline_module': feature_pipeline.__file__,
        'features': FEATURES, 'placeholder_metadata': PLACEHOLDER,
        'n_variants_per_object': len(VARIANTS),
        'static_inventory': inventory,
        'surveys': {k: {'summary': s, 'variants': r} for k, (s, r) in blocks.items()},
        'total_object_variant_tests': total_tests, 'total_bit_identical': total_identical,
        'pass': passed,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pandas.__version__},
        'script_sha256': sha256(Path(__file__)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'placeholder_metadata_independence_audit.json'
    path.write_text(json.dumps(audit, indent=2, default=str) + '\n')
    print(json.dumps({
        'objects': {k: s['objects'] for k, (s, _) in blocks.items()},
        'baseline_reproduces_committed': {k: blocks[k][0]['baseline_reproduces_committed_table_bitwise'] for k in ('DES', 'SDSS')},
        'variants_per_object': len(VARIANTS),
        'tests': total_tests, 'bit_identical': total_identical,
        'event_attributes_read': inventory['event_attributes_read'],
        'model_features_receiving_metadata': inventory['model_features_receiving_metadata'],
        'unknown_sim_type': blocks['DES'][0]['unknown_sim_type_behaviour'],
        'pass': passed, 'audit': str(path.relative_to(REPO)),
    }, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == '__main__':
    main()
