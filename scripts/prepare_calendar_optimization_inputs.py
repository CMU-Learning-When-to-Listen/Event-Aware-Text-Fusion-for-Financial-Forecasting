#!/usr/bin/env python3
"""Prepare and verify private fit/select arrays; does not run or score a campaign."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import exchange_calendars
import torch
from data.decision_price_endpoints import load_calendar_prices, PRICE_SHA256
from scripts.run_calendar_optimization import build_screen_folds, fit_scales, RECIPES, SETTINGS, MICROBATCH

FIELDS = ('history', 'returns', 'anchors', 'times', 'used_bar_mask', 'past_minutes')
SOURCES = ('data/decision_price_endpoints.py', 'data/dense_price_endpoints.py',
           'scripts/run_calendar_optimization.py', 'scripts/run_calendar_clock_pair.py',
           'scripts/score_calendar_optimization.py', 'scripts/prepare_calendar_optimization_inputs.py',
           'model/prediction_token_transformer.py')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def contract():
    return {'identity': 'calendar-optimization-fresh-input-v1', 'clock': 'decision',
            'cohort_id': 'SPX-PX6-CAL-GRID5-DEC-v1', 'price_sha256': PRICE_SHA256,
            'fit_end': '2016-01-01', 'select_end': '2018-01-01',
            'architecture': 'none+Transformer128x4~none~none', 'settings': dict(SETTINGS),
            'recipes': RECIPES, 'microbatch': MICROBATCH,
            'sources': {name: sha(ROOT / name) for name in SOURCES}}


def prepare(out, folds, audit, cleaning, expected_contract):
    """Create once; an incomplete directory is intentionally never reused."""
    out.mkdir(parents=True, exist_ok=False)
    arrays = {}
    for name in ('fit', 'select'):
        arrays[name] = {}
        for field in FIELDS:
            a = np.asarray(getattr(folds[name], field))
            path = out / f'{name}-{field}.npy'
            with path.open('xb') as f:
                np.save(f, a, allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            arrays[name][field] = {'sha256': sha(path), 'shape': list(a.shape), 'dtype': str(a.dtype)}
    # Compute from the serialized representation that every consumer will load.
    from types import SimpleNamespace
    saved_fit = SimpleNamespace(history=np.load(out / 'fit-history.npy', mmap_mode='r'),
                                returns=np.load(out / 'fit-returns.npy', mmap_mode='r'))
    input_scale, target_scale = fit_scales(saved_fit)
    manifest = {'schema': 1, 'contract': expected_contract, 'arrays': arrays,
                'audit': audit, 'cleaning': cleaning,
                'scales': {'input': input_scale, 'targets': target_scale.tolist(),
                           'median': np.median(saved_fit.returns, axis=0).tolist()},
                'parser': 'pandas.read_csv date parsed; OHLC strings then pandas.to_numeric after time/calendar filter; chunksize 50000',
                'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                                'numpy': np.__version__, 'pandas': pd.__version__,
                                'exchange_calendars': exchange_calendars.__version__, 'torch': torch.__version__}}
    path = out / 'manifest.json'
    with path.open('x') as f:
        json.dump(manifest, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    return sha(path)


def validate(out, expected_manifest_sha256, expected_contract):
    """Verify external manifest pin, exact contract, files, support, scales and sample alignment."""
    path = out / 'manifest.json'
    if sha(path) != expected_manifest_sha256:
        raise ValueError('manifest hash mismatch')
    m = json.loads(path.read_text())
    if m['schema'] != 1 or m['contract'] != expected_contract:
        raise ValueError('configuration mismatch')
    arrays = {}
    for name in ('fit', 'select'):
        arrays[name] = {}
        if set(m['arrays'][name]) != set(FIELDS):
            raise ValueError('array field mismatch')
        for field in FIELDS:
            p = out / f'{name}-{field}.npy'; meta = m['arrays'][name][field]
            if sha(p) != meta['sha256']:
                raise ValueError(f'{name} {field} hash mismatch')
            a = np.load(p, mmap_mode='r', allow_pickle=False)
            if list(a.shape) != meta['shape'] or str(a.dtype) != meta['dtype']:
                raise ValueError(f'{name} {field} schema mismatch')
            arrays[name][field] = a
        a = arrays[name]; n = len(a['anchors'])
        if (n == 0 or a['history'].shape != (n, 4, 35) or a['returns'].shape != (n, 6)
                or a['times'].shape != (n,) or a['past_minutes'].shape != (n, 35)
                or a['used_bar_mask'].ndim != 1 or a['used_bar_mask'].dtype != np.bool_
                or m['audit']['folds'][name]['retained_windows'] != n
                or np.any(np.diff(a['anchors']) <= 0) or np.any(np.diff(a['times']) <= np.timedelta64(0, 'ns'))
                or not all(np.isfinite(a[k]).all() for k in ('history','returns','past_minutes'))):
            raise ValueError(f'{name} sample mismatch')
        lower, upper = (('2008-01-01', '2016-01-01') if name == 'fit' else ('2016-01-01', '2018-01-01'))
        if a['times'][0] < np.datetime64(lower) or a['times'][-1] >= np.datetime64(upper):
            raise ValueError(f'{name} window boundary mismatch')
        if (a['anchors'][0] < 35 or a['anchors'][-1] + 6 >= len(a['used_bar_mask'])):
            raise ValueError(f'{name} support bounds mismatch')
        mask = np.zeros(len(a['used_bar_mask']), dtype=bool)
        mask[(a['anchors'][:, None] + np.arange(-35, 7)).ravel()] = True
        if not np.array_equal(mask, a['used_bar_mask']):
            raise ValueError(f'{name} support mismatch')
    if (arrays['fit']['used_bar_mask'].shape != arrays['select']['used_bar_mask'].shape
            or np.any(arrays['fit']['used_bar_mask'] & arrays['select']['used_bar_mask'])
            or m['audit']['cross_fold_shared_bars'] != {'fit_select': 0}):
        raise ValueError('fold support overlap')
    from types import SimpleNamespace
    fit = SimpleNamespace(**arrays['fit'])
    scale, targets = fit_scales(fit)
    if m['scales'] != {'input': scale, 'targets': targets.tolist(), 'median': np.median(fit.returns, axis=0).tolist()}:
        raise ValueError('scale mismatch')
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    create = sub.add_parser('prepare'); create.add_argument('--prices', type=Path, required=True); create.add_argument('--out', type=Path, required=True)
    check = sub.add_parser('validate'); check.add_argument('--out', type=Path, required=True); check.add_argument('--manifest-sha256', required=True)
    args = p.parse_args()
    if args.command == 'prepare':
        bars, ordinal, cleaning = load_calendar_prices(args.prices, upper='2018-01-01')
        folds, audit = build_screen_folds(bars, ordinal, 'decision')
        digest = prepare(args.out, folds, audit, cleaning, contract())
        validate(args.out, digest, contract())
        print('manifest_sha256:', digest)
    else:
        validate(args.out, args.manifest_sha256, contract()); print('input cache verified')

if __name__ == '__main__':
    main()
