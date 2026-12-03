#!/usr/bin/env python3
"""Prepare the original full DEC price-training population and 171 event refit pack.

No original validation or test cohort or labels are opened. A manifest written
last is the completion receipt; all window values are raw basis points.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from data.decision_price_endpoints import (CHANNELS, PRICE_SHA256, TRAIN_END,
    calendar_anchor_indices, load_calendar_prices, make_clock_cohort)
from scripts import prepare_calendar_optimization_inputs as native
from scripts.run_calendar_optimization import fit_scales
from scripts.prepare_event_distribution_inputs import PRICE_SHA, FIT_IDS, DEV_IDS
from scripts.run_event_distribution_adaptation import load_events
from scripts.run_event_distribution_refit import refit_metadata, digest_ids

NATIVE_SHA = '5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
EVENT_SHA = 'b02d173eebce08db22261a6fc7bcc6704d662df345caa88e292baef4ea5abf0b'
EVENT_AUDIT_SHA = '242eddcd479978dd1ac9dcd490c87930e2d4dd5525f4174695f72a0c7c0af5e8'
COHORT = 'SPX-PX6-CAL-GRID5-DEC-v1'
BUDGET = {'foundation_passes': {'joint': 9, 'detached': 19},
          'event_passes': {'joint-Metadata': 20, 'joint-Text': 20,
                           'detached-Metadata': 30, 'detached-Text': 40},
          'selection': 'none; fixed before full refit'}
BOUNDARIES = (np.datetime64('2016-01-01'), np.datetime64('2018-01-01'))
SOURCES = ('scripts/prepare_event_distribution_full_refit.py', 'data/decision_price_endpoints.py',
           'data/dense_price_endpoints.py', 'scripts/prepare_calendar_optimization_inputs.py',
           'scripts/run_calendar_optimization.py', 'scripts/run_event_distribution_refit.py',
           'scripts/run_event_distribution_adaptation.py', 'scripts/prepare_event_distribution_inputs.py')


def digest_times(times):
    return hashlib.sha256(np.asarray(times, dtype='datetime64[ns]').tobytes()).hexdigest()


def audit_folds(times, ordinal, full, boundaries=BOUNDARIES, upper=TRAIN_END):
    """Regenerate safe fold membership without calculating any fold labels."""
    edges = [times[0], *boundaries, np.datetime64(upper)]
    folds = [calendar_anchor_indices(times, ordinal, edges[i], edges[i+1]) for i in range(3)]
    union = np.sort(np.concatenate(folds))
    if len(np.unique(union)) != len(union) or not np.isin(union, full).all():
        raise ValueError('fold union is not a disjoint subset of original full cohort')
    extra = np.setdiff1d(full, union, assume_unique=True)
    crossings = []
    for boundary in boundaries:
        crossing = (times[extra-35] < boundary) & (times[extra+6] + np.timedelta64(5, 'm') > boundary)
        crossings.append(crossing)
    if not np.all(np.any(crossings, axis=0)):
        raise ValueError('extra anchors do not cross internal support boundaries')
    info = {'fold_counts': dict(zip(('fit','select','score'), map(len, folds))),
            'safe_union_windows': len(union), 'full_only_windows': len(extra),
            'union_is_disjoint_subset': True, 'full_only_all_cross_internal_boundaries': True,
            'full_only_by_boundary': {str(b): int(c.sum()) for b,c in zip(boundaries, crossings)},
            'safe_union_times_sha256': digest_times(times[union]),
            'full_only_times_sha256': digest_times(times[extra])}
    return folds, extra, info


def verify_event_data(data, audit, price):
    """Byte-match the separately pinned DEC train cache, proving raw bp storage."""
    ids = data['event_ids'].astype(str)
    if (len(ids) != 171 or len(set(ids)) != 171 or not np.array_equal(ids, price['event_ids'].astype(str))
            or digest_ids(ids[data['fit_indices']]) != FIT_IDS or digest_ids(ids[data['dev_indices']]) != DEV_IDS):
        raise ValueError('training event identities/split digest mismatch')
    for key, prior in (('history','history'), ('minutes','past_minutes'), ('targets_bp','returns')):
        if not np.array_equal(data[key], price[prior]): raise ValueError('raw DEC event price mismatch: ' + key)
    if not np.array_equal(data['release_instants'].astype(str), price['market_et'].astype(str)):
        raise ValueError('release instants mismatch')
    if (audit['schema'] != 'event-distribution-inputs-v1' or audit['prepared_npz_sha256'] != EVENT_SHA
            or audit['chronology']['fit_ids_sha256'] != FIT_IDS or audit['chronology']['dev_ids_sha256'] != DEV_IDS
            or audit['chronology']['cross_shared_bar_endpoints'] != 0
            or audit['source_sha256']['price_train'] != PRICE_SHA
            or audit['source_sha256']['dense_manifest'] != NATIVE_SHA):
        raise ValueError('training event audit mismatch')
    normalized, scaler = refit_metadata(data, audit)
    return normalized, scaler


def save_array(out, name, value):
    path = out / f'full-{name}.npy'
    with path.open('xb') as f: np.save(f, value, allow_pickle=False)
    return {'file': path.name, 'sha256': native.sha(path), 'shape': list(value.shape), 'dtype': str(value.dtype)}


def prepare(a):
    for path, pin in ((a.native_cache/'manifest.json',NATIVE_SHA), (a.event_pack,EVENT_SHA),
                      (a.event_audit,EVENT_AUDIT_SHA), (a.event_price,PRICE_SHA)):
        if native.sha(path) != pin: raise ValueError('pinned source hash mismatch')
    old = json.loads((a.native_cache/'manifest.json').read_text())
    if old['schema'] != 1 or old['contract'] != native.contract(): raise ValueError('native contract mismatch')
    audit = json.loads(a.event_audit.read_text()); data = load_events(a.event_pack)
    with np.load(a.event_price, allow_pickle=False) as ep:
        normalized, event_scaler = verify_event_data(data, audit, ep)
    # This upper bound is the inherited original training bar-end boundary.
    bars, ordinal, cleaning = load_calendar_prices(a.prices, upper=TRAIN_END)
    times = bars.date.to_numpy(dtype='datetime64[ns]')
    full, selection = calendar_anchor_indices(times, ordinal, times[0], TRAIN_END, True)
    if len(full) != 205201: raise ValueError('original full train must contain exactly 205201 DEC windows')
    folds, extra, fold_audit = audit_folds(times, ordinal, full)
    if (fold_audit['fold_counts'] != {'fit':144244, 'select':36032, 'score':24855}
            or fold_audit['safe_union_windows'] != 205131 or len(extra) != 70):
        raise ValueError('native three-fold/full population mismatch')
    for name, ids in zip(('fit','select'), folds[:2]):
        path = a.native_cache/f'{name}-times.npy'; meta = old['arrays'][name]['times']
        if native.sha(path) != meta['sha256']: raise ValueError('native fold times hash mismatch')
        saved = np.load(path, mmap_mode='r', allow_pickle=False)
        if list(saved.shape) != meta['shape'] or str(saved.dtype) != meta['dtype'] or not np.array_equal(saved, times[ids]):
            raise ValueError('native fold anchor identity mismatch')
    cohort = make_clock_cohort(bars[CHANNELS].to_numpy(dtype=np.float64), times, full, 'decision')
    if not np.all(cohort.past_minutes[:,-1] == 0): raise ValueError('DEC last observation mismatch')
    input_scale, targets = fit_scales(SimpleNamespace(history=cohort.history, returns=cohort.returns))
    if not np.isfinite(input_scale) or input_scale <= 0 or not np.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError('invalid full training scales')
    data['metadata'] = normalized
    a.out.mkdir(parents=True, exist_ok=False)
    arrays = {name: save_array(a.out, name, value) for name, value in (
        ('history', cohort.history), ('past_minutes', cohort.past_minutes), ('returns', cohort.returns),
        ('anchors', full), ('times', cohort.times))}
    extra_path = a.out/'full-only-anchor-times.npy'
    with extra_path.open('xb') as f: np.save(f, times[extra], allow_pickle=False)
    fold_audit['full_only_anchor_times_file'] = extra_path.name
    fold_audit['full_only_anchor_times_file_sha256'] = native.sha(extra_path)
    fold_audit['native_fit_select_anchor_times_verified'] = True
    event_path = a.out/'events.npz'
    with event_path.open('xb') as f: np.savez_compressed(f, **data)
    last_end = times[np.flatnonzero(cohort.used_bar_mask)[-1]] + np.timedelta64(5,'m')
    gap = (np.datetime64(TRAIN_END) - last_end)/np.timedelta64(1,'m')
    manifest = {'schema':'event-distribution-full-refit-inputs-v1', 'cohort_id':COHORT,
        'retained_windows':len(full), 'arrays':arrays, 'scales':{'input':input_scale, 'targets':targets.tolist()},
        'event':{'file':event_path.name, 'sha256':native.sha(event_path), 'scaler':event_scaler},
        'fixed_budget':BUDGET, 'native_three_fold_audit':fold_audit,
        'calendar_audit':{'native_train_upper_bar_end_inclusive':str(TRAIN_END), 'first_anchor':str(cohort.times[0]),
            'last_anchor':str(cohort.times[-1]), 'first_support_start':str(times[np.flatnonzero(cohort.used_bar_mask)[0]]),
            'last_support_end':str(last_end), 'minutes_from_last_support_end_to_train_boundary':float(gap),
            'later_cohort_support_gap':'not assessed; later cohort was not loaded', 'selection':selection, 'cleaning':cleaning},
        'source_sha256':{'prices':PRICE_SHA256, 'native_manifest':NATIVE_SHA, 'event_pack':EVENT_SHA,
                         'event_audit':EVENT_AUDIT_SHA, 'event_price_train':PRICE_SHA},
        'code_sha256':{name:native.sha(ROOT/name) for name in SOURCES},
        'scope':'original complete train only; raw bp values; original validation/test cohorts and labels not loaded',
        'event_policy':'all 171, full-train weighted metadata scaler; retained historical fit/dev indices are provenance only; no selection',
        'scales_policy':'fit_scales over all original-train history and targets; event history and targets unchanged',
        'bar_clock_limitation':'bar-start ET convention inferred, not vendor-confirmed'}
    with (a.out/'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False); f.write('\n')
    print('full-refit manifest sha256:', native.sha(a.out/'manifest.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('prices','native-cache','event-pack','event-audit','event-price','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    prepare(p.parse_args())


if __name__=='__main__': main()
