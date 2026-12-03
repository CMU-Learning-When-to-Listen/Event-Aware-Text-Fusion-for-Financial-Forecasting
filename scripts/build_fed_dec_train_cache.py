#!/usr/bin/env python3
"""Build a distinct DEC-clock Fed training cache; never load validation or test cohorts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from data.decision_price_endpoints import CHANNELS, calendar_anchor_indices, load_calendar_prices, make_clock_cohort
from data.fed_spx_endpoints import INPUT_SHA256
from scripts.encode_fed_qwen_chunks import load_rows, sha

FIVE = pd.Timedelta(minutes=5)
REFERENCE_SHA = '30d50d2b954bcec22ef58324c353c1753a2dadb807cde1c77e0cb6a0981dd00d'


def build(args):
    if (not re.fullmatch(r'[0-9a-f]{40}', args.code_commit) or
            subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip() != args.code_commit):
        raise ValueError('code-commit must equal checkout HEAD')
    if sha(args.alignment) != INPUT_SHA256['alignment']:
        raise ValueError('Frozen alignment mismatch')
    if sha(args.reference / 'train.npz') != REFERENCE_SHA:
        raise ValueError('Frozen EMB train cache mismatch')
    metrics = json.loads((args.reference / 'metrics.json').read_text())
    if metrics['private_file_sha256']['train.npz'] != REFERENCE_SHA:
        raise ValueError('Reference audit mismatch')
    rows = load_rows(args.text_dir, 'train')
    if len(rows) != 171:
        raise ValueError('Expected 171 frozen train documents')
    alignment = pd.read_csv(args.alignment).set_index('event_id')
    if not alignment.index.is_unique:
        raise ValueError('Duplicate alignment IDs')
    origins = []
    for row in rows:
        source = alignment.loc[row['event_id']]
        origin = pd.Timestamp(source.available_et).ceil('5min')
        market = pd.Timestamp(row['market_et']).tz_convert('America/New_York').tz_localize(None)
        if market != pd.Timestamp(source.market_et) or row['event_type'] != source.event_type:
            raise ValueError('Alignment metadata mismatch')
        if pd.Timestamp(row['text_cutoff_utc']) != origin.tz_localize('America/New_York').tz_convert('UTC') - FIVE:
            raise ValueError('Text cutoff mismatch')
        origins.append(origin)
    # No OHLC after the last selected training target is converted to numeric.
    upper = max(origins) + 6 * FIVE
    bars, ordinal, cleaning = load_calendar_prices(args.prices, upper=upper)
    times = bars.date.to_numpy(dtype='datetime64[ns]')
    timeline = pd.DatetimeIndex(times)
    allowed = set(calendar_anchor_indices(times, ordinal, times[0], np.datetime64(upper)).tolist())
    anchors = [timeline.get_indexer([origin - FIVE])[0] for origin in origins]
    if any(j not in allowed for j in anchors):
        raise ValueError('Train event lacks complete strict-calendar union support')
    cohort = make_clock_cohort(bars[CHANNELS].to_numpy(dtype=np.float64), times, np.asarray(anchors), 'decision')
    if not np.all(cohort.past_minutes[:, -1] == 0):
        raise ValueError('DEC last bar is not available at decision')
    ids = np.array([r['event_id'] for r in rows])
    cutoffs = np.array([r['text_cutoff_utc'] for r in rows])
    markets = np.array([r['market_et'] for r in rows])
    with np.load(args.reference / 'train.npz', allow_pickle=False) as ref:
        if not (np.array_equal(ids, ref['event_ids'].astype(str)) and
                np.array_equal(cohort.times.astype(str), ref['anchor_times'].astype(str)) and
                np.array_equal(cutoffs, ref['text_cutoff_utc'].astype(str)) and
                np.array_equal(markets, ref['market_et'].astype(str))):
            raise ValueError('Frozen train identity/order/anchor mismatch')
        if not np.allclose(cohort.returns[:, [3, 5]], ref['returns'][:, [3, 5]], rtol=0, atol=1e-11):
            raise ValueError('20/30 targets changed')
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out/'train.npz', history=cohort.history, returns=cohort.returns,
        past_minutes=cohort.past_minutes, event_ids=ids, market_et=markets,
        text_cutoff_utc=cutoffs, anchor_times=cohort.times.astype(str))
    result = {'cohort_id': 'FED-PX6TX-ALL-CAL-REL5-DEC-train-v1', 'clock': 'decision',
        'code_commit': args.code_commit, 'documents': len(rows), 'input_sha256': {
        'alignment': sha(args.alignment), 'train_jsonl': sha(args.text_dir/'train.jsonl'),
        'prices': sha(args.prices), 'emb_train': REFERENCE_SHA},
        'private_file_sha256': {'train.npz': sha(args.out/'train.npz')},
        'target_minutes': [5, 10, 15, 20, 25, 30], 'matched_reference_targets': [20, 30],
        'numeric_price_upper_bar_end': str(upper), 'cleaning': cleaning,
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__).resolve(), ROOT/'data/decision_price_endpoints.py']},
        'limitation': 'Raw source file is scanned for hash and timestamps; numeric conversion is bounded to training support. Bar-start convention is inferred.'}
    (args.out/'metrics.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(json.dumps({'documents': len(rows), 'train_sha256': result['private_file_sha256']['train.npz']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('prices', 'alignment', 'text-dir', 'reference', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    build(p.parse_args())
