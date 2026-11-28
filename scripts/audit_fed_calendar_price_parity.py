"""Audit legacy Fed endpoints against strict-calendar EMB inputs; train/val only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import data.fed_spx_endpoints as fed
from data.decision_price_endpoints import (CHANNELS, TRAIN_END, calendar_anchor_indices,
    load_calendar_prices, make_clock_cohort)
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.run_fed_text_information import bounded_legacy_prices, write_json

COHORT_ID = 'FED-PX6TX-ALL-CAL-REL5-EMB-v1'
FIVE = pd.Timedelta(minutes=5)


def compare_endpoint_targets(six, legacy):
    if six.ndim != 2 or six.shape[1] != 6 or legacy.shape != (len(six), 2):
        raise ValueError('Expected six new horizons and two legacy endpoints')
    difference = np.abs(six[:, [3, 5]] - legacy)
    if not np.isfinite(difference).all() or np.max(difference) > 1e-11:
        raise ValueError('Legacy20/30minute targets changed')
    return float(difference.max())


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    if sha(args.alignment) != fed.INPUT_SHA256['alignment']:
        raise ValueError('Requires the original frozen Fed alignment')
    fed.ALIGNMENT = args.alignment
    rows = {s: load_rows(args.text_dir, s) for s in ('train', 'val')}
    alignment = pd.read_csv(args.alignment).set_index('event_id')
    wanted = [r['event_id'] for split in rows.values() for r in split]
    upper_start = (pd.to_datetime(alignment.loc[wanted].available_et).dt.ceil('5min') + 5 * FIVE).max()
    legacy_bars, _ = bounded_legacy_prices(args.prices, upper_start)
    with patch.object(fed, 'load_prices', lambda _: (legacy_bars, {})):
        legacy, legacy_audit = fed.load_endpoint_cohorts(args.prices)
    bars, ordinal, cleaning = load_calendar_prices(args.prices, upper=upper_start + FIVE)
    times = bars.date.to_numpy(dtype='datetime64[ns]')
    timeline = pd.DatetimeIndex(times)
    values = bars[CHANNELS].to_numpy(dtype=np.float64)
    legacy_times = pd.DatetimeIndex(legacy_bars.date)
    cohorts, report = {}, {}
    for split in ('train', 'val'):
        lower = times[0] if split == 'train' else np.datetime64(TRAIN_END)
        upper = np.datetime64(TRAIN_END) if split == 'train' else np.datetime64(upper_start + FIVE)
        allowed = set(calendar_anchor_indices(times, ordinal, lower, upper).tolist())
        anchors, keep, excluded = [], [], []
        for row in rows[split]:
            source = alignment.loc[row['event_id']]
            origin = pd.Timestamp(source.available_et).ceil('5min')
            market = pd.Timestamp(row['market_et']).tz_convert(fed.ET).tz_localize(None)
            if market != pd.Timestamp(source.market_et) or row['event_type'] != source.event_type:
                raise ValueError('Text and frozen alignment metadata differ')
            if pd.Timestamp(row['text_cutoff_utc']) != origin.tz_localize(fed.ET).tz_convert('UTC') - FIVE:
                raise ValueError('Text cutoff differs from existing Fed definition')
            anchor = timeline.get_indexer([origin - FIVE])[0]
            if anchor not in allowed:
                excluded.append({'event_id': row['event_id'], 'reason': 'strict_calendar_union_support_unavailable'})
                continue
            if times[anchor - 1] + np.timedelta64(5, 'm') > market.to_datetime64():
                raise ValueError('EMB history would include a bar unavailable at release')
            anchors.append(anchor); keep.append(row)
        if not keep:
            raise ValueError('No strict eligible Fed events')
        cohort = make_clock_cohort(values, times, np.asarray(anchors), 'embargo')
        old_index = {event: i for i, event in enumerate(legacy[split].rows.event_id)}
        old_rows = np.array([old_index[r['event_id']] for r in keep])
        old = legacy[split]
        max_target_difference = compare_endpoint_targets(cohort.returns, old.returns[old_rows])
        history_changed, historical_time_changed = [], []
        for i, row in enumerate(keep):
            source = alignment.loc[row['event_id']]
            first = legacy_times.get_loc(pd.Timestamp(source.input_first_bar))
            old_times = legacy_times[first:first + 35].to_numpy()
            new_times = times[cohort.anchors[i] - 35:cohort.anchors[i]]
            historical_time_changed.append(not np.array_equal(old_times, new_times))
            history_changed.append(not np.array_equal(cohort.history[i], old.history[old_rows[i]]))
        np.savez_compressed(args.out / (split + '.npz'), history=cohort.history,
            returns=cohort.returns, past_minutes=cohort.past_minutes,
            event_ids=np.array([r['event_id'] for r in keep]),
            market_et=np.array([r['market_et'] for r in keep]),
            text_cutoff_utc=np.array([r['text_cutoff_utc'] for r in keep]),
            anchor_times=cohort.times.astype(str))
        write_json(args.out / ('private-' + split + '-excluded.json'), excluded)
        cohorts[split] = cohort
        report[split] = {'original_documents': len(rows[split]), 'strict_eligible_documents': len(keep),
            'excluded_documents': len(excluded), 'instants': len({r['market_et'] for r in keep}),
            'dates': len({r['market_et'][:10] for r in keep}),
            'changed_history_values_documents': int(sum(history_changed)),
            'changed_history_timestamps_documents': int(sum(historical_time_changed)),
            'max_history_difference_bp': float(np.abs(cohort.history - old.history[old_rows]).max()),
            'legacy20_30_target_max_absolute_difference_bp': max_target_difference,
            'last_observed_offset_minutes_min_max': [float(cohort.past_minutes[:, -1].min()), float(cohort.past_minutes[:, -1].max())],
            'event_id_sha256': hashlib.sha256('\n'.join(r['event_id'] for r in keep).encode()).hexdigest()}
    shared = int((cohorts['train'].used_bar_mask & cohorts['val'].used_bar_mask).sum())
    if shared:
        raise ValueError('Train and validation strict union support overlaps')
    files = ['scripts/audit_fed_calendar_price_parity.py', 'data/decision_price_endpoints.py',
             'data/fed_spx_endpoints.py', 'scripts/run_fed_text_information.py', 'scripts/encode_fed_qwen_chunks.py']
    result = {'run_id': 'fed-calendar-price-parity-v1', 'cohort_id': COHORT_ID, 'code_commit': args.code_commit,
        'source_sha256': {p: sha(ROOT / p) for p in files},
        'input_sha256': {'prices': sha(args.prices), 'alignment': sha(args.alignment),
                         **{s + '_jsonl': sha(args.text_dir / (s + '.jsonl')) for s in rows}},
        'old_cohort_id': 'FED-PXTX-ALL-REL5-v2 minus2 incomplete train texts',
        'horizons_minutes': [5, 10, 15, 20, 25, 30], 'history_bars': 35,
        'clock': 'EMB; latest35 legal bars ending by release, decision=ceil(release+5min)',
        'history_normalization': '10000log(OHLC/last_observed_Close); same as dense EMB',
        'pe': 'actual UTC bar-end minutes relative to decision; same dense EMB implementation',
        'numeric_price_upper_bar_end': str(upper_start + FIVE), 'splits': report,
        'cross_split_shared_support_bars': shared, 'cleaning': cleaning, 'legacy_audit': legacy_audit,
        'private_file_sha256': {p.name: sha(p) for p in args.out.iterdir() if p.is_file()},
        'market_test_labels_constructed': False, 'model_fitting_performed': False,
        'limitations': ['Bar-start/timezone is inferred, not supplier confirmed.',
            'Changed history defines a new cohort; do not reuse old price forecasts as a paired new-input baseline.',
            'Audit parity does not establish encoder quality or authorize independent confirmation.',
            'Only20/30minute text endpoints have been used by prior text experiments; other horizons are newly audited development labels.']}
    write_json(args.out / 'metrics.json', result)
    print(json.dumps({'cohort': COHORT_ID, 'splits': report, 'shared_support': shared}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prices', 'alignment', 'text-dir', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    run(parser.parse_args())
