#!/usr/bin/env python3
"""Read-only A03 calendar/clock audit of permitted dense train/validation timestamps.

No OHLC columns, returns, forecasts, or test labels are read or computed. The
whole frozen file is hashed; CSV parsing selects only date; each chunk is filtered to the permitted
range before sorting or analysis (the source file is not globally sorted). The bar-start convention is an inference,
not a vendor-confirmed fact. No loader policy is changed by this audit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import exchange_calendars as calendars
import numpy as np
import pandas as pd

from data.dense_price_endpoints import PRICE_SHA256, TRAIN_END, VALIDATION_END, anchor_indices
from scripts.build_fed_price_alignment import sha256_file

FIVE = np.timedelta64(5, 'm')
ET = 'America/New_York'


def permitted_timestamps(path):
    if sha256_file(path) != PRICE_SHA256:
        raise ValueError('Frozen price hash mismatch')
    pieces = []
    for chunk in pd.read_csv(path, usecols=['date'], parse_dates=['date'], chunksize=50000):
        dates = chunk.date
        pieces.append(dates[dates < VALIDATION_END])
    dates = pd.concat(pieces, ignore_index=True).drop_duplicates().sort_values()
    hm = dates.dt.strftime('%H:%M')
    return dates[(hm >= '09:30') & (hm <= '16:00')].to_numpy(dtype='datetime64[ns]')


def calendar_support(times):
    """A five-minute bar must fit wholly inside its actual XNYS session."""
    schedule = calendars.get_calendar('XNYS', start=pd.Timestamp(times[0]).normalize(),
                                      end=pd.Timestamp(times[-1]).normalize()).schedule
    opens = schedule.open.dt.tz_convert(ET).dt.tz_localize(None).to_numpy()
    closes = schedule.close.dt.tz_convert(ET).dt.tz_localize(None).to_numpy()
    days = schedule.index.to_numpy(dtype='datetime64[D]')
    mapping = {d: i for i, d in enumerate(days)}
    indices = np.array([mapping.get(d, -1) for d in times.astype('datetime64[D]')])
    op = np.full(len(times), np.datetime64('NaT'), dtype='datetime64[ns]')
    cl = op.copy()
    exists = indices >= 0
    op[exists], cl[exists] = opens[indices[exists]], closes[indices[exists]]
    legal = exists & (times >= op) & (times + FIVE <= cl)
    early = exists & ((cl - times.astype('datetime64[D]')) < np.timedelta64(16 * 60, 'm'))
    return op, cl, legal, early, days, opens, closes


def count_support(times, anchors, legal, early, closes, missing_times=()):
    """Separate actual supervised endpoints from the loader's full 0..6 support."""
    history = anchors[:, None] + np.arange(-35, 0)
    support = anchors[:, None] + np.arange(7)
    endpoints = anchors[:, None] + np.array([0, 4, 6])
    at_1600 = (times - times.astype('datetime64[D]')) == np.timedelta64(16 * 60, 'm')
    early_after = early & (times + FIVE > closes)
    missing = np.asarray(missing_times, dtype='datetime64[ns]')
    gaps_inside = (np.searchsorted(missing, times[anchors + 6], side='right') >
                   np.searchsorted(missing, times[anchors - 35], side='left'))
    return {
        'windows': int(len(anchors)),
        'windows_spanning_missing_calendar_bars': int(gaps_inside.sum()),
        'history_contains_early_close_session_windows': int(early[history].any(axis=1).sum()),
        'history_calendar_illegal_windows': int((~legal[history]).any(axis=1).sum()),
        'target_full_support_calendar_illegal_windows': int((~legal[support]).any(axis=1).sum()),
        'target_20_30_endpoints_calendar_illegal_windows': int((~legal[endpoints]).any(axis=1).sum()),
        'history_contains_1600_windows': int(at_1600[history].any(axis=1).sum()),
        'history_contains_early_close_or_later_windows': int(early_after[history].any(axis=1).sum()),
        'history_cross_session_windows': int((times[history[:, 0]].astype('datetime64[D]') !=
                                             times[history[:, -1]].astype('datetime64[D]')).sum()),
        'dates': int(len(np.unique(times[anchors].astype('datetime64[D]')))),
        'first_anchor': str(times[anchors[0]]), 'last_anchor': str(times[anchors[-1]]),
        'first_used_bar': str(times[anchors[0] - 35]),
        'last_used_bar': str(times[anchors[-1] + 6]),
    }


def worked_clock(times, j):
    """Explicit index arithmetic, timestamp-only; no price/return values."""
    return {'anchor_index_j': int(j), 'history_first_j_minus_35_start': str(times[j - 35]),
            'history_last_j_minus_1_start': str(times[j - 1]),
            'history_last_close_available': str(times[j - 1] + FIVE),
            'excluded_anchor_j_start': str(times[j]),
            'decision_and_return_denominator_close_available': str(times[j] + FIVE),
            'future_close_available_by_horizon_minutes':
                {str(s * 5): str(times[j + s] + FIVE) for s in range(1, 7)},
            'label_definition': '10000*log(Close[j+s]/Close[j]), s=1..6; original endpoints s=4,6',
            'anchor_is_excluded_from_history': True}


def session_gaps(times, days, opens, closes):
    observed = set(times)
    missing_bars = []
    missing_sessions = []
    for day, op, cl in zip(days, opens, closes):
        expected = np.arange(op, cl, FIVE).astype('datetime64[ns]')
        expected = expected[(expected >= times[0]) & (expected + FIVE <= np.datetime64(VALIDATION_END))]
        if not len(expected):
            continue
        absent = [t for t in expected if t not in observed]
        missing_bars.extend(absent)
        if len(absent) == len(expected):
            missing_sessions.append(str(day))
    day = times.astype('datetime64[D]')
    same = day[1:] == day[:-1]
    gaps = same & (np.diff(times) != FIVE)
    return {'calendar_expected_legal_bars_missing': len(missing_bars),
            'missing_bar_time_examples': [str(t) for t in missing_bars[:10]],
            'entire_calendar_sessions_missing': len(missing_sessions),
            'missing_session_date_examples': missing_sessions[:10],
            'retained_same_day_nonfive_minute_adjacencies': int(gaps.sum()),
            'cross_date_adjacencies': int((~same).sum()),
            'note': 'Overnight/weekend transitions are not intraday gaps; no OHLC quality check is performed.'}, np.array(missing_bars, dtype='datetime64[ns]')


def audit(path):
    times = permitted_timestamps(path)
    op, cl, legal, early, days, opens, closes = calendar_support(times)
    gap_report, missing_times = session_gaps(times, days, opens, closes)
    report = {
        'implementation_sha256': {p: sha256_file(p) for p in
                                  ('data/dense_price_endpoints.py', 'scripts/audit_dense_information_clock.py')},
        'audit_id': 'research-reset-audit-v1-A03',
        'cohort_ids': ['SPX-PX-GRID5-v1', 'SPX-PX-GRID15-v1', 'SPX-PX6-GRID5-v1'],
        'price_sha256': PRICE_SHA256,
        'timestamp_convention': {'assumption': 'date is five-minute bar start in America/New_York',
                                 'evidence_status': 'inferred from existing alignment; NOT vendor confirmed',
                                 'calendar_validity_rule': 'session_open <= start and start+5min <= session_close'},
        'scope': {'columns_parsed': ['date'], 'test_labels_accessed': False,
                  'ohlc_read_or_returns_computed': False,
                  'analysis_start': str(times[0]), 'analysis_bar_end_upper_inclusive': str(VALIDATION_END),
                  'train_bar_end_upper_inclusive': str(TRAIN_END),
                  'calendar': 'XNYS', 'calendar_package_version': calendars.__version__},
        'retained_timestamp_count': len(times),
        'retained_illegal_bar_count': int((~legal).sum()),
        'retained_1600_bar_count': int(((times - times.astype('datetime64[D]')) == np.timedelta64(960, 'm')).sum()),
        'retained_early_close_or_later_bar_count': int((early & (times + FIVE > cl)).sum()),
        'session_gaps': gap_report,
        'strides': {},
    }
    for stride in (5, 15):
        train = anchor_indices(times, op, cl, times[0], TRAIN_END, stride)
        val = anchor_indices(times, op, cl, TRAIN_END, VALIDATION_END, stride)
        used = []
        splits = {}
        for name, anchors in [('train', train), ('val', val)]:
            splits[name] = count_support(times, anchors, legal, early, cl, missing_times)
            mask = np.zeros(len(times), dtype=bool)
            mask[(anchors[:, None] + np.arange(-35, 7)).ravel()] = True
            used.append(mask)
        report['strides'][str(stride)] = {'splits': splits,
                                         'cross_split_shared_bars': int((used[0] & used[1]).sum())}
        if stride == 5:
            all_j = np.r_[train, val]
            hist = all_j[:, None] + np.arange(-35, 0)
            cross = times[all_j - 35].astype('datetime64[D]') != times[all_j].astype('datetime64[D]')
            contaminated = (early & (times + FIVE > cl))[hist].any(axis=1)
            afternoon = ((times[all_j] - times[all_j].astype('datetime64[D]')) == np.timedelta64(840, 'm'))
            report['worked_clock_examples'] = {
                name: worked_clock(times, int(all_j[np.flatnonzero(mask)[0]]))
                for name, mask in [('intraday_1400', afternoon), ('cross_session', cross),
                                   ('history_after_early_close', contaminated)] if mask.any()}
    report['gate'] = {'calendar_valid_support_passed':
                      all(s['history_calendar_illegal_windows'] == 0 and
                          s['target_full_support_calendar_illegal_windows'] == 0
                          for v in report['strides'].values() for s in v['splits'].values()),
                      'dependent_clock_fits': 'blocked pending explicit repair/versioning decision if support fails',
                      'loader_modified': False}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prices', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.prices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'gate': result['gate'], 'strides': result['strides']}, indent=2))


if __name__ == '__main__':
    main()
