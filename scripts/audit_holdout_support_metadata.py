#!/usr/bin/env python3
"""Extend A05 with exact timestamp-support overlap; never parse price values.

Only the date column is selected from the frozen CSV. The old C1 windows are
checked against saved emitted-window metadata. Fed test support is reconstructed
from existing alignment metadata and the endpoint clock, without forming labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import exchange_calendars as calendars
import numpy as np
import pandas as pd

FROZEN_SHA = '6a873b1d72d27f9188c6bf12acb756775916be8ed9ff42d9e9dd98028f68de2a'
BAR = np.timedelta64(5, 'm')
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def date_only_timeline(path):
    # Do not replace this with an existing price loader: those convert OHLC.
    dates = pd.read_csv(path, usecols=['date'], parse_dates=['date'])['date']
    if dates.isna().any():
        raise ValueError('Missing timestamp metadata')
    timeline = dates.drop_duplicates().sort_values().to_numpy(dtype='datetime64[ns]')
    return timeline, {'columns_selected': ['date'], 'raw_rows': len(dates),
                      'unique_timestamps': len(timeline), 'duplicate_timestamp_rows': len(dates)-len(timeline)}


def old_window(event_id, timeline):
    category, filename = event_id.split('/')
    day = filename[:8]
    hour = '140000' if category == '4' else '083000'
    instant = np.datetime64(pd.to_datetime(day + hour, format='%Y%m%d%H%M%S'))
    anchor = int(np.searchsorted(timeline, instant, side='left')) - 1
    start, stop = anchor - 34, anchor + 141
    if start < 0 or stop > len(timeline):
        raise ValueError(f'Unsupported old window {event_id}')
    return start, anchor, stop


def reconstruct_old(timeline, emitted, manifest):
    # Verify every saved audit window's boundaries before using its indices.
    stamp_strings = pd.DatetimeIndex(timeline).strftime('%Y%m%d%H%M%S').to_numpy()
    for row in emitted.itertuples(index=False):
        start, anchor, stop = old_window(row.event_id, timeline)
        if (start, anchor, stop) != (row.start, row.anchor, row.stop):
            raise ValueError(f'Old loader/audit index mismatch {row.event_id}')
        if (stamp_strings[start] != str(row.input_start)
                or stamp_strings[stop-1] != str(row.target_end)):
            raise ValueError(f'Old emitted timestamp mismatch {row.event_id}')
    by_id = emitted.set_index('event_id')
    windows = {}
    for path in manifest['test_events']:
        parts = path.replace('\\', '/').split('/')
        event_id = '/'.join(parts[-2:])
        if event_id not in by_id.index or by_id.loc[event_id, 'role'] != 'test':
            raise ValueError(f'Screened test ID absent from prior emitted audit: {event_id}')
        windows[event_id] = old_window(event_id, timeline)
    return windows


def fed_support(row, regular_times, session_bounds):
    market, available = pd.Timestamp(row.market_et), pd.Timestamp(row.available_et)
    origin = available.ceil('5min')
    if available != market + pd.Timedelta(minutes=5) or pd.Timestamp(row.target_first_bar) != origin:
        raise ValueError(f'Fed clock mismatch {row.event_id}')
    session = session_bounds.get(market.date())
    if session is None or origin-pd.Timedelta(minutes=5) < session[0] or origin+pd.Timedelta(minutes=30) > session[1]:
        return None, 'outside_xnys_session'
    required = pd.date_range(origin-pd.Timedelta(minutes=5), periods=7, freq='5min').to_numpy()
    ids = np.searchsorted(regular_times, required)
    if np.any(ids >= len(regular_times)) or not np.array_equal(regular_times[ids], required):
        return None, 'missing_anchor_or_target_bar'
    first = int(np.searchsorted(regular_times, np.datetime64(row.input_first_bar)))
    history = regular_times[first:first+35]
    if (len(history) != 35 or history[0] != np.datetime64(row.input_first_bar)
            or history[-1] != np.datetime64(row.input_last_bar)
            or history[-1] + BAR > np.datetime64(market)):
        raise ValueError(f'Fed history mismatch {row.event_id}')
    # Direct labels use only denominator plus endpoints. Other required bars
    # are a completeness requirement of the endpoint builder, not extra labels.
    return {'history': history, 'required_path': required,
            'label_bars': required[[0, 4, 6]], 'origin_start': required[0],
            'endpoint_starts': required[[4, 6]]}, None


def audit(prices, repo):
    if sha(prices) != FROZEN_SHA:
        raise ValueError('Frozen timestamp file hash mismatch')
    paths = {'old_manifest': repo/'splits/manifests/purged_split_c1_date_screen_v1.json',
        'old_emitted_metadata': repo/'analysis/text_value/c1_emitted_windows.csv',
        'old_audit': repo/'analysis/text_value/c1_date_screen_v1_audit_summary.json',
        'old_scored_provenance': repo/'results/screened-price-v1/provenance.json',
        'new_manifest': repo/'results/fed-spx-text-files-v2/FED-PXTX-ALL-REL5-v2-manifest.csv',
        'fed_alignment': repo/'analysis/macro_releases/price_alignment_v1/fed_price_alignment_v1.csv',
        'old_clock_source': repo/'data/c1_protocol.py', 'fed_clock_source': repo/'data/fed_spx_endpoints.py',
        'fed_regular_time_source': repo/'scripts/build_fed_price_alignment.py',
        'audit_source': repo/'scripts/audit_holdout_support_metadata.py'}
    timeline, timestamp_report = date_only_timeline(prices)
    emitted = pd.read_csv(paths['old_emitted_metadata'], dtype={'input_start': str, 'target_end': str})
    manifest = json.loads(paths['old_manifest'].read_text())
    old_audit = json.loads(paths['old_audit'].read_text())
    prior_score = json.loads(paths['old_scored_provenance'].read_text())
    if (prior_score['price_sha256'] != FROZEN_SHA or prior_score['manifest_sha256'] != sha(paths['old_manifest'])
            or prior_score['counts']['test'] != len(manifest['test_events']) or prior_score['status'] != 'completed'):
        raise ValueError('Previously scored test provenance differs')
    if old_audit['price_sha256'] != FROZEN_SHA or old_audit['manifest_sha256'] != sha(paths['old_manifest']):
        raise ValueError('Prior emitted audit provenance differs')
    if (len(timeline) != old_audit['price']['clean_rows']
            or timestamp_report['duplicate_timestamp_rows'] != old_audit['price']['exact_duplicate_rows']):
        raise ValueError('Date-only timeline differs from prior frozen price audit')
    old = reconstruct_old(timeline, emitted, manifest)
    inputs, targets, all_bars = set(), set(), set()
    for start, anchor, stop in old.values():
        inputs.update(timeline[start:anchor+1].astype(np.int64).tolist())
        targets.update(timeline[anchor+1:stop].astype(np.int64).tolist())
        all_bars.update(timeline[start:stop].astype(np.int64).tolist())
    if len(all_bars) != old_audit['covered_bars']['test']:
        raise ValueError('Prior old test support union differs')
    text = pd.read_csv(paths['new_manifest'])
    text = text.loc[text.split == 'test']
    alignment = pd.read_csv(paths['fed_alignment'])
    rows = alignment.loc[alignment.event_id.isin(text.event_id)].copy()
    if len(rows) != len(text) or not rows.event_id.is_unique or not rows.main_candidate.all():
        raise ValueError('Fed reserved manifest/alignment membership differs')
    text_by_id = text.set_index('event_id')
    for row in rows.itertuples(index=False):
        metadata = text_by_id.loc[row.event_id]
        market = pd.Timestamp(row.market_et)
        if (pd.Timestamp(metadata.market_et) != market or metadata.event_type != row.event_type
                or pd.Timestamp(metadata.text_cutoff_utc) != market.tz_localize('America/New_York').tz_convert('UTC')):
            raise ValueError(f'Fed text manifest/alignment clock differs for {row.event_id}')
    hm = pd.DatetimeIndex(timeline).strftime('%H:%M')
    regular = timeline[(hm >= '09:30') & (hm <= '16:00')]
    schedule = calendars.get_calendar('XNYS', start=pd.Timestamp(rows.market_et.min()).normalize(),
                                      end=pd.Timestamp(rows.market_et.max()).normalize()).schedule
    sessions = {day.date(): (r.open.tz_convert('America/New_York').tz_localize(None),
                             r.close.tz_convert('America/New_York').tz_localize(None))
                for day, r in schedule.iterrows()}
    records, excluded = [], []
    new_unions = {field: set() for field in ['history', 'required_path', 'label_bars']}
    for row in rows.itertuples(index=False):
        support, reason = fed_support(row, regular, sessions)
        if reason:
            excluded.append({'event_id': row.event_id, 'reason': reason})
            continue
        record = {'event_id': row.event_id, 'market_et': row.market_et}
        for field in ['history', 'required_path', 'label_bars']:
            stamps = set(support[field].astype(np.int64).tolist())
            new_unions[field].update(stamps)
            record[field] = {'total': len(stamps), 'in_prior_test_input': len(stamps & inputs),
                'in_prior_test_target': len(stamps & targets), 'in_prior_test_full_support': len(stamps & all_bars)}
        old_same_denominator = [(a, z) for _, a, z in old.values()
                                if timeline[a] == support['origin_start']]
        # Exact old return-label identity requires BOTH the same anchor Close
        # and the same forecast target Close. Shared dates/bars alone are weaker.
        record['identical_prior_return_label_pairs'] = sum(
            any(endpoint in timeline[a+1:z] for a, z in old_same_denominator)
            for endpoint in support['endpoint_starts'])
        record['both_label_endpoints_in_one_prior_target_window'] = any(
            timeline[a+1] <= support['origin_start'] and np.all(support['endpoint_starts'] <= timeline[z-1])
            for _, a, z in old.values())
        records.append(record)
    summary = {'reserved_manifest_documents': len(text), 'metadata_endpoint_eligible_documents': len(records),
        'metadata_endpoint_eligible_dates': len({r['market_et'][:10] for r in records}),
        'metadata_exclusions': excluded, 'old_screened_test_windows': len(old),
        'old_test_unique_support_bars': len(all_bars), 'old_test_unique_target_bars': len(targets),
        'first_old_test_support_start': str(timeline[min(x[0] for x in old.values())]),
        'last_old_test_target_start': str(timeline[max(x[2] for x in old.values())-1]),
        'all_original_emitted_windows_checked': len(emitted),
        'identical_prior_return_label_pairs': sum(r['identical_prior_return_label_pairs'] for r in records)}
    for field in ['history', 'required_path', 'label_bars']:
        summary[field] = {'documents_any_prior_test_support': sum(r[field]['in_prior_test_full_support'] > 0 for r in records),
            'documents_all_prior_test_support': sum(r[field]['in_prior_test_full_support'] == r[field]['total'] for r in records),
            'documents_all_prior_test_target': sum(r[field]['in_prior_test_target'] == r[field]['total'] for r in records),
            'unique_bars': len(new_unions[field]),
            'unique_bars_in_prior_test_support': len(new_unions[field] & all_bars),
            'unique_bars_in_prior_test_targets': len(new_unions[field] & targets)}
    summary['all_direct_label_bars_in_prior_test_targets_documents'] = sum(r['label_bars']['in_prior_test_target'] == 3 for r in records)
    summary['both_label_pairs_observed_within_prior_target_windows_documents'] = sum(r['both_label_endpoints_in_one_prior_target_window'] for r in records)
    summary['no_prior_screened_test_support_overlap_documents'] = [
        {'event_id': r['event_id'], 'market_et': r['market_et']}
        for r in records if r['history']['in_prior_test_full_support'] == 0 and r['required_path']['in_prior_test_full_support'] == 0]
    summary['no_prior_test_direct_label_bar_overlap_documents'] = [
        {'event_id': r['event_id'], 'market_et': r['market_et'],
         'history_bars_in_prior_test_support': r['history']['in_prior_test_full_support']}
        for r in records if r['label_bars']['in_prior_test_full_support'] == 0]
    return {'scope': 'Timestamp metadata only; pd.read_csv(usecols=[date]); zero OHLC conversion, labels, forecasts or inference.',
        'sources': {k: {'path': str(v.relative_to(repo)), 'sha256': sha(v)} for k, v in paths.items()},
        'frozen_price_sha256': FROZEN_SHA, 'timestamp_timeline': timestamp_report,
        'old_clock': 'category4_1400_strict_before; cat4 anchor last timestamp <14:00, others <08:30; 35 history and next140 target rows on original ALL-TIMES timeline.',
        'fed_clock': 'Existing REL5 endpoint clock hypothetically applied to reserved metadata: origin=ceil(available,5min); denominator Close bar start origin-5min, +20/+30m endpoints origin+15/+25min. 35 history bars from aligned regular timeline.',
        'calendar_version': calendars.__version__, 'summary': summary, 'per_reserved_event_metadata': records,
        'direct_label_identity_limit': 'Exact return-pair count refers to old cumulative-return anchor/target identity. Raw-price test campaigns already scored all four OHLC channels over all140 target bars, so nonidentical returns can still reuse the same realized Close observations.',
        'recommendation': 'Do not describe the full Fed reserved period as an independent previously unseen price holdout. Metadata-nonoverlap events are only candidates with respect to listed screened-C1 windows; complete project-wide exposure/vintage audit and freeze protocol before any confirmation. A later forward period/new series needs separate access, timing and pretrained-knowledge checks.',
        'limitations': ['Endpoint eligibility of reserved metadata is audited without values; this does not authorize constructing or scoring its labels.',
            'No assessment of price validity or conflicting duplicate values was performed here; prior audited frozen-byte identity supplies that provenance.',
            'Comparison covers listed screened-C1 test windows, not every prior project campaign or pretrained-model training corpus.',
            'Bar-start New York convention remains inferred, not vendor confirmed.',
            'Metadata alone cannot certify a new statistically useful independent confirmation set.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prices', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=ROOT/'results/research-reset-audit-v1/holdout-exposure.json')
    args = parser.parse_args()
    original = json.loads(args.out.read_text())
    original['exact_timestamp_support_audit'] = audit(args.prices, args.repo)
    summary = original['exact_timestamp_support_audit']['summary']
    original['updated_conclusion'] = ('Exact timestamp reconstruction verifies support reuse beyond calendar-date coincidence: '
        f"{summary['label_bars']['documents_any_prior_test_support']}/{summary['reserved_manifest_documents']} reserved Fed "
        'documents share directly used label bars with previously scored screened-C1 test support; '
        f"{summary['all_direct_label_bars_in_prior_test_targets_documents']} have all three direct Close label bars within old scored target windows. "
        f"Identical old cumulative-return anchor/target pairs: {summary['identical_prior_return_label_pairs']}. "
        f"{len(summary['no_prior_screened_test_support_overlap_documents'])} documents have no complete-input/path "
        'support intersection with the audited old test campaign; this limited nonintersection does not certify '
        'project-wide untouched confirmation. No new labels were constructed or scored.')
    original['pending'] = [x for x in original['pending'] if not x.startswith('Exact shared price-bar/window')]
    original['pending'].append('A comprehensive project-wide exposure audit and a frozen new confirmation protocol remain required; timestamp overlap does not score new labels.')
    original['pending'] = list(dict.fromkeys(original['pending']))
    args.out.write_text(json.dumps(original, indent=2, allow_nan=False) + '\n')
    print(json.dumps(original['exact_timestamp_support_audit']['summary'], indent=2))


if __name__ == '__main__':
    main()
