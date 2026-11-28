#!/usr/bin/env python3
"""Separate the release-to-decision response from subsequent returns; descriptive only.

Audit metadata first. No training, outcome-based filtering, or test price values.
The reaction endpoint depends on the inferred bar-start ET convention.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import exchange_calendars as calendars
import numpy as np
import pandas as pd
import data.fed_spx_endpoints as endpoints
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.run_fed_text_information import bounded_legacy_prices, instant_weights, weighted_median, write_json

RUN_ID = 'fed-reaction-timing-v1'
BAR = pd.Timedelta(minutes=5)


def reaction_support(market, times, sessions):
    """Eligibility uses clock/session/bar metadata alone, never return outcomes."""
    market = pd.Timestamp(market)
    if market.tzinfo is not None:
        market = market.tz_convert(endpoints.ET).tz_localize(None)
    if market != market.floor('5min'):
        return 'non_grid_release', None
    session = sessions.get(market.date())
    if session is None:
        return 'non_session_date', None
    if market - BAR < session[0] or market + BAR > session[1]:
        return 'reaction_or_previous_bar_outside_session', None
    ids = times.get_indexer([market - BAR, market])
    if np.any(ids < 0):
        return 'missing_reaction_or_previous_bar', None
    # Search by exact timestamps; consecutive file rows alone could cross a gap/session.
    if times[ids[1]] - times[ids[0]] != BAR or times[ids[0]].date() != market.date():
        return 'noncontiguous_or_cross_session', None
    return 'eligible', ids


def metadata_plan(args):
    if sha(args.prices) != endpoints.INPUT_SHA256['prices'] or sha(args.alignment) != endpoints.INPUT_SHA256['alignment']:
        raise ValueError('Frozen price/alignment hash mismatch')
    source_audit = json.loads(args.forecast_audit.read_text())
    if sha(args.legacy_validation_zip) != source_audit['inputs']['legacy_validation_zip_sha256']:
        raise ValueError('Legacy forecast archive differs from the previously reviewed exact input')
    frozen_order = json.loads((args.forecast_audit.parent / 'metadata-plan.json').read_text())['event_order']
    rows = {s: load_rows(args.text_dir, s) for s in ('train', 'val')}
    for split in rows:
        if [r['event_id'] for r in rows[split]] != frozen_order[split]:
            raise ValueError('Exact reviewed event order/membership changed')
    alignment = pd.read_csv(args.alignment).set_index('event_id')
    wanted = frozen_order['train'] + frozen_order['val']
    upper = (pd.to_datetime(alignment.loc[wanted].available_et).dt.ceil('5min') + 5 * BAR).max()
    if str(upper) != source_audit['numeric_price_upper_bar_start']:
        raise ValueError('Previously reviewed validation-target upper bound changed')
    raw_times = pd.to_datetime(pd.read_csv(args.prices, usecols=['date'], dtype=str)['date'])
    times = pd.DatetimeIndex(raw_times[raw_times <= upper].drop_duplicates().sort_values())
    # Preserve the original cleaner's timestamp membership for support parity.
    hm = times.strftime('%H:%M')
    times = times[(hm >= '09:30') & (hm <= '16:00')]
    dates = pd.to_datetime([r['market_et'][:10] for split in rows.values() for r in split])
    schedule = calendars.get_calendar('XNYS', start=dates.min(), end=dates.max()).schedule
    sessions = {d.date(): (r.open.tz_convert(endpoints.ET).tz_localize(None),
                           r.close.tz_convert(endpoints.ET).tz_localize(None)) for d, r in schedule.iterrows()}
    planned, aggregate = {}, {}
    for split in rows:
        output = []
        for row in rows[split]:
            market = pd.Timestamp(row['market_et']).tz_convert(endpoints.ET).tz_localize(None)
            aligned = alignment.loc[row['event_id']]
            if market != pd.Timestamp(aligned.market_et) or row['event_type'] != aligned.event_type:
                raise ValueError('Frozen event metadata/alignment mismatch')
            cutoff = pd.Timestamp(row['text_cutoff_utc'])
            if cutoff != market.tz_localize(endpoints.ET).tz_convert('UTC'):
                raise ValueError('Unexpected frozen text cutoff')
            origin = pd.Timestamp(aligned.available_et).ceil('5min')
            if pd.Timestamp(aligned.available_et) != market + BAR:
                raise ValueError('Unexpected release-to-decision lag')
            status, _ = reaction_support(market, times, sessions)
            if status == 'eligible' and origin != market + BAR:
                raise ValueError('Grid release decision clock mismatch')
            output.append({'event_id': row['event_id'], 'event_type': row['event_type'],
                'market_et': row['market_et'], 'text_cutoff_utc': row['text_cutoff_utc'],
                'origin_et': str(origin), 'reaction_start_et': str(market),
                'reaction_end_et': str(market + BAR), 'status': status})
        planned[split] = output
        counts = pd.Series([r['status'] for r in output]).value_counts().to_dict()
        eligible = [r for r in output if r['status'] == 'eligible']
        aggregate[split] = {'documents': len(output), 'eligible_documents': len(eligible),
            'eligible_instants': len({r['market_et'] for r in eligible}),
            'eligible_dates': len({r['market_et'][:10] for r in eligible}),
            'status_counts': counts,
            'status_counts_by_type': {kind: pd.Series([r['status'] for r in output if r['event_type'] == kind]).value_counts().to_dict()
                                     for kind in sorted({r['event_type'] for r in output})}}
    audit = {'run_id': RUN_ID, 'code_commit': args.code_commit,
        'source_sha256': {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))},
        'input_sha256': {'prices': sha(args.prices), 'alignment': sha(args.alignment),
            'forecast_audit': sha(args.forecast_audit), 'legacy_validation_zip': sha(args.legacy_validation_zip),
            'train_jsonl': sha(args.text_dir / 'train.jsonl'), 'val_jsonl': sha(args.text_dir / 'val.jsonl')},
        'cohort_id': 'FED-PXTX-ALL-REL5-v2', 'splits': aggregate,
        'numeric_price_upper_bar_start': str(upper), 'price_values_parsed_during_metadata_audit': False,
        'primary_eligibility': 'Release on5min grid; market and market-5min bars exist, same actual XNYS session and exactly5min apart',
        'reaction_definition': '10000 log(Close[market bar]/Close[market-5min bar]); market bar ends at decision=market+5min',
        'future_definition': 'Original endpoint cumulative Close return from decision origin Close to+20/+30min',
        'grouping': 'fixed all and event-type; total weight1 per release instant within group',
        'outcome_selection': False, 'descriptive_only': True, 'market_test_scored': False,
        'clock_limitation': 'ET bar-start inferred, not vendor-confirmed; five-minute closes cannot isolate instantaneous reaction'}
    return rows, planned, audit


def weighted_correlation(x, y, weights):
    x = x - np.average(x, weights=weights)
    y = y - np.average(y, weights=weights)
    denom = np.sqrt(np.average(x*x, weights=weights) * np.average(y*y, weights=weights))
    return None if denom == 0 or len(x) < 3 else float(np.average(x*y, weights=weights) / denom)


def describe(initial, future, instants):
    weights = instant_weights(instants)
    return {'documents': len(initial), 'instants': int(round(weights.sum())),
        'dates': len(set(str(x)[:10] for x in instants)),
        'initial_reaction_mean_abs_bp': float(np.average(np.abs(initial), weights=weights)),
        'initial_reaction_median_abs_bp': float(weighted_median(np.abs(initial)[:, None], weights)[0]),
        'future_mean_abs_bp': {str(h): float(np.average(np.abs(future[:, i]), weights=weights))
                               for i, h in enumerate(endpoints.HORIZONS)},
        'signed_reaction_future_correlation': {str(h): weighted_correlation(initial, future[:, i], weights)
                                              for i, h in enumerate(endpoints.HORIZONS)}}


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'metrics.json').exists() or (args.out / 'numeric-analysis-started.json').exists():
        raise ValueError('Use the saved descriptive analysis; do not silently rerun')
    rows, planned, audit = metadata_plan(args)
    plan_path, audit_path = args.out / 'private-metadata-plan.json', args.out / 'audit.json'
    encoded = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if not args.audit_only and (not audit_path.exists() or sha(audit_path) != args.reviewed_audit_sha256 or
                                audit_path.read_text() != encoded):
        raise ValueError('Requires byte-identical reviewed metadata audit SHA256')
    write_json(plan_path, planned);audit_path.write_text(encoded)
    if args.audit_only:
        print(json.dumps({'audit_sha256': sha(audit_path), 'splits': audit['splits']}), flush=True)
        return
    write_json(args.out / 'numeric-analysis-started.json', {'reviewed_audit_sha256': sha(audit_path)})
    endpoints.ALIGNMENT = args.alignment
    bars, _ = bounded_legacy_prices(args.prices, audit['numeric_price_upper_bar_start'])
    with patch.object(endpoints, 'load_prices', lambda _: (bars, {})):
        cohorts, endpoint_audit = endpoints.load_endpoint_cohorts(args.prices)
    times, closes = pd.DatetimeIndex(bars.date), bars.Close.to_numpy(dtype=float)
    cache_truth = {}
    for split in rows:
        c = cohorts[split];lookup = {event: i for i, event in enumerate(c.rows.event_id)}
        cache_truth[split] = np.asarray([c.returns[lookup[r['event_id']]] for r in rows[split]])
    with zipfile.ZipFile(args.legacy_validation_zip) as archive:
        z = np.load(io.BytesIO(archive.read('val-paired.npz')))
        look = {event: i for i, event in enumerate(z['event_ids'].astype(str))}
        if set(look) != {r['event_id'] for r in rows['val']}:
            raise ValueError('Legacy validation membership mismatch')
        old = z['truth'][[look[r['event_id']] for r in rows['val']]]
        np.testing.assert_allclose(old, cache_truth['val'], rtol=0, atol=1e-11)
        maximum_difference = float(np.max(np.abs(old - cache_truth['val'])))
    result = {'run_id': RUN_ID, 'audit': audit, 'endpoint_audit': endpoint_audit,
        'legacy_val_eventwise_target_max_abs_difference_bp': maximum_difference,
        'legacy_val_target_tolerance_bp': 1e-11, 'splits': {}, 'market_test_scored': False,
        'limitations': ['Initial response and future return share the decision Close; correlations can reflect shared measurement error/mechanical effects.',
            'No correlation is a causal, trading or forecast-performance claim.',
            'Overlapping windows and dates remain dependent; event-type groups descriptive, no selected subgroup.',
            'Only initial5min response is measured; not instantaneous announcement surprise.',
            'Reused historical train/validation; no new independent confirmation.']}
    for split in rows:
        selected = np.array([i for i, r in enumerate(planned[split]) if r['status'] == 'eligible'])
        reaction = []
        for i in selected:
            market = pd.Timestamp(planned[split][i]['reaction_start_et'])
            ids = times.get_indexer([market - BAR, market])
            if np.any(ids < 0):
                raise ValueError('Metadata-planned support vanished')
            reaction.append(10000 * np.log(closes[ids[1]] / closes[ids[0]]))
        initial = np.asarray(reaction);future = cache_truth[split][selected]
        instants = np.array([rows[split][i]['market_et'] for i in selected])
        types = np.array([rows[split][i]['event_type'] for i in selected])
        if not np.isfinite(initial).all() or not np.isfinite(future).all():
            raise ValueError('Nonfinite descriptive outcomes')
        grouped = {'all': describe(initial, future, instants)}
        for kind in sorted(set(types)):
            mask = types == kind;grouped[kind] = describe(initial[mask], future[mask], instants[mask])
        result['splits'][split] = grouped
        np.savez_compressed(args.out / f'private-{split}-reaction.npz',
            event_ids=np.array([rows[split][i]['event_id'] for i in selected]), market_et=instants,
            event_type=types, reaction=initial, future=future, weights=instant_weights(instants))
    write_json(args.out / 'metrics.json', result)
    print(json.dumps({'finished': RUN_ID, 'splits': {s: r['all'] for s,r in result['splits'].items()}}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('text-dir', 'prices', 'alignment', 'forecast-audit', 'legacy-validation-zip', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--reviewed-audit-sha256')
    run(p.parse_args())


if __name__ == '__main__':
    main()
