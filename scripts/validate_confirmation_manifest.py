#!/usr/bin/env python3
"""Validate metadata only; never open prices, labels, article bodies or prediction arrays."""
import argparse
import csv
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HASH = re.compile(r'^[0-9a-f]{64}$')
ROLES = {'joint', 'price_metadata', 'price_only', 'text_only', 'past_reassignment', 'removed_text'}
RULES = {
    'primary_endpoint': 'mean_mae_20_30_bp', 'dense_endpoint': 'mean_mae_5_10_15_20_25_30_bp',
    'event_weight': 'inverse_document_count_per_release_instant',
    'primary_contrast': 'joint_vs_price_metadata', 'relative_threshold': 0.01,
    'bootstrap_blocks_dates': [5, 10], 'bootstrap_replicates': 5000,
    'bootstrap_interval': 'paired_circular_date_block_basic',
    'success_rule': 'point_gain_meets_both_thresholds_and_both_ci_lower_gt_zero',
    'confidence_level': 0.95, 'bootstrap_sidedness': 'two_sided',
    'multiple_comparison': 'primary_only_confirmatory_secondary_descriptive',
    'selection': 'original_training_chronological_folds',
    'refit': 'all_permitted_training_fixed_exposure',
}

def validate(m, base):
    errors = []
    def require(ok, message):
        if not ok: errors.append(message)
    def digest(value, label):
        require(isinstance(value, str) and bool(HASH.fullmatch(value)), label + ': missing or invalid sha256')
    def file_hash(entry, label):
        if not isinstance(entry, dict):
            errors.append(label + ': missing file reference'); return None
        digest(entry.get('sha256'), label)
        path = entry.get('path')
        if not isinstance(path, str) or not path or any(x in path.lower() for x in ('placeholder', 'todo', 'pending')):
            errors.append(label + ': missing path'); return None
        p = (base / path).resolve()
        # Only explicitly named metadata/support or opaque artifact bytes; never arrays or raw corpus.
        if p.suffix.lower() in {'.npz', '.npy', '.parquet', '.csv', '.txt', '.jsonl'} and label not in {'support', 'exposure'}:
            errors.append(label + ': disallowed artifact type'); return None
        if not p.is_file(): errors.append(label + ': file unavailable'); return None
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
        require(h.hexdigest() == entry.get('sha256'), label + ': hash mismatch')
        return p
    require(m.get('schema_version') == 1 and type(m.get('schema_version')) is int, 'unsupported schema version')
    require(m.get('status') in {'prepared_not_ready', 'confirmation_ready'}, 'invalid status')
    for k, expected in RULES.items(): require(m.get('rules', {}).get(k) == expected, 'rule mismatch: ' + k)
    rules = m.get('rules', {})
    for k in ('absolute_threshold_bp', 'exclusion_rule', 'failure_rule', 'precision_audit', 'bootstrap_seed'):
        v = rules.get(k)
        require(v is not None and v != '' and v != 'PENDING', 'missing rule: ' + k)
    require(isinstance(rules.get('absolute_threshold_bp'), (int, float)) and not isinstance(rules.get('absolute_threshold_bp'), bool) and math.isfinite(rules.get('absolute_threshold_bp', -1)) and rules.get('absolute_threshold_bp', -1) > 0, 'absolute threshold must be positive bp')
    require(isinstance(rules.get('bootstrap_seed'), int) and not isinstance(rules.get('bootstrap_seed'), bool), 'bootstrap seed must be integer')
    cohort = m.get('cohort', {})
    for k in ('id', 'instrument', 'source', 'exposure_audit', 'version_evidence', 'release_date_cluster_precision'):
        require(isinstance(cohort.get(k), str) and cohort.get(k) not in ('', 'PENDING', 'UNKNOWN'), 'missing cohort ' + k)
    digest(cohort.get('event_ids_sha256'), 'cohort event ids')
    require(cohort.get('independent_confirmation') is True, 'independent confirmation not established')
    require(cohort.get('known_prior_outcome_exposure') is False, 'known or unknown prior outcome exposure')
    instrument = str(cohort.get('instrument', '')).upper()
    cid = str(cohort.get('id', '')).upper()
    require(not (('SPY' in instrument and 'SPX' in cid) or ('SPX' in instrument and 'SPY' in cid)), 'SPY/cash SPX cohort mismatch')
    require(cohort.get('instrument') != 'SPY' or cohort.get('original_spx_cohort_id') != cohort.get('id'), 'SPY requires a distinct cohort ID')
    support_entry = m.get('support') if isinstance(m.get('support'), dict) else {}
    candidates = m.get('candidates', [])
    require(isinstance(candidates, list), 'candidates must be a list')
    if not isinstance(candidates, list): candidates = []
    require({c.get('role') for c in candidates if isinstance(c, dict)} == ROLES and len(candidates) == len(ROLES), 'six unique candidate/control roles required')
    ids = []
    for c in candidates:
        if not isinstance(c, dict): errors.append('invalid candidate'); continue
        label = str(c.get('role'))
        require(isinstance(c.get('id'), str) and c.get('id') not in ('', 'PENDING'), label + ': missing ID')
        ids.append(c.get('id'))
        for key in ('source', 'weights', 'input'):
            file_hash(c.get(key), label + ' ' + key)
        digest(c.get('event_ids_sha256'), label + ' event ids')
        require(c.get('event_ids_sha256') == cohort.get('event_ids_sha256'), label + ': unequal event IDs')
        require(c.get('support_sha256') == support_entry.get('sha256') and bool(HASH.fullmatch(str(c.get('support_sha256', '')))), label + ': unequal or missing support')
        require(c.get('exposure_unit') in {'full_passes', 'optimizer_updates', 'examples_seen'}, label + ': budget unit unclear')
        require(isinstance(c.get('exposure'), (int, float)) and not isinstance(c.get('exposure'), bool) and math.isfinite(c.get('exposure', 0)) and c.get('exposure', 0) > 0, label + ': exposure missing')
    require(len(ids) == len(set(ids)), 'candidate IDs must be unique')
    support = file_hash(m.get('support'), 'support')
    exposure = file_hash(m.get('exposure'), 'exposure')
    def timestamp(s):
        d = datetime.fromisoformat(s.replace('Z', '+00:00'))
        if d.tzinfo is None: raise ValueError('timezone required')
        return d
    try:
        rows = list(csv.DictReader(support.open(newline=''))) if support else []
        prior = list(csv.DictReader(exposure.open(newline=''))) if exposure else []
        require(bool(rows), 'support rows missing')
        require(bool(prior), 'exposure rows missing; use explicit audit evidence')
        event_ids = set()
        intervals = []
        for row in rows:
            event = row['event_id']; require(bool(event) and event not in event_ids, 'duplicate or empty event ID'); event_ids.add(event)
            start, end = timestamp(row['support_start']), timestamp(row['support_end'])
            decision, available = timestamp(row['decision_time']), timestamp(row['text_available_time'])
            release = timestamp(row['release_instant'])
            require(row['split'] == 'confirmation', 'support contains non-confirmation split')
            require(start <= end, 'invalid support interval')
            require(start <= decision <= end, 'decision outside support interval')
            require(release <= available <= decision, 'text availability outside release-to-decision interval')
            require(row['release_date'] == release.astimezone(ZoneInfo('America/New_York')).date().isoformat(), 'release date does not match New York release instant')
            intervals.append((row['split'], start, end))
        calculated = hashlib.sha256(('\n'.join(sorted(event_ids)) + '\n').encode()).hexdigest()
        require(calculated == cohort.get('event_ids_sha256'), 'cohort event ID hash mismatch')
        for row in prior:
            require(timestamp(row['support_start']) <= timestamp(row['support_end']), 'invalid exposure interval')
        for i, (split, start, end) in enumerate(intervals):
            for other, lo, hi in intervals[i + 1:]:
                if split != other and start <= hi and lo <= end: errors.append('cross-split full support overlap'); break
            for row in prior:
                if start <= timestamp(row['support_end']) and timestamp(row['support_start']) <= end:
                    errors.append('previously exposed price support overlap'); break
    except (ValueError, KeyError, TypeError, OSError) as exc:
        errors.append('invalid support/exposure metadata: ' + str(exc))
    return sorted(set(errors))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path); p.add_argument('--report', type=Path); p.add_argument('--freeze', type=Path)
    args = p.parse_args()
    try:
        raw = args.manifest.read_bytes(); m = json.loads(raw); errors = validate(m, args.manifest.parent)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        m = {}; errors = ['invalid manifest: ' + str(exc)]; raw = b''
    ready = not errors and m.get('status') == 'confirmation_ready'
    report = {'schema_version': 1, 'ready': ready, 'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'errors': errors}
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.report:
        with args.report.open('x') as f: json.dump(report, f, indent=2, sort_keys=True); f.write('\n')
    if args.freeze:
        if not ready: return 1
        with args.freeze.open('x') as f:
            json.dump({'manifest': m, 'validation': report}, f, indent=2, sort_keys=True); f.write('\n')
    return 0 if ready else 1

if __name__ == '__main__': raise SystemExit(main())
