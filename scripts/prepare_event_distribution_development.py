#!/usr/bin/env python3
"""After four-arm freeze, prepare DEC development features and isolated labels.

No model scoring, training, or original test input. All files remain private.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from data.decision_price_endpoints import CHANNELS, calendar_anchor_indices, load_calendar_prices, make_clock_cohort
from data.fed_spx_endpoints import INPUT_SHA256
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.audit_fed_text_semantics import previous_public
from scripts.run_fed_joint_reader_pilot import metadata
from scripts.run_fed_price_text_references import physical_support
from scripts.run_fed_text_information import instant_weights
from scripts.prepare_event_distribution_inputs import (PRICE_SHA, QWEN_SHA, TEXT_SHA, DENSE_SHA,
                                                       reorder_chunks, event_ages)

VAL_QWEN_SHA = '8a55e6fe5fa726f7a902350cb26248fe97c5297460be9340ec375c0b3e47727a'
VAL_TEXT_SHA = 'b2e52208741d3b1a4f32d55e5cd06292b275eaa92028b81b1d4aff8abd0495be'
ARMS = {'joint-Metadata', 'joint-Text', 'detached-Metadata', 'detached-Text'}
FIVE = pd.Timedelta(minutes=5)


def require_hash(value):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ValueError('expected lowercase SHA-256')


def verify_freeze(path, expected_hash):
    """Validate all completed frozen arms before opening any development source."""
    require_hash(expected_hash)
    if sha(path) != expected_hash: raise ValueError('freeze hash mismatch')
    freeze = json.loads(path.read_text())
    if freeze.get('schema') != 'event-distribution-refit-freeze-v1' or freeze.get('status') != 'complete' or set(freeze.get('arms', {})) != ARMS:
        raise ValueError('freeze schema or arms mismatch')
    for key in ('selection_sha256', 'event_pack_sha256', 'event_audit_sha256', 'dense_manifest_sha256'):
        require_hash(freeze.get(key))
    if freeze['dense_manifest_sha256'] != DENSE_SHA or not re.fullmatch(r'[0-9a-f]{40}', freeze.get('source_commit', '')):
        raise ValueError('freeze source or dense manifest mismatch')
    scaler = freeze['metadata_scaler']
    if (scaler.get('weighted_all_training') is not True or len(scaler.get('mean', [])) != 15
            or len(scaler.get('scale', [])) != 15 or not np.isfinite(scaler['mean']).all()
            or not np.isfinite(scaler['scale']).all() or np.any(np.asarray(scaler['scale']) <= 0)):
        raise ValueError('invalid frozen metadata scaler')
    root = path.parent.resolve()
    for arm in freeze['arms'].values():
        for key in ('checkpoint_sha256', 'status_sha256', 'foundation_sha256', 'initial_tensor_sha256', 'final_tensor_sha256'):
            require_hash(arm.get(key))
        relative = Path(arm['checkpoint_path'])
        checkpoint = (root / relative).resolve()
        if relative.is_absolute() or not checkpoint.is_relative_to(root): raise ValueError('checkpoint path outside freeze tree')
        if sha(checkpoint) != arm['checkpoint_sha256']: raise ValueError('checkpoint hash mismatch')
        status_relative = Path(arm['status_path'])
        status_path = (root / status_relative).resolve()
        if status_relative.is_absolute() or not status_path.is_relative_to(root): raise ValueError('status path outside freeze tree')
        if sha(status_path) != arm['status_sha256']: raise ValueError('status hash mismatch')
        status = json.loads(status_path.read_text())
        if status.get('status') != 'complete' or status.get('checkpoint_sha256') != arm['checkpoint_sha256']:
            raise ValueError('arm incomplete or status/checkpoint mismatch')
        for key in ('selected_passes', 'optimizer_updates', 'examples_seen', 'replay_seen'):
            if not isinstance(arm.get(key), int) or isinstance(arm[key], bool) or arm[key] < 0:
                raise ValueError('invalid frozen run count')
    return freeze


def calculate_origins(rows, alignment):
    if not alignment.index.is_unique: raise ValueError('duplicate alignment IDs')
    origins = []
    for row in rows:
        source = alignment.loc[row['event_id']]
        origin = pd.Timestamp(source.available_et).ceil('5min')
        market = pd.Timestamp(row['market_et']).tz_convert('America/New_York').tz_localize(None)
        if market != pd.Timestamp(source.market_et) or row['event_type'] != source.event_type:
            raise ValueError('alignment metadata mismatch')
        if pd.Timestamp(row['text_cutoff_utc']) != origin.tz_localize('America/New_York').tz_convert('UTC') - FIVE:
            raise ValueError('cutoff mismatch')
        origins.append(origin)
    return origins


def require_disjoint_support(train_anchors, train_minutes, val_anchors, val_minutes):
    train = physical_support(train_anchors, train_minutes)
    val = physical_support(val_anchors, val_minutes)
    if set().union(*train) & set().union(*val): raise ValueError('train/development support overlap')


def prepare(a):
    freeze = verify_freeze(a.freeze, a.freeze_sha256)  # mandatory first access gate
    for path, digest in ((a.train_pack/'prepared.npz', freeze['event_pack_sha256']),
                         (a.train_pack/'prepared.json', freeze['event_audit_sha256']),
                         (a.train_price/'train.npz', PRICE_SHA), (a.train_qwen/'train.npz', QWEN_SHA),
                         (a.text_dir/'train.jsonl', TEXT_SHA), (a.text_dir/'val.jsonl', VAL_TEXT_SHA),
                         (a.val_qwen/'val.npz', VAL_QWEN_SHA), (a.alignment, INPUT_SHA256['alignment']),
                         (a.emb_reference/'val.npz', a.emb_val_sha256)):
        require_hash(digest)
        if sha(path) != digest: raise ValueError('input hash mismatch')
    qwen_audit = json.loads((a.val_qwen/'aggregate.json').read_text())
    if (qwen_audit.get('input_policy') != 'model-default-v2'
            or qwen_audit.get('private_file_sha256', {}).get('val.npz') != VAL_QWEN_SHA
            or qwen_audit.get('source_jsonl_sha256', {}).get('val') != VAL_TEXT_SHA):
        raise ValueError('development Qwen audit mismatch')
    ref_metrics = json.loads((a.emb_reference/'metrics.json').read_text())
    if ref_metrics['private_file_sha256']['val.npz'] != a.emb_val_sha256:
        raise ValueError('EMB validation reference audit mismatch')
    train_audit = json.loads((a.train_pack/'prepared.json').read_text())
    if train_audit['prepared_npz_sha256'] != freeze['event_pack_sha256'] or train_audit['source_sha256']['dense_manifest'] != DENSE_SHA:
        raise ValueError('training pack audit mismatch')
    train_rows = load_rows(a.text_dir, 'train'); val_rows = load_rows(a.text_dir, 'val')
    with np.load(a.train_price/'train.npz', allow_pickle=False) as train_price, \
         np.load(a.train_pack/'prepared.npz', allow_pickle=False) as train_pack, \
         np.load(a.train_qwen/'train.npz', allow_pickle=False) as train_qwen, \
         np.load(a.val_qwen/'val.npz', allow_pickle=False) as val_qwen, \
         np.load(a.emb_reference/'val.npz', allow_pickle=False) as ref:
        train_ids = train_price['event_ids'].astype(str); val_ids = ref['event_ids'].astype(str)
        train_lookup = {r['event_id']: r for r in train_rows}; val_lookup = {r['event_id']: r for r in val_rows}
        if (len(train_ids) != 171 or len(val_ids) != 149 or len(set(train_ids)) != 171 or len(set(val_ids)) != 149
                or set(train_ids) != set(train_lookup) or set(val_ids) != set(val_lookup)
                or set(train_ids) & set(val_ids) or not np.array_equal(train_pack['event_ids'].astype(str), train_ids)):
            raise ValueError('event membership mismatch')
        train_rows = [train_lookup[x] for x in train_ids]; val_rows = [val_lookup[x] for x in val_ids]
        train_bank, train_offsets, train_lengths = reorder_chunks(train_ids, train_qwen['event_ids'], train_qwen['chunk_embeddings'], train_qwen['doc_offsets'], train_qwen['doc_token_counts'])
        val_bank, val_offsets, val_lengths = reorder_chunks(val_ids, val_qwen['event_ids'], val_qwen['chunk_embeddings'], val_qwen['doc_offsets'], val_qwen['doc_token_counts'])
        if not np.array_equal(train_pack['chunk_embeddings'], train_bank) or not np.array_equal(train_pack['doc_offsets'], train_offsets):
            raise ValueError('training chunk bank mismatch')
        raw_train = metadata(train_rows, train_lengths)
        scaler = StandardScaler().fit(raw_train, sample_weight=instant_weights([r['market_et'] for r in train_rows]))
        fs = freeze['metadata_scaler']
        mean_diff = float(np.max(np.abs(scaler.mean_ - np.asarray(fs['mean']))))
        scale_diff = float(np.max(np.abs(scaler.scale_ - np.asarray(fs['scale']))))
        if not (np.allclose(scaler.mean_, fs['mean'], rtol=1e-6, atol=1e-6)
                and np.allclose(scaler.scale_, fs['scale'], rtol=1e-6, atol=1e-6)):
            raise ValueError('frozen scaler differs from weighted all-171 fit beyond tolerance')
        alignment = pd.read_csv(a.alignment).set_index('event_id')
        origins = calculate_origins(val_rows, alignment)
        upper = max(origins) + 6 * FIVE
        bars, ordinal, cleaning = load_calendar_prices(a.prices, upper=upper)
        times = bars.date.to_numpy(dtype='datetime64[ns]'); timeline = pd.DatetimeIndex(times)
        allowed = set(calendar_anchor_indices(times, ordinal, times[0], np.datetime64(upper)).tolist())
        anchors = np.asarray([timeline.get_indexer([origin-FIVE])[0] for origin in origins])
        if any(j not in allowed for j in anchors): raise ValueError('development event lacks complete calendar support')
        cohort = make_clock_cohort(bars[CHANNELS].to_numpy(dtype=np.float64), times, anchors, 'decision')
        if (not np.all(cohort.past_minutes[:, -1] == 0)
                or not np.array_equal(cohort.times.astype(str), ref['anchor_times'].astype(str))
                or not np.array_equal(np.array([r['text_cutoff_utc'] for r in val_rows]), ref['text_cutoff_utc'].astype(str))
                or not np.array_equal(np.array([r['market_et'] for r in val_rows]), ref['market_et'].astype(str))
                or not np.allclose(cohort.returns[:, [3,5]], ref['returns'][:, [3,5]], rtol=0, atol=1e-11)):
            raise ValueError('EMB identity, anchor, or 20/30 target mismatch')
        require_disjoint_support(train_price['anchor_times'], train_price['past_minutes'], cohort.times, cohort.past_minutes)
        all_rows = train_rows + val_rows
        combined_lengths = np.r_[train_lengths, val_lengths]
        donor = previous_public(all_rows)
        all_anchors = np.r_[train_price['anchor_times'].astype('datetime64[ns]'), cohort.times]
        current_age, past_age = event_ages(all_rows, all_anchors, donor)
        transformed = ((metadata(all_rows, combined_lengths) - np.asarray(fs['mean'])) / np.asarray(fs['scale'])).astype(np.float32)
        bank = np.concatenate((train_bank, val_bank)); offsets = np.r_[train_offsets, val_offsets[1:] + len(train_bank)]
        weights = np.r_[instant_weights([r['market_et'] for r in train_rows]),
                        instant_weights([r['market_et'] for r in val_rows])].astype(np.float32)
        features = dict(history=np.concatenate((train_price['history'], cohort.history)),
            minutes=np.concatenate((train_price['past_minutes'], cohort.past_minutes)), metadata=transformed, weights=weights,
            chunk_embeddings=bank, doc_offsets=offsets, donor_indices=donor,
            current_age=current_age, past_age=past_age, event_ids=np.r_[train_ids, val_ids],
            release_instants=np.array([r['market_et'] for r in all_rows]), eval_indices=np.arange(171, 320, dtype=np.int64))
        targets = cohort.returns.copy()
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(a.out/'features.npz', **features)
    np.savez_compressed(a.out/'labels-isolated.npz', event_ids=val_ids, truth=targets)
    audit = {'schema': 'event-distribution-development-inputs-v1', 'freeze_sha256': a.freeze_sha256,
             'features_sha256': sha(a.out/'features.npz'), 'labels_sha256': sha(a.out/'labels-isolated.npz'),
             'source_sha256': {'price': INPUT_SHA256['prices'], 'alignment': INPUT_SHA256['alignment'],
                'train_jsonl': TEXT_SHA, 'val_jsonl': VAL_TEXT_SHA, 'train_qwen': QWEN_SHA,
                'val_qwen': VAL_QWEN_SHA, 'emb_val': a.emb_val_sha256},
             'preparer_source_sha256': sha(Path(__file__)),
             'dependency_sha256': {name: sha(ROOT / name) for name in (
                 'scripts/prepare_event_distribution_inputs.py', 'scripts/encode_fed_qwen_chunks.py',
                 'scripts/audit_fed_text_semantics.py', 'scripts/run_fed_joint_reader_pilot.py',
                 'scripts/run_fed_price_text_references.py', 'scripts/run_fed_text_information.py',
                 'data/decision_price_endpoints.py', 'data/fed_spx_endpoints.py')},
             'metadata_scaler_source': 'freeze scaler applied; independently checked against weighted raw all-171 metadata with rtol=1e-6 and atol=1e-6',
             'metadata_scaler_max_absolute_diff': {'mean': mean_diff, 'scale': scale_diff},
             'documents': 149, 'train_donor_documents': 171,
             'train_development_shared_support_endpoints': 0, 'matched_emb_target_minutes': [20, 30],
             'numeric_price_upper_bar_end': str(upper), 'cleaning': cleaning,
             'limitations': 'Frozen four-arm development evaluation only; no test. Archive publication times are not independently certified.'}
    (a.out/'audit.json').write_text(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('freeze', 'train-pack', 'train-price', 'train-qwen', 'val-qwen', 'text-dir', 'alignment', 'prices', 'emb-reference', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--freeze-sha256', required=True); p.add_argument('--emb-val-sha256', required=True)
    prepare(p.parse_args())


if __name__ == '__main__': main()
