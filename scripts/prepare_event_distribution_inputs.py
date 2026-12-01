#!/usr/bin/env python3
"""Prepare the pinned 171-event DEC original-train pack; never open validation/test."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.audit_fed_text_semantics import previous_public
from scripts.run_fed_joint_reader_pilot import metadata, chronological_split
from scripts.run_fed_price_text_references import physical_support
from scripts.run_fed_text_information import instant_weights

PRICE_SHA = '310c742bf6cc2857d8f45fadb5273644362f5854afe8dd6de875c7bc225ad5dd'
QWEN_SHA = 'a6984387a100fcd5df0f05d94c682875e846eebdc93930216e6fcd451283abc4'
TEXT_SHA = '7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760'
DENSE_SHA = '5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
FIT_IDS = '25a5296dbe20a436e219fc3ffa1f4eae0a1ed06bc2cf1ee9c0831135fdfa9b39'
DEV_IDS = '3b255e197f1c2fd32d684358debc67f8237ccbadbed0689ec47528099cb24254'


def reorder_chunks(ids, text_ids, bank, offsets, lengths):
    ids, text_ids = list(map(str, ids)), list(map(str, text_ids))
    if len(set(ids)) != len(ids) or len(set(text_ids)) != len(text_ids) or set(ids) != set(text_ids):
        raise ValueError('text and price event membership mismatch')
    if bank.ndim != 2 or bank.shape[1] != 1024 or not np.isfinite(bank).all():
        raise ValueError('invalid embedding bank')
    offsets, lengths = np.asarray(offsets), np.asarray(lengths)
    if (offsets.shape != (len(ids) + 1,) or offsets.dtype.kind not in 'iu' or offsets[0] != 0
            or offsets[-1] != len(bank) or np.any(np.diff(offsets) <= 0)
            or lengths.shape != (len(ids),) or (lengths <= 0).any()):
        raise ValueError('invalid ragged document metadata')
    index = {item: i for i, item in enumerate(text_ids)}
    order = np.array([index[item] for item in ids])
    pieces = [bank[offsets[i]:offsets[i+1]] for i in order]
    new_offsets = np.r_[0, np.cumsum([len(x) for x in pieces])].astype(np.int64)
    return np.concatenate(pieces).astype(np.float32), new_offsets, lengths[order]


def build_chunk_batch(bank, offsets, donors, current_age, past_age, indices):
    """Pad only to batch maxima; return embeddings/masks/ages for both sources.

    Missing prior documents use one all-padded null slot. Masks use True=padding.
    The returned slots and ages must be identical for real and metadata-only arms.
    """
    indices = np.asarray(indices, dtype=np.int64)
    n = len(offsets) - 1
    if (indices.ndim != 1 or len(indices) == 0 or np.any(indices < 0) or np.any(indices >= n)
            or len(donors) != n or len(current_age) != n or len(past_age) != n):
        raise ValueError('invalid batch indices or document metadata')
    def build(source_ids, ages):
        if any(j >= n or j < -1 for j in source_ids): raise ValueError('invalid donor index')
        sizes = [int(offsets[j + 1] - offsets[j]) if j >= 0 else 0 for j in source_ids]
        width = max(1, max(sizes))
        data = np.zeros((len(indices), width, bank.shape[1]), dtype=np.float32)
        mask = np.ones((len(indices), width), dtype=bool)
        age = np.zeros((len(indices), width), dtype=np.float32)
        for row, (j, size) in enumerate(zip(source_ids, sizes)):
            if size:
                data[row, :size] = bank[offsets[j]:offsets[j + 1]]
                mask[row, :size] = False
                age[row, :size] = ages[row]
        return data, mask, age
    return build(indices, np.asarray(current_age)[indices]), build(np.asarray(donors)[indices], np.asarray(past_age)[indices])


def fit_metadata(raw, fit, weights):
    scaler = StandardScaler().fit(raw[fit], sample_weight=weights[fit])
    return scaler.transform(raw).astype(np.float32), scaler.mean_, scaler.scale_


def event_ages(rows, anchor_times, donors):
    decision = (pd.DatetimeIndex(anchor_times).tz_localize('America/New_York')
                + pd.Timedelta(minutes=5)).tz_convert('UTC')
    cutoffs = pd.to_datetime([r['text_cutoff_utc'] for r in rows], utc=True)
    releases = pd.to_datetime([r['market_et'] for r in rows], utc=True)
    if np.any(cutoffs > decision) or np.any(releases > decision):
        raise ValueError('current release or input cutoff after decision')
    current = np.log1p(np.asarray((decision - releases).total_seconds()) / 3600)
    past = np.zeros(len(rows), dtype=np.float64)
    for i, j in enumerate(donors):
        if j < 0: continue
        if j >= len(rows) or cutoffs[j] >= cutoffs[i] or releases[j] >= releases[i]:
            raise ValueError('prior document is not strictly available')
        hours = (decision[i] - releases[j]).total_seconds() / 3600
        if hours < 0: raise ValueError('negative prior age')
        past[i] = np.log1p(hours)
    return current.astype(np.float32), past.astype(np.float32)


def prepare(args):
    price_path, qwen_path = args.price_cache/'train.npz', args.qwen_cache/'train.npz'
    pins = [(price_path, PRICE_SHA), (qwen_path, QWEN_SHA), (args.text_dir/'train.jsonl', TEXT_SHA),
            (args.dense_manifest, DENSE_SHA)]
    for path, expected in pins:
        if sha(path) != expected: raise ValueError('pinned input hash mismatch')
    pm = json.loads((args.price_cache/'metrics.json').read_text())
    qm = json.loads((args.qwen_cache/'aggregate.json').read_text())
    manifest = json.loads(args.dense_manifest.read_text())
    if (pm.get('clock') != 'decision' or pm.get('documents') != 171
            or pm.get('cohort_id') != 'FED-PX6TX-ALL-CAL-REL5-DEC-train-v1'
            or pm['private_file_sha256'].get('train.npz') != PRICE_SHA
            or pm['input_sha256'].get('train_jsonl') != TEXT_SHA
            or qm.get('input_policy') != 'model-default-v2' or set(qm.get('splits', {})) != {'train'}
            or qm.get('private_file_sha256', {}).get('train.npz') != QWEN_SHA
            or qm.get('source_jsonl_sha256') != {'train': TEXT_SHA}):
        raise ValueError('price/Qwen metadata contract mismatch')
    contract, scales = manifest['contract'], manifest['scales']
    target_scale = np.asarray(scales['targets'])
    if (contract.get('clock') != 'decision' or contract.get('fit_end') != '2016-01-01'
            or contract.get('cohort_id') != 'SPX-PX6-CAL-GRID5-DEC-v1'
            or contract.get('select_end') != '2018-01-01'
            or pm['input_sha256'].get('prices') != contract.get('price_sha256')
            or not np.isfinite(scales['input']) or scales['input'] <= 0
            or target_scale.shape != (6,) or not np.isfinite(target_scale).all() or (target_scale <= 0).any()):
        raise ValueError('dense manifest contract/scales mismatch')
    source = {r['event_id']: r for r in load_rows(args.text_dir, 'train')}
    with np.load(price_path, allow_pickle=False) as p, np.load(qwen_path, allow_pickle=False) as q:
        ids = p['event_ids'].astype(str)
        if len(ids) != 171 or len(set(ids)) != 171 or set(ids) != set(source):
            raise ValueError('price event membership mismatch')
        rows = [source[i] for i in ids]
        for field in ('market_et', 'text_cutoff_utc'):
            if not np.array_equal(pd.to_datetime(p[field], utc=True), pd.to_datetime([r[field] for r in rows], utc=True)):
                raise ValueError(f'{field} differs between price and text')
        history, minutes, targets = p['history'], p['past_minutes'], p['returns']
        if (history.shape != (171,4,35) or minutes.shape != (171,35) or targets.shape != (171,6)
                or not all(np.isfinite(x).all() for x in (history, minutes, targets))):
            raise ValueError('price shape or finite check failed')
        bank, offsets, lengths = reorder_chunks(ids, q['event_ids'], q['chunk_embeddings'], q['doc_offsets'], q['doc_token_counts'])
        fit, dev, chronology = chronological_split(rows, physical_support(p['anchor_times'], minutes))
        if (len(fit) != 114 or len(dev) != 57 or chronology['fit_ids_sha256'] != FIT_IDS
                or chronology['dev_ids_sha256'] != DEV_IDS):
            raise ValueError('chronology differs from pinned reader audit')
        donors = previous_public(rows)
        current_age, past_age = event_ages(rows, p['anchor_times'], donors)
    instants = np.array([r['market_et'] for r in rows])
    weights = instant_weights(instants).astype(np.float32)
    standardized, mean, scale = fit_metadata(metadata(rows, lengths), fit, weights)
    args.out.mkdir(parents=True, exist_ok=False)
    pack = args.out/'prepared.npz'
    np.savez_compressed(pack, history=history, minutes=minutes, targets_bp=targets,
        metadata=standardized, fit_indices=fit.astype(np.int64), dev_indices=dev.astype(np.int64),
        weights=weights, chunk_embeddings=bank, doc_offsets=offsets, donor_indices=donors,
        current_age=current_age, past_age=past_age, event_ids=ids, release_instants=instants)
    audit = {'schema': 'event-distribution-inputs-v1', 'scope': 'original TRAIN only; inner fit/dev',
             'cohort_id': pm['cohort_id'], 'input_policy': qm['input_policy'], 'documents': len(ids),
             'chunks': len(bank), 'chronology': chronology,
             'preparer_source_sha256': sha(Path(__file__)),
             'dependency_sha256': {name: sha(ROOT / name) for name in (
                 'scripts/encode_fed_qwen_chunks.py', 'scripts/audit_fed_text_semantics.py',
                 'scripts/run_fed_joint_reader_pilot.py', 'scripts/run_fed_price_text_references.py',
                 'scripts/run_fed_text_information.py')},
             'source_sha256':
             {'price_train': PRICE_SHA, 'qwen_train': QWEN_SHA, 'train_jsonl': TEXT_SHA,
              'dense_manifest': DENSE_SHA}, 'prepared_npz_sha256': sha(pack),
             'metadata_scaler': {'weighted_fit_only': True, 'mean': mean.tolist(), 'scale': scale.tolist()},
             'dense_scales': {'input': scales['input'], 'targets': scales['targets']},
             'ages': 'log1p hours from recorded market release to current anchor+5min decision; prior is nearest available same-kind statement/minutes satisfying previous_public; zero with no prior',
             'weights': 'inverse count per original-train release instant',
             'limitations': 'Archive availability and text publication times are not independently certified; no validation or test inputs were opened.'}
    (args.out/'prepared.json').write_text(json.dumps(audit, sort_keys=True, indent=2, allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('price-cache', 'qwen-cache', 'text-dir', 'dense-manifest', 'out'):
        p.add_argument('--'+arg, type=Path, required=True)
    prepare(p.parse_args())


if __name__ == '__main__': main()
