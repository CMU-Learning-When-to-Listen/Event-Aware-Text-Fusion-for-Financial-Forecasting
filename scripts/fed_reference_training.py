"""Train-only price/text reference inputs shared by CPU diagnostics."""
import hashlib
import json
from pathlib import Path
import sys
import types
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if 'model' not in sys.modules:
    model = types.ModuleType('model')
    model.__path__ = [str(ROOT / 'model')]
    sys.modules['model'] = model
from scripts.run_fed_price_text_references import price_features, physical_support
from scripts.run_fed_text_information import date_folds, full_embeddings
from scripts.audit_fed_text_semantics import previous_public
from scripts.encode_fed_qwen_chunks import load_rows, sha

def load_train(args, include_embeddings=False):
    """Replicate the original train half only; never call its train+val loader."""
    pm = json.loads((args.price_cache / 'metrics.json').read_text())
    qm = json.loads((args.qwen_cache / 'aggregate.json').read_text())
    pfile, tfile = args.price_cache / 'train.npz', args.qwen_cache / 'train.npz'
    if sha(pfile) != pm['private_file_sha256']['train.npz'] or sha(tfile) != qm['private_file_sha256']['train.npz']:
        raise ValueError('Audited cache bytes changed')
    source = load_rows(args.text_dir, 'train')
    source_map = {r['event_id']:r for r in source}
    with np.load(pfile, allow_pickle=False) as p, np.load(tfile, allow_pickle=False) as t:
        ids = p['event_ids'].astype(str)
        tids = t['event_ids'].astype(str)
        if len(ids) != 171 or len(set(ids)) != len(ids) or set(ids) != set(source_map):
            raise ValueError('Price/text membership mismatch')
        if len(set(tids)) != len(tids) or set(tids) != set(ids):
            raise ValueError('Qwen membership mismatch')
        rows = [source_map[event] for event in ids]
        lookup = {event:i for i,event in enumerate(tids)}
        order = [lookup[event] for event in ids]
        features = {'price':price_features(p['history'], p['past_minutes']),
                    'length':np.log1p(t['doc_token_counts'][order]).astype(float)[:,None]}
        if include_embeddings:
            features['full'] = full_embeddings(t)[order]
        supports = physical_support(p['anchor_times'], p['past_minutes'])
        _, initial = date_folds(rows, [set() for _ in rows])
        y = p['returns'][:, [3, 5]].astype(float)
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite targets')
    prior = previous_public(rows)
    mask = prior >= 0
    if include_embeddings:
        features['delta'] = (features['full'] - features['full'][np.maximum(prior, 0)]) * mask[:,None]
    gap = np.zeros(len(rows))
    for j, k in enumerate(prior):
        if k >= 0:
            gap[j] = (pd.Timestamp(rows[j]['market_et']) - pd.Timestamp(rows[k]['market_et'])).total_seconds() / 86400
    features['availability'] = np.column_stack([features['length'], mask, np.log1p(gap)])
    folds, audit = date_folds(rows, supports)
    if audit['date_blocks'] != initial['date_blocks']:
        raise ValueError('Date boundaries changed')
    paths = {'price_audit':args.price_cache / 'metrics.json', 'qwen_aggregate':args.qwen_cache / 'aggregate.json',
             'train_jsonl':args.text_dir / 'train.jsonl', 'price_train':pfile, 'qwen_train':tfile}
    sources = ['scripts/fed_reference_training.py', 'scripts/run_fed_price_text_references.py',
               'scripts/run_fed_text_information.py', 'scripts/audit_fed_text_semantics.py',
               'scripts/encode_fed_qwen_chunks.py']
    provenance = {'cohort_id':pm['cohort_id'], 'documents':len(rows), 'folds':audit,
        'qwen_input_policy':'raw-content-v1 (historical cache)', 'input_sha256':{k:sha(v) for k,v in paths.items()},
        'source_sha256':{p:sha(ROOT / p) for p in sources},
        'target_sha256':hashlib.sha256(y.tobytes()).hexdigest(), 'novelty_with_previous':int(mask.sum()),
        'validation_opened':False, 'test_opened':False}
    return rows, features, y, folds, provenance
