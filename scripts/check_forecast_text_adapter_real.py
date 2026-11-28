"""Real-width CPU reader smoke using TRAIN inputs only; no market targets scored."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from model.forecast_text_adapter import ForecastJointMLP, PriceQueryTextResidual
from model.prediction_token_transformer import PredictionTokenTransformer
from scripts.encode_fed_qwen_chunks import sha
from scripts.run_fed_text_information import full_embeddings, write_json


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    price_info = json.loads((args.price_cache / 'metrics.json').read_text())
    qwen_info = json.loads((args.qwen_cache / 'aggregate.json').read_text())
    checkpoint_metrics = json.loads(args.checkpoint_metrics.read_text())
    if sha(args.price_cache / 'train.npz') != price_info['private_file_sha256']['train.npz']:
        raise ValueError('Price-cache hash mismatch')
    if sha(args.qwen_cache / 'train.npz') != qwen_info['private_file_sha256']['train.npz']:
        raise ValueError('Text-cache hash mismatch')
    if sha(args.checkpoint) != checkpoint_metrics['best_checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state['config']['clock'] != 'embargo':
        raise ValueError('This functional smoke uses the matched EMB preprocessing')
    if sha(ROOT / 'model/prediction_token_transformer.py') != state['config']['source_sha256']['model/prediction_token_transformer.py']:
        raise ValueError('Price encoder source changed')
    prices = np.load(args.price_cache / 'train.npz', allow_pickle=False)
    text = np.load(args.qwen_cache / 'train.npz', allow_pickle=False)
    price_ids, text_ids = prices['event_ids'].astype(str), text['event_ids'].astype(str)
    lookup = {event: i for i, event in enumerate(text_ids)}
    offsets = text['doc_offsets']
    all_lengths = np.array([offsets[lookup[event] + 1] - offsets[lookup[event]] for event in price_ids])
    rank = np.argsort(all_lengths, kind='stable')
    selected = rank[np.linspace(0, len(rank) - 1, min(args.documents, len(rank))).round().astype(int)]
    text_indices = np.array([lookup[price_ids[i]] for i in selected])
    lengths = [int(offsets[i + 1] - offsets[i]) for i in text_indices]
    width = text['chunk_embeddings'].shape[-1]
    if width != 1024:
        raise ValueError('Expected actual pinned Qwen1024d cache')
    chunks = torch.zeros(len(selected), max(lengths) + 1, width)
    available = torch.zeros(chunks.shape[:2], dtype=torch.bool)
    for row, i in enumerate(text_indices):
        chunks[row, :lengths[row]] = torch.as_tensor(text['chunk_embeddings'][offsets[i]:offsets[i+1]].astype(np.float32))
        available[row, :lengths[row]] = True
    order = torch.arange(chunks.shape[1]).expand(len(selected), -1).float()
    decisions = (pd.DatetimeIndex(prices['anchor_times'][selected]).tz_localize('America/New_York')
                 + pd.Timedelta(minutes=5)).tz_convert('UTC')
    cutoffs = pd.DatetimeIndex(prices['text_cutoff_utc'][selected])
    ages = torch.tensor(np.asarray((decisions - cutoffs).total_seconds() / 60), dtype=torch.float32)
    ages = ages[:, None].expand_as(available)
    history = torch.tensor(prices['history'][selected] / state['input_scale'])
    minutes = torch.tensor(prices['past_minutes'][selected])
    backbone = PredictionTokenTransformer().eval()
    backbone.load_state_dict(state['state_dict'])
    readers = {'joint_mlp': ForecastJointMLP().eval(), 'cross_attention': PriceQueryTextResidual(dropout=0).eval()}
    with torch.inference_mode():
        queries = backbone.encode(history, minutes)[:, 35:]
        pooled = torch.tensor(full_embeddings(text)[text_indices].astype(np.float32))
        first = readers['joint_mlp'](queries, pooled)
        second = readers['cross_attention'](queries, chunks, available, order, ages)
        torch.testing.assert_close(first, torch.zeros_like(first), rtol=0, atol=0)
        torch.testing.assert_close(second, torch.zeros_like(second), rtol=0, atol=0)
        readers['cross_attention'].readout[-1].weight.fill_(.001)
        original = readers['cross_attention'](queries, chunks, available, order, ages)
        altered = chunks.clone(); altered[~available] = float('nan')
        result = readers['cross_attention'](queries, altered, available, order, ages)
        torch.testing.assert_close(original, result, rtol=0, atol=0)
    files = ['scripts/check_forecast_text_adapter_real.py', 'model/forecast_text_adapter.py',
             'model/prediction_token_transformer.py', 'scripts/run_fed_text_information.py']
    write_json(args.out / 'metrics.json', {'code_commit': args.code_commit,
        'source_sha256': {p: sha(ROOT / p) for p in files},
        'price_cohort_id': price_info['cohort_id'], 'documents': len(selected),
        'selection': 'target-blind equally spaced chunk-count ranks among training documents, includes shortest/longest',
        'price_query_shape': list(queries.shape), 'text_chunk_shape': list(chunks.shape),
        'text_dimension': width, 'future_positions': 6, 'available_chunk_counts': lengths,
        'document_age_minutes_min_max': [float(ages.min()), float(ages.max())],
        'parameters': {k: sum(p.numel() for p in v.parameters()) for k, v in readers.items()},
        'zero_correction_identity': True, 'unavailable_padding_nan_invariance': True,
        'finite_price_queries': bool(torch.isfinite(queries).all()),
        'checkpoint_sha256': sha(args.checkpoint), 'cache_hashes_verified': True,
        'price_checkpoint_training_end': state['config']['folds']['fit']['upper_bar_end_inclusive'],
        'optimizer_updates': 0, 'market_targets_used': False, 'validation_inputs_loaded': False,
        'environment': {'torch': torch.__version__, 'numpy': np.__version__, 'device': 'cpu', 'precision': 'FP32'},
        'limitations': ['Functional smoke only; no market forecast accuracy or text-value measurement.',
            'This selected full-era backbone must not be reused for early inner-fold selection if it consumed later inner labels.',
            'Readout was set manually only to test padding invariance, not fitted or proposed as a market checkpoint.']})
    print(json.dumps({'passed': True, 'documents': len(selected), 'text_dimension': width, 'queries': list(queries.shape)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('price-cache', 'qwen-cache', 'checkpoint', 'checkpoint-metrics', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--documents', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.documents <= 16:
        parser.error('Functional smoke is bounded to1..16 training documents')
    run(args)
