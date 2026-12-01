#!/usr/bin/env python3
"""Freeze four-arm predictions, then score reused development outcomes once."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer, JointEarlyFusion
from scripts.prepare_calendar_optimization_inputs import sha
from scripts.run_event_distribution_adaptation import forward_event, tensor_state_digest

ARMS = ('joint-Metadata', 'joint-Text', 'detached-Metadata', 'detached-Text')
BASES = ('joint-Price', 'detached-Price')
HORIZONS = (5, 10, 15, 20, 25, 30)
SOURCES = ('scripts/run_event_distribution_score.py', 'scripts/run_event_distribution_adaptation.py',
           'scripts/run_event_distribution_refit.py', 'scripts/prepare_event_distribution_development.py',
           'model/event_distribution_fusion.py', 'model/prediction_token_transformer.py',
           'scripts/prepare_event_distribution_inputs.py')


def dump_new(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def source_hashes():
    return {p: sha(ROOT / p) for p in SOURCES}


def checked_freeze(path, pin):
    if sha(path) != pin:
        raise ValueError('Frozen refit receipt changed')
    data = json.loads(path.read_text())
    if data.get('schema') != 'event-distribution-refit-freeze-v1' or data.get('status') != 'complete' or set(data.get('arms', {})) != set(ARMS):
        raise ValueError('Four complete refits are required')
    for name, digest in data.get('source_sha256', {}).items():
        if sha(ROOT / name) != digest:
            raise ValueError('Frozen refit source changed: ' + name)
    scaler = data['metadata_scaler']
    if not scaler['weighted_all_training'] or np.asarray(scaler['mean']).shape != (15,) or np.asarray(scaler['scale']).shape != (15,):
        raise ValueError('Full-training metadata scaler missing')
    if not np.isfinite(scaler['mean']).all() or not np.isfinite(scaler['scale']).all() or np.any(np.asarray(scaler['scale']) <= 0):
        raise ValueError('Invalid metadata scaler')
    for name in ARMS:
        arm = data['arms'][name]
        checkpoint = path.parent / arm['checkpoint_path']
        status_file = path.parent / arm['status_path']
        if sha(checkpoint) != arm['checkpoint_sha256'] or sha(status_file) != arm['status_sha256']:
            raise ValueError('Refit file changed: ' + name)
        status = json.loads(status_file.read_text())
        if status.get('status') != 'complete' or status.get('checkpoint_sha256') != arm['checkpoint_sha256']:
            raise ValueError('Incomplete refit: ' + name)
    return data


def block_interval(values, weights, instants, block, draws=2000):
    """Circular date-block percentile interval; positive means candidate gains."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    dates, inverse = np.unique(np.asarray(instants).astype(str).astype('U10'), return_inverse=True)
    if len(dates) == 0 or values.shape != weights.shape or not np.isfinite(values).all() or (weights <= 0).any():
        raise ValueError('Invalid paired errors')
    num = np.bincount(inverse, weights=weights * values)
    den = np.bincount(inverse, weights=weights)
    rng = np.random.default_rng(20261128)
    means = []
    for _ in range(draws):
        starts = rng.integers(0, len(dates), size=int(np.ceil(len(dates) / block)))
        ids = ((starts[:, None] + np.arange(block)) % len(dates)).ravel()[:len(dates)]
        means.append(num[ids].sum() / den[ids].sum())
    return {'gain_bp': float(num.sum() / den.sum()), 'date_block_length': block,
            'resamples': draws, 'ci95_bp': np.quantile(means, [.025, .975]).tolist()}


def metrics_and_contrasts(y, predictions, quantiles, weights, instants):
    if y.ndim != 2 or y.shape[1] != 6 or not np.isfinite(y).all():
        raise ValueError('Expected six finite return targets')
    metrics, errors = {}, {}
    for name in (*ARMS, *BASES):
        p, q = predictions[name], quantiles[name]
        if p.shape != y.shape or q.shape != (*y.shape, 3) or not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError('Invalid forecasts: ' + name)
        if np.any(np.diff(q, axis=-1) < 0) or not np.array_equal(q[..., 1], p):
            raise ValueError('Invalid quantile order or median: ' + name)
        absolute = np.abs(y.astype(float) - p.astype(float))
        horizon = np.average(absolute, axis=0, weights=weights)
        errors[name] = absolute[:, [3, 5]].mean(axis=1)
        loss = []
        for i, tau in enumerate((.1, .5, .9)):
            residual = y.astype(float) - q[..., i].astype(float)
            loss.append(np.maximum(tau * residual, (tau - 1) * residual))
        pinball = np.average(np.stack(loss, -1).mean(axis=(1, 2)), weights=weights)
        metrics[name] = {'primary_20_30_mae_bp': float(horizon[[3, 5]].mean()),
                         'mae_by_horizon_bp': {str(h): float(v) for h, v in zip(HORIZONS, horizon)},
                         'secondary_six_horizon_mean_pinball_bp': float(pinball),
                         'secondary_80pct_coverage': float(np.average(((y >= q[..., 0]) & (y <= q[..., 2])).mean(axis=1), weights=weights))}
    pairs = [(mode+'-Text', mode+'-Metadata') for mode in ('joint', 'detached')]
    pairs += [(mode+'-'+arm, mode+'-Price') for mode in ('joint', 'detached') for arm in ('Metadata', 'Text')]
    pairs += [('joint-'+arm, 'detached-'+arm) for arm in ('Metadata', 'Text', 'Price')]
    contrasts = {candidate+'_vs_'+baseline:
                 {str(b): block_interval(errors[baseline] - errors[candidate], weights, instants, b) for b in (5, 10)}
                 for candidate, baseline in pairs}
    interaction = (errors['joint-Metadata'] - errors['joint-Text']) - (errors['detached-Metadata'] - errors['detached-Text'])
    contrasts['joint_minus_detached_text_gain'] = {str(b): block_interval(interaction, weights, instants, b) for b in (5, 10)}
    return metrics, contrasts


def predict(a):
    if not re.fullmatch(r'[0-9a-f]{40}', a.code_commit) or subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip() != a.code_commit:
        raise ValueError('Exact prediction source commit required')
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Exactly one BF16 CUDA GPU required')
    fr = checked_freeze(a.freeze, a.freeze_sha256)
    if sha(a.audit) != a.audit_sha256 or sha(a.training_audit) != fr['event_audit_sha256']:
        raise ValueError('Input audit changed')
    audit = json.loads(a.audit.read_text())
    if audit.get('schema') != 'event-distribution-development-inputs-v1' or audit['freeze_sha256'] != a.freeze_sha256 or sha(a.features) != audit['features_sha256']:
        raise ValueError('Development feature audit mismatch')
    if audit['preparer_source_sha256'] != sha(ROOT/'scripts/prepare_event_distribution_development.py'):
        raise ValueError('Development preparer source changed')
    for name, digest in audit['dependency_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Development dependency changed: ' + name)
    training = json.loads(a.training_audit.read_text())
    input_scale = float(training['dense_scales']['input'])
    target_scales = training['dense_scales']['targets']
    with np.load(a.features, allow_pickle=False) as z:
        if any('target' in k or k == 'truth' for k in z.files):
            raise ValueError('Feature file contains outcomes')
        d = {k: z[k].copy() for k in z.files}
    indices = d['eval_indices']
    if d['history'].shape != (320, 4, 35) or d['minutes'].shape != (320, 35) or d['metadata'].shape != (320, 15) or not np.array_equal(indices, np.arange(171, 320)):
        raise ValueError('Development population mismatch')
    if len(set(d['event_ids'].astype(str))) != 320:
        raise ValueError('Duplicate event IDs')
    a.out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    predictions, quantiles, model_fingerprints = {}, {}, {}
    for name in ARMS:
        mode, arm = name.split('-')
        state = torch.load(a.freeze.parent / fr['arms'][name]['checkpoint_path'], map_location='cpu', weights_only=False)
        base = DistributionPriceTransformer(target_scales)
        model = JointEarlyFusion(target_scales, foundation=base)
        model.load_state_dict(state['model'])
        model_fingerprints[name] = tensor_state_digest(model.state_dict())
        if model_fingerprints[name] != fr['arms'][name]['final_tensor_sha256']:
            raise ValueError('Refit tensors differ: ' + name)
        if tensor_state_digest(model.price.state_dict()) != fr['arms'][name]['frozen_base_tensor_sha256']:
            raise ValueError('Immutable price tensors differ: ' + name)
        model = model.to(device).eval()
        points, qs, price_points, price_qs = [], [], [], []
        with torch.no_grad():
            for start in range(0, len(indices), 32):
                ix = indices[start:start+32]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = forward_event(model, d, ix, device, input_scale, arm == 'Metadata')
                    price = model.price_only(torch.as_tensor(d['history'][ix], device=device, dtype=torch.float32) / input_scale, torch.as_tensor(d['minutes'][ix], device=device, dtype=torch.float32))
                points.append(out['median'].float().cpu().numpy()); qs.append(out['quantiles'].float().cpu().numpy())
                price_points.append(price['median'].float().cpu().numpy()); price_qs.append(price['quantiles'].float().cpu().numpy())
        predictions[name], quantiles[name] = np.concatenate(points), np.concatenate(qs)
        bp, bq = np.concatenate(price_points), np.concatenate(price_qs)
        baseline = mode+'-Price'
        if baseline in predictions and (not np.array_equal(predictions[baseline], bp) or not np.array_equal(quantiles[baseline], bq)):
            raise ValueError('Immutable price path differs within pair')
        predictions[baseline], quantiles[baseline] = bp, bq
        del model
    arrays = {'event_ids': d['event_ids'][indices], 'release_instants': d['release_instants'][indices], 'weights': d['weights'][indices]}
    arrays.update(predictions); arrays.update({k+'_quantiles': v for k, v in quantiles.items()})
    np.savez_compressed(a.out/'predictions.npz', **arrays)
    dump_new(a.out/'frozen-predictions.json', {'schema': 'event-distribution-frozen-predictions-v1',
        'status': 'frozen', 'code_commit': a.code_commit, 'source_sha256': source_hashes(),
        'freeze_sha256': a.freeze_sha256, 'development_audit_sha256': a.audit_sha256,
        'predictions_sha256': sha(a.out/'predictions.npz'), 'labels_sha256': audit['labels_sha256'],
        'model_tensor_sha256': model_fingerprints, 'development_labels_opened': False,
        'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)}})


def score(a):
    checked_freeze(a.freeze, a.freeze_sha256)
    receipt_file = a.predictions/'frozen-predictions.json'
    if sha(receipt_file) != a.predictions_receipt_sha256:
        raise ValueError('Prediction receipt changed')
    receipt = json.loads(receipt_file.read_text())
    if receipt.get('schema') != 'event-distribution-frozen-predictions-v1' or receipt.get('status') != 'frozen' or receipt['freeze_sha256'] != a.freeze_sha256 or receipt['source_sha256'] != source_hashes() or receipt['development_labels_opened']:
        raise ValueError('Predictions not frozen with current source')
    if sha(a.predictions/'predictions.npz') != receipt['predictions_sha256']:
        raise ValueError('Frozen predictions changed')
    if a.out.exists():
        raise FileExistsError('Score output already exists')
    marker = {'freeze_sha256': a.freeze_sha256, 'predictions_receipt_sha256': a.predictions_receipt_sha256, 'status': 'started'}
    dump_new(a.freeze.parent/'development-scoring-started.json', marker)
    a.out.mkdir(parents=True, exist_ok=False)
    dump_new(a.out/'scoring-started.json', marker)
    # First label access occurs after the exclusive campaign-wide marker above.
    if sha(a.labels) != receipt['labels_sha256']:
        raise ValueError('Isolated outcome bytes changed')
    with np.load(a.labels, allow_pickle=False) as z:
        ids, y = z['event_ids'].astype(str), z['truth'].copy()
    with np.load(a.predictions/'predictions.npz', allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    if len(ids) != 149 or not np.array_equal(ids, d['event_ids'].astype(str)):
        raise ValueError('Frozen forecast and outcome order mismatch')
    instants, weights = d['release_instants'], d['weights']
    _, inverse, counts = np.unique(instants.astype(str), return_inverse=True, return_counts=True)
    if not np.allclose(weights, 1/counts[inverse], rtol=1e-6, atol=1e-7):
        raise ValueError('Release-instant weights changed')
    metrics, contrasts = metrics_and_contrasts(y, {k: d[k] for k in (*ARMS, *BASES)}, {k: d[k+'_quantiles'] for k in (*ARMS, *BASES)}, weights, instants)
    np.savez_compressed(a.out/'private-scored-predictions.npz', truth=y, **d)
    dump_new(a.out/'metrics.json', {'status': 'completed_exploratory', 'documents': 149,
        'dates': len(set(instants.astype(str).astype('U10'))), 'release_instants': len(set(instants.astype(str))),
        'metrics': metrics, 'paired_gain': contrasts, 'primary': 'joint-Text_vs_joint-Metadata',
        'freeze_sha256': a.freeze_sha256, 'predictions_receipt_sha256': a.predictions_receipt_sha256,
        'private_prediction_sha256': sha(a.out/'private-scored-predictions.npz'),
        'uncertainty': '2000 circular date-block resamples; percentile95 intervals at5/10date blocks, no multiple-comparison correction',
        'limitation': 'Repeatedly exposed development outcomes, selection effects and information-clock/version uncertainty; no independent confirmation or causal component attribution.'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest='stage', required=True)
    pred = stages.add_parser('predict')
    for arg in ('freeze', 'features', 'audit', 'training-audit', 'out'):
        pred.add_argument('--'+arg, type=Path, required=True)
    for arg in ('freeze-sha256', 'audit-sha256', 'code-commit'):
        pred.add_argument('--'+arg, required=True)
    sc = stages.add_parser('score')
    for arg in ('freeze', 'predictions', 'labels', 'out'):
        sc.add_argument('--'+arg, type=Path, required=True)
    for arg in ('freeze-sha256', 'predictions-receipt-sha256'):
        sc.add_argument('--'+arg, required=True)
    a = p.parse_args()
    return predict(a) if a.stage == 'predict' else score(a)


if __name__ == '__main__':
    main()
