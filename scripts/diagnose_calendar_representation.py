#!/usr/bin/env python3
"""Fit-only B02 diagnostics of an existing selected calendar-clock checkpoint.

No fitting or optimizer update. Counterfactuals measure functional dependence,
not predictive information or generalization. Per-window arrays stay private.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F

from data.decision_price_endpoints import (CHANNELS, CLOCK_IDS, calendar_anchor_indices,
    load_calendar_prices, make_clock_cohort)
from model.prediction_token_transformer import PredictionTokenTransformer


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def date_uniform_indices(times, limit):
    """One middle anchor per evenly spaced unique date, without target inspection."""
    dates = np.asarray(times).astype('datetime64[D]')
    unique = np.unique(dates)
    if limit < 2 or len(unique) < 2:
        raise ValueError('Need at least two selected dates')
    chosen = np.linspace(0, len(unique) - 1, min(limit, len(unique))).round().astype(int)
    return np.asarray([np.flatnonzero(dates == unique[i])[np.sum(dates == unique[i]) // 2]
                       for i in chosen], dtype=np.int64)


def hidden_statistics(hidden):
    """Center across examples at each position before estimating feature rank.

    Fixed temporal encodings alone must not create an apparent sample-variable
    representation. Rank concerns centered [example*position, feature] values,
    not a claim about all information available to an arbitrary decoder.
    """
    value = hidden.detach().double().cpu()
    centered = value - value.mean(dim=0, keepdim=True)
    flat = centered.flatten(0, 1)
    singular = torch.linalg.svdvals(flat)
    energy = singular.square()
    total = energy.sum()
    probabilities = energy / total if total > 0 else torch.zeros_like(energy)
    positive = probabilities > 0
    effective = torch.exp(-(probabilities[positive] * probabilities[positive].log()).sum()) if total > 0 else torch.tensor(0.)
    participation = total.square() / energy.square().sum() if total > 0 else torch.tensor(0.)
    return {'shape': list(value.shape), 'sample_centered_rms': float(centered.square().mean().sqrt()),
        'uncentered_rms': float(value.square().mean().sqrt()),
        'effective_rank_entropy': float(effective), 'effective_rank_participation': float(participation),
        'largest_singular_energy_fraction': float(probabilities.max()) if total > 0 else 0.,
        'rank_tolerance': 'singular values from FP64 values centered across examples at each token',
        'sample_centered_feature_variance_mean': float(centered.square().mean())}


def future_token_statistics(hidden):
    value = hidden.detach().double().cpu()
    pairs = {}
    for i in range(value.shape[1]):
        for j in range(i + 1, value.shape[1]):
            pairs[f'{5*(i+1)}m_{5*(j+1)}m'] = {
                'hidden_difference_rms': float((value[:, i] - value[:, j]).square().mean().sqrt()),
                'mean_hidden_cosine': float(F.cosine_similarity(value[:, i], value[:, j], dim=-1).mean())}
    return pairs


def counterfactuals(history, minutes):
    """Return transformed normalized OHLC and actual timestamp offsets.

    The first three conditions hold receiving-calendar PE fixed. The last
    permutes price/time pairs jointly; it is an architecture-invariance check.
    All are inference interventions, not separately trained baselines.
    """
    return {
        'zero_history_fixed_PE': (torch.zeros_like(history), minutes),
        'reverse_values_fixed_PE': (history.flip(-1), minutes),
        'next_selected_date_history_fixed_PE': (history.roll(-1, 0), minutes),
        'reverse_history_and_PE_pairs': (history.flip(-1), minutes.flip(-1))}


def module_gradient_statistics(model):
    grouped = {}
    for name, parameter in model.named_parameters():
        parts = name.split('.')
        key = '.'.join(parts[:2]) if parts[0] == 'layers' else parts[0]
        row = grouped.setdefault(key, {'parameters': 0, 'with_gradient': 0, 'gradient_sq': 0.,
                                       'parameter_sq': 0., 'finite': True})
        row['parameters'] += parameter.numel()
        row['parameter_sq'] += float(parameter.detach().double().square().sum())
        if parameter.grad is not None:
            row['with_gradient'] += parameter.numel()
            row['finite'] &= bool(torch.isfinite(parameter.grad).all())
            row['gradient_sq'] += float(parameter.grad.detach().double().square().sum())
    for row in grouped.values():
        row['gradient_l2'] = row.pop('gradient_sq') ** .5
        row['parameter_l2'] = row.pop('parameter_sq') ** .5
    return grouped


def diagnose(model, history, minutes, truth, input_scale, target_scale, batch_size):
    model.eval()
    captured = {'input_embedding': [], **{f'layer_{i+1}': [] for i in range(len(model.layers))},
                'final_norm': []}
    hooks = []
    for name, module in [('input_embedding', model.input_embedding),
            *[(f'layer_{i+1}', layer) for i, layer in enumerate(model.layers)],
            ('final_norm', model.final_norm)]:
        hooks.append(module.register_forward_hook(lambda module, inputs, output, key=name:
                                                  captured[key].append(output.detach().cpu())))
    def predict(x, t):
        pieces = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                pieces.append(model(x[start:start+batch_size], t[start:start+batch_size]).double().cpu())
        return torch.cat(pieces) * target_scale.detach().double().cpu()
    baseline = predict(history, minutes)
    for hook in hooks:
        hook.remove()
    activations = {name: torch.cat(pieces) for name, pieces in captured.items()}
    hidden = {}
    length = history.shape[-1]
    for name, activation in activations.items():
        if name == 'input_embedding':
            hidden[name] = {'past': hidden_statistics(activation)}
        else:
            hidden[name] = {'past': hidden_statistics(activation[:, :length]),
                            'future': hidden_statistics(activation[:, length:]),
                            'future_pairs': future_token_statistics(activation[:, length:])}
    interventions = {}
    private = {'baseline_prediction_bp': baseline.numpy()}
    for name, (x, t) in counterfactuals(history, minutes).items():
        prediction = predict(x, t)
        delta = prediction - baseline
        interventions[name] = {'prediction_delta_abs_mean_bp': float(delta.abs().mean()),
            'prediction_delta_rms_bp': float(delta.square().mean().sqrt()),
            'prediction_delta_max_abs_bp': float(delta.abs().max()),
            'delta_abs_mean_by_horizon_bp': delta.abs().mean(0).tolist()}
        private[name + '_prediction_bp'] = prediction.numpy()
    # A fixed +1bp shift of all OHLC of penultimate past bar, with origin scale
    # and other bars held fixed, is a small local input perturbation.
    local = history.clone()
    local[:, :, -2] += 1. / input_scale
    delta = predict(local, minutes) - baseline
    interventions['penultimate_OHLC_plus_1bp_fixed_PE'] = {
        'prediction_delta_abs_mean_bp': float(delta.abs().mean()),
        'prediction_delta_rms_bp': float(delta.square().mean().sqrt()),
        'delta_abs_mean_by_horizon_bp': delta.abs().mean(0).tolist()}
    private['penultimate_OHLC_plus_1bp_fixed_PE_prediction_bp'] = (baseline + delta).numpy()
    # Normalized SmoothL1 at selected weights, dropout disabled, no optimizer.
    # Batch losses weighted by examples give one sample-mean objective gradient.
    model.zero_grad(set_to_none=True)
    input_gradients, objective = [], 0.
    for start in range(0, len(history), batch_size):
        x = history[start:start+batch_size].detach().clone().requires_grad_(True)
        loss = F.smooth_l1_loss(model(x, minutes[start:start+batch_size]),
                                truth[start:start+batch_size] / target_scale)
        weighted = loss * len(x) / len(history)
        weighted.backward()
        objective += float(weighted.detach())
        input_gradients.append(x.grad.detach().double().cpu())
    gradients = torch.cat(input_gradients)
    result = {'hidden': hidden, 'interventions': interventions,
        'gradients': {'modules': module_gradient_statistics(model),
            'normalized_objective': objective,
            'input_gradient_l2': float(gradients.square().sum().sqrt()),
            'input_gradient_max_abs': float(gradients.abs().max()),
            'input_gradient_units': 'mean normalized SmoothL1 / normalized input unit',
            'finite_input_gradients': bool(torch.isfinite(gradients).all())},
        'baseline': {'prediction_mean_bp': baseline.mean(0).tolist(),
            'prediction_std_bp_population': baseline.std(0, unbiased=False).tolist(),
            'truth_std_bp_population': truth.detach().double().cpu().std(0, unbiased=False).tolist(),
            'fit_sample_mae_bp': float((baseline - truth.detach().double().cpu()).abs().mean())}}
    return result, private


def run(args):
    if args.device == 'cuda' and torch.cuda.device_count() != 1:
        raise RuntimeError('GPU diagnostics require exactly one visible GPU')
    if args.device == 'cpu' and args.samples > 16:
        raise ValueError('CPU mode is a <=16-date smoke only; use one GPU for full diagnostics')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    if config['clock'] != 'decision' or config['cohort_id'] != CLOCK_IDS['decision']:
        raise ValueError('This protocol is fixed to the completed DEC checkpoint')
    for source in ['data/decision_price_endpoints.py', 'data/dense_price_endpoints.py',
                   'model/prediction_token_transformer.py']:
        if sha(ROOT / source) != config['source_sha256'][source]:
            raise ValueError(f'Checkpoint construction source changed: {source}')
    boundary = config['folds']['fit']['upper_bar_end_inclusive']
    bars, ordinal, cleaning = load_calendar_prices(args.prices, upper=boundary)
    times = bars.date.to_numpy(dtype='datetime64[ns]')
    anchors = calendar_anchor_indices(times, ordinal, times[0], boundary)
    fit = make_clock_cohort(bars[CHANNELS].to_numpy(), times, anchors, 'decision')
    if hashlib.sha256(fit.times.tobytes()).hexdigest() != config['folds']['fit']['anchor_digest']:
        raise ValueError('Fit anchors differ from selected-checkpoint provenance')
    if hashlib.sha256(fit.returns.tobytes()).hexdigest() != config['folds']['fit']['target_digest']:
        raise ValueError('Fit targets differ from selected-checkpoint provenance')
    sample = date_uniform_indices(fit.times, args.samples)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    model = PredictionTokenTransformer(dropout=config['settings']['dropout']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    input_scale = float(checkpoint['input_scale'])
    target_scale = torch.as_tensor(checkpoint['target_scale'], device=device, dtype=torch.float32)
    history = torch.as_tensor(fit.history[sample] / input_scale, device=device)
    minutes = torch.as_tensor(fit.past_minutes[sample], device=device)
    truth = torch.as_tensor(fit.returns[sample], device=device, dtype=torch.float32)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result, private = diagnose(model, history, minutes, truth, input_scale, target_scale, args.batch_size)
    if any(not torch.equal(value, before[name]) for name, value in model.state_dict().items()):
        raise RuntimeError('Diagnostics modified checkpoint state')
    args.out.mkdir(parents=True, exist_ok=False)
    result.update({'run_id': 'calendar-representation-diagnostics-v1', 'code_commit': args.code_commit,
        'architecture': config['architecture'], 'cohort_id': config['cohort_id'],
        'checkpoint_sha256': sha(args.checkpoint), 'checkpoint_code_commit': config['code_commit'],
        'selected_epoch': checkpoint['selected_epoch'], 'price_sha256': config['price_sha256'],
        'source_sha256': {str(p): sha(ROOT / p) for p in [
            Path('scripts/diagnose_calendar_representation.py'), Path('model/prediction_token_transformer.py'),
            Path('data/decision_price_endpoints.py'), Path('data/dense_price_endpoints.py')]},
        'selection': {'method': 'one middle anchor on evenly spaced fit dates, target blind',
            'sample_rows': len(sample), 'sample_dates': len(sample), 'fit_total_rows': len(fit.times),
            'fit_first_time': str(fit.times[0]), 'fit_last_time': str(fit.times[-1]),
            'sample_anchor_sha256': hashlib.sha256(fit.times[sample].tobytes()).hexdigest(),
            'sample_target_sha256': hashlib.sha256(fit.returns[sample].tobytes()).hexdigest()},
        'environment': {'torch': torch.__version__, 'numpy': np.__version__,
            'device': args.device, 'precision': 'FP32 forward/backward; FP64 aggregate statistics',
            'batch_size': args.batch_size}, 'cleaning': cleaning,
        'weights_unchanged': True, 'optimizer_updates': 0,
        'original_validation_labels_computed': False, 'score_labels_computed': False,
        'market_test_scored': False,
        'limitations': ['Fit-only diagnostic on previously selected weights, not held-out prediction evidence.',
            'Interventions can be out of distribution; sensitivity does not establish useful information.',
            'Effective rank is sample/position-center dependent and is not a latent-collapse test.',
            'Gradients use eval mode without dropout and are not production training gradients.',
            'One anchor per date does not represent every intraday state.',
            'Modern FP32 diagnostic need not reproduce BF16 production outputs bitwise.']})
    (args.out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(args.out / 'private-diagnostics.npz', **private, truth_bp=fit.returns[sample],
                        anchor_times=fit.times[sample].astype(str), fit_indices=sample)
    print(json.dumps({'finished': True, 'samples': len(sample), 'checkpoint_sha256': result['checkpoint_sha256'],
                      'weights_unchanged': True, 'output': str(args.out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prices', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error('Positive batch size and thread count required')
    run(args)


if __name__ == '__main__':
    main()
