#!/usr/bin/env python3
"""Bounded batch/LR and loss screen on old-train development; score accessed only for the select winner."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data.decision_price_endpoints import (CLOCK_IDS, CHANNELS, PRICE_SHA256, TRAIN_END,
    calendar_anchor_indices, load_calendar_prices, make_clock_cohort)
from model.prediction_token_transformer import PredictionTokenTransformer

HORIZONS = (5, 10, 15, 20, 25, 30)
RECIPES = {
    **{f'b{b}-lr{tag}': dict(batch_size=b, lr=lr, objective='smooth')
       for b in (2048, 8192, 144244) for tag, lr in [('3e4', 3e-4), ('1e3', 1e-3)]},
    'b2048-lr3e4-mae': dict(batch_size=2048, lr=3e-4, objective='mae'),
}
MICROBATCH = 2048

def training_objective(prediction, target, target_scale, objective):
    if objective == 'smooth':
        return F.smooth_l1_loss(prediction, target)
    if objective == 'mae':
        scale = torch.as_tensor(target_scale, dtype=torch.float32, device=prediction.device)
        return ((prediction.float() - target.float()).abs() * scale).mean() / scale.mean()
    raise ValueError(objective)

SETTINGS = dict(seed=0, d_model=128, depth=4, nhead=4, dim_feedforward=512,
                dropout=.1, batch_size=2048, max_epochs=60, max_training_seconds=1800,
                lr=3e-4, min_lr=3e-5, weight_decay=.01, clip_norm=1.,
                warmup_epochs=2, patience=10, min_epochs=10)
FOLD_BOUNDS = (np.datetime64('2016-01-01'), np.datetime64('2018-01-01'))


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save_torch(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def build_screen_folds(bars, ordinal, clock):
    """Purge the entire j-35..j+6 support at each fixed development boundary."""
    times = bars.date.to_numpy(dtype='datetime64[ns]')
    if np.any(times + np.timedelta64(5, 'm') > np.datetime64(TRAIN_END)):
        raise ValueError('Development construction must exclude original validation prices')
    values = bars[CHANNELS].to_numpy(dtype=np.float64)
    boundaries = [times[0], *FOLD_BOUNDS]
    folds, report = {}, {}
    for index, name in enumerate(('fit', 'select')):
        anchors, selection = calendar_anchor_indices(times, ordinal, boundaries[index], boundaries[index + 1], True)
        if not len(anchors):
            raise ValueError(f'No windows in development {name} fold')
        cohort = make_clock_cohort(values, times, anchors, clock)
        folds[name] = cohort
        used = np.flatnonzero(cohort.used_bar_mask)
        report[name] = {**selection, 'lower_bar_start_inclusive': str(boundaries[index]),
            'upper_bar_end_inclusive': str(boundaries[index + 1]),
            'first_anchor': str(cohort.times[0]), 'last_anchor': str(cohort.times[-1]),
            'first_support_start': str(times[used[0]]),
            'last_support_end': str(times[used[-1]] + np.timedelta64(5, 'm')),
            'dates': len(np.unique(cohort.times.astype('datetime64[D]'))),
            'anchor_digest': hashlib.sha256(cohort.times.tobytes()).hexdigest(),
            'target_digest': hashlib.sha256(cohort.returns.tobytes()).hexdigest()}
    shared = {f'{a}_{b}': int((folds[a].used_bar_mask & folds[b].used_bar_mask).sum())
              for a, b in [('fit', 'select')]}
    if any(shared.values()):
        raise ValueError('Development folds share union-support price bars')
    return folds, {'folds': report, 'cross_fold_shared_bars': shared}


def fit_scales(fit):
    return (max(1e-8, float(np.sqrt(np.mean(fit.history.astype(np.float64) ** 2)))),
            np.maximum(1e-8, np.sqrt(np.mean(fit.returns ** 2, axis=0))))


def example_lr(examples, fit_size):
    progress = examples / fit_size
    if progress < SETTINGS['warmup_epochs']:
        return SETTINGS['lr'] * progress / SETTINGS['warmup_epochs']
    phase = min(1., (progress - SETTINGS['warmup_epochs']) /
                (SETTINGS['max_epochs'] - SETTINGS['warmup_epochs']))
    return SETTINGS['min_lr'] + .5 * (SETTINGS['lr'] - SETTINGS['min_lr']) * (1 + math.cos(math.pi * phase))


def select_checkpoint(curves):
    """Only complete-epoch SELECT metrics can choose weights; no score argument."""
    eligible = [r for r in curves if r['complete_epoch']]
    if not eligible:
        raise RuntimeError('No complete epoch available for checkpoint selection')
    return min(eligible, key=lambda r: (r['select_mean_mae_bp'], r['epoch']))['epoch']


def metrics(truth, prediction):
    if truth.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError('Expected finite matched forecasts')
    mae = np.abs(truth - prediction).mean(axis=0)
    return {'mean_mae_bp': float(mae.mean()),
            'mae_by_horizon_bp': {str(h): float(v) for h, v in zip(HORIZONS, mae)}}


def evaluate(model, cohort, input_scale, target_scale, device):
    model.eval()
    pieces = []
    with torch.inference_mode():
        for start in range(0, len(cohort.history), MICROBATCH):
            end = start + MICROBATCH
            x = torch.as_tensor(cohort.history[start:end] / input_scale, device=device)
            t = torch.as_tensor(cohort.past_minutes[start:end], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                pieces.append(model(x, t).float().cpu().numpy())
    normalized = np.concatenate(pieces).astype(np.float64)
    prediction = normalized * target_scale
    error = np.abs(normalized - cohort.returns / target_scale)
    smooth = np.where(error < 1., .5 * error ** 2, error - .5).mean()
    return prediction, {'normalized_smooth_l1': float(smooth), **metrics(cohort.returns, prediction)}



def run(args):
    observer = getattr(args, 'observer', None)
    deadline = getattr(args, 'deadline', None)
    if args.resume:
        if (not (args.out / 'resume-last.pt').exists() or (args.out / 'metrics.json').exists()
                or (args.out / 'score-started.json').exists()):
            raise ValueError('Resume requires an unfinished run with resume-last.pt')
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    bars, ordinal, cleaning = load_calendar_prices(args.prices, upper=np.datetime64('2018-01-01'))
    folds, fold_audit = build_screen_folds(bars, ordinal, args.clock)
    input_scale, target_scale = fit_scales(folds['fit'])
    median = np.median(folds['fit'].returns, axis=0)
    sources = {str(p): sha(ROOT / p) for p in [Path('scripts/run_calendar_optimization.py'),
        Path('data/decision_price_endpoints.py'), Path('data/dense_price_endpoints.py'),
        Path('model/prediction_token_transformer.py')]}
    config = {'run_id': getattr(args, 'run_id', 'calendar-optimization-v1'), 'recipe': args.recipe, 'clock': args.clock,
        'cohort_id': CLOCK_IDS[args.clock], 'code_commit': args.code_commit, 'source_sha256': sources,
        'price_sha256': PRICE_SHA256, 'architecture': 'none+Transformer128x4~none~none',
        'settings': SETTINGS, 'precision': 'FP32 parameters/optimizer; BF16 CUDA autocast',
        'objective': RECIPES[args.recipe]['objective'],
        'objective_definition': 'smooth: per-horizon RMS normalized SmoothL1; mae: raw bp MAE / mean fit target RMS',
        'microbatch': MICROBATCH, 'batch_policy': 'one AdamW step per logical batch; weighted microbatch gradients',
        'selection_policy': 'all recipes SELECT only; separate root-selected winner can score after screen freezes',
        'input_scale_policy': 'this clock fit-history RMS; the clock effect includes the normalization change',
        'input_scale': input_scale, 'target_scale': target_scale.tolist(), 'fit_median_bp': median.tolist(),
        'schedule': 'examples seen: 2 fit epochs warmup, cosine through epoch60 to one-tenth initial LR',
        'time_cap': '1800 cumulative optimizer-step seconds; evaluation/IO excluded; checked between batches',
        'score_policy': 'no score constructed/evaluated during recipe fit; selected winner scored separately',
        'original_validation_labels_computed': False, 'market_test_scored': False,
        'bar_clock': 'bar-start ET inferred, not vendor confirmed; PE uses bar-end UTC offsets',
        'cleaning': cleaning, **fold_audit}
    if args.resume and json.loads((args.out / 'config.json').read_text()) != config:
        raise ValueError('Resume input/config/source provenance changed')
    write_json(args.out / 'config.json', config)
    if observer and hasattr(observer, 'configure'):
        observer.configure(config)
    if args.audit_only:
        print(json.dumps(config, indent=2), flush=True)
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one GPU required; no CPU or batch-size substitution')
    torch.manual_seed(SETTINGS['seed'])
    torch.cuda.manual_seed_all(SETTINGS['seed'])
    np.random.seed(SETTINGS['seed'])
    random.seed(SETTINGS['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    model = PredictionTokenTransformer(depth=4, dropout=.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS['lr'], weight_decay=SETTINGS['weight_decay'], fused=True)
    generator = torch.Generator().manual_seed(SETTINGS['seed'])
    fit = folds['fit']
    x = torch.as_tensor((fit.history / input_scale).astype(np.float32), device=device)
    t = torch.as_tensor(fit.past_minutes, device=device)
    y = torch.as_tensor((fit.returns / target_scale).astype(np.float32), device=device)
    epoch, cursor, examples, updates, train_seconds, elapsed_before = 0, 0, 0, 0, 0., 0.
    memory_before = {'allocated': 0, 'reserved': 0}
    curves, order = [], torch.randperm(len(x), generator=generator)
    if args.resume:
        state = torch.load(args.out / 'resume-last.pt', map_location='cpu', weights_only=False)
        if state['config'] != config or state['input_scale'] != input_scale or list(state['target_scale']) != target_scale.tolist():
            raise ValueError('Resume checkpoint metadata mismatch')
        model.load_state_dict(state['state_dict'])
        opt.load_state_dict(state['optimizer_state_dict'])
        epoch, cursor, examples, updates = (state[k] for k in ('epoch', 'cursor', 'examples', 'updates'))
        train_seconds, elapsed_before, curves, order = (state[k] for k in ('train_seconds', 'elapsed_seconds', 'curves', 'order'))
        generator.set_state(state['generator_state'])
        torch.set_rng_state(state['torch_rng_state'])
        torch.cuda.set_rng_state_all(state['cuda_rng_states'])
        memory_before = state['memory_peak']
        if state['best_checkpoint'] is not None:
            save_torch(args.out / 'best.pt', state['best_checkpoint'])
        pd.DataFrame(curves).to_csv(args.out / 'learning-curves.csv', index=False)
        # Discard step rows written after the last durable resume checkpoint.
        log = pd.read_csv(args.out / 'optimizer-steps.csv')
        log[log['update'] <= updates].to_csv(args.out / 'optimizer-steps.csv', index=False)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def save_resume():
        save_torch(args.out / 'resume-last.pt', {'state_dict': model.state_dict(), 'optimizer_state_dict': opt.state_dict(),
            'epoch': epoch, 'cursor': cursor, 'examples': examples, 'updates': updates,
            'train_seconds': train_seconds, 'elapsed_seconds': elapsed_before + time.perf_counter() - started,
            'curves': curves, 'order': order, 'generator_state': generator.get_state(),
            'torch_rng_state': torch.get_rng_state(), 'cuda_rng_states': torch.cuda.get_rng_state_all(),
            'input_scale': input_scale, 'target_scale': target_scale.tolist(), 'config': config,
            'memory_peak': {'allocated': max(memory_before['allocated'], torch.cuda.max_memory_allocated()),
                            'reserved': max(memory_before['reserved'], torch.cuda.max_memory_reserved())},
            'best_checkpoint': torch.load(args.out / 'best.pt', map_location='cpu', weights_only=False)
                               if (args.out / 'best.pt').exists() else None})
        if observer:
            observer.checkpoint(args.out)

    steps_path = args.out / 'optimizer-steps.csv'
    with steps_path.open('a' if args.resume else 'w', newline='') as stream:
        writer = csv.writer(stream)
        if not args.resume:
            writer.writerow(['update', 'epoch_in_progress', 'examples_seen', 'batch_size', 'training_objective',
                             'gradient_norm_before_clip', 'learning_rate', 'step_seconds', 'training_seconds', 'elapsed_seconds'])
        stop_reason = 'max_epochs'
        last_checkpoint = time.monotonic()
        while epoch < SETTINGS['max_epochs']:
            if deadline is not None and time.monotonic() >= deadline:
                stop_reason = 'campaign_budget'
                break
            if (curves and epoch >= SETTINGS['min_epochs']
                    and epoch - select_checkpoint(curves) >= SETTINGS['patience']):
                stop_reason = 'select_patience'
                break
            if train_seconds >= SETTINGS['max_training_seconds']:
                stop_reason = 'training_seconds'
                break
            model.train()
            batch_ids = order[cursor:cursor + SETTINGS['batch_size']].to(device)
            lr = example_lr(examples + len(batch_ids), len(x))
            for group in opt.param_groups:
                group['lr'] = lr
            torch.cuda.synchronize()
            begin = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss_value = 0.
            for micro_ids in batch_ids.split(MICROBATCH):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = training_objective(model(x[micro_ids], t[micro_ids]), y[micro_ids], target_scale, RECIPES[args.recipe]['objective'])
                fraction = len(micro_ids) / len(batch_ids)
                (loss * fraction).backward()
                loss_value += float(loss.detach()) * fraction
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS['clip_norm'], error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            duration = time.perf_counter() - begin
            train_seconds += duration
            cursor += len(batch_ids)
            examples += len(batch_ids)
            updates += 1
            writer.writerow([updates, epoch + 1, examples, len(batch_ids), loss_value, float(norm), lr,
                             duration, train_seconds, elapsed_before + time.perf_counter() - started])
            stream.flush()
            if observer:
                observer.log({'update': updates, 'examples_seen': examples, 'loss': loss_value,
                              'gradient_norm': float(norm), 'learning_rate': lr,
                              'step_seconds': duration, 'training_seconds': train_seconds})
            # Checkpoint periodically even during a long epoch.
            if deadline is not None and cursor < len(order) and time.monotonic() - last_checkpoint >= 120:
                save_resume()
                last_checkpoint = time.monotonic()
            if cursor < len(order):
                continue
            epoch += 1
            _, tm = evaluate(model, fit, input_scale, target_scale, device)
            _, sm = evaluate(model, folds['select'], input_scale, target_scale, device)
            row = {'epoch': epoch, 'complete_epoch': True, 'updates': updates, 'examples_seen': examples,
                'train_normalized_smooth_l1': tm['normalized_smooth_l1'], 'train_mean_mae_bp': tm['mean_mae_bp'],
                'train_training_objective': tm['normalized_smooth_l1'] if RECIPES[args.recipe]['objective'] == 'smooth' else tm['mean_mae_bp'] / float(target_scale.mean()),
                'select_normalized_smooth_l1': sm['normalized_smooth_l1'], 'select_mean_mae_bp': sm['mean_mae_bp'],
                'training_seconds': train_seconds, 'elapsed_seconds': elapsed_before + time.perf_counter() - started}
            row.update({f'{fold}_mae_{h}m_bp': result['mae_by_horizon_bp'][str(h)]
                        for fold, result in [('train', tm), ('select', sm)] for h in HORIZONS})
            curves.append(row)
            if observer:
                observer.log(row)
            pd.DataFrame(curves).to_csv(args.out / 'learning-curves.csv', index=False)
            best_epoch = select_checkpoint(curves)
            if best_epoch == epoch:
                save_torch(args.out / 'best.pt', {'state_dict': model.state_dict(), 'selected_epoch': epoch,
                    'input_scale': input_scale, 'target_scale': target_scale.tolist(), 'config': config})
            order, cursor = torch.randperm(len(x), generator=generator), 0
            save_resume()
            if observer and best_epoch == epoch:
                observer.checkpoint(args.out, force=True)
            last_checkpoint = time.monotonic()
            print(json.dumps(row), flush=True)
            if epoch >= SETTINGS['min_epochs'] and epoch - best_epoch >= SETTINGS['patience']:
                stop_reason = 'select_patience'
                break
        save_resume()
    if deadline is not None and time.monotonic() >= deadline:
        stop_reason = 'campaign_budget'
    if stop_reason == 'campaign_budget':
        return 'campaign_budget'
    select_checkpoint(curves)  # Fail without score access if no complete epoch fit within budget.
    chosen = torch.load(args.out / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(chosen['state_dict'])
    select_prediction, selected_metrics = evaluate(model, folds['select'], input_scale, target_scale, device)
    for name, prediction in [('select', select_prediction)]:
        np.savez_compressed(args.out / f'private-{name}-predictions.npz', prediction=prediction,
                            truth=folds[name].returns, anchor_times=folds[name].times.astype(str))
    result = {'run_id': getattr(args, 'run_id', 'calendar-optimization-v1'), 'recipe': args.recipe, 'clock': args.clock,
        'configuration': config, 'parameters': sum(p.numel() for p in model.parameters()),
        'selected_epoch': chosen['selected_epoch'], 'epochs_completed': epoch,
        'partial_epoch_examples': cursor, 'updates': updates, 'examples_seen': examples,
        'stop_reason': stop_reason, 'training_seconds': train_seconds,
        'elapsed_seconds': elapsed_before + time.perf_counter() - started,
        'selected_select': selected_metrics,
        'score_evaluations': 0, 'market_test_scored': False,
        'max_memory_allocated_bytes': max(memory_before['allocated'], torch.cuda.max_memory_allocated()),
        'max_memory_reserved_bytes': max(memory_before['reserved'], torch.cuda.max_memory_reserved()),
        'best_checkpoint_sha256': sha(args.out / 'best.pt'),
        'environment': {'torch': torch.__version__, 'numpy': np.__version__, 'gpu': torch.cuda.get_device_name(0)},
        'limitations': ['Fit/select are former training data; no independent final evaluation.',
                        'Full-batch is limited to at most60 updates under the common60-epoch screen; this does not establish its convergence.',
                        'Overlapping windows are correlated.', 'Clock-specific fit RMS is part of the input-definition effect.',
                        'Optimizer-step time budget excludes evaluation and IO; at most one batch overshoots the limit.']}
    write_json(args.out / 'metrics.json', result)
    print('CALENDAR_OPTIMIZATION_RECIPE_FINISHED', flush=True)
    return 'complete'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clock', choices=('decision',), default='decision')
    parser.add_argument('--recipe', choices=tuple(RECIPES), required=True)
    parser.add_argument('--prices', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    SETTINGS.update({k: v for k, v in RECIPES[args.recipe].items() if k != 'objective'})
    SETTINGS['min_lr'] = SETTINGS['lr'] / 10
    run(args)


if __name__ == '__main__':
    main()
