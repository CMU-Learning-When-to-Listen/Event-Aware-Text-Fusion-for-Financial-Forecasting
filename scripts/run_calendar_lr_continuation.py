#!/usr/bin/env python3
"""Fixed-prefix, fit/select-only learning-rate diagnostic; never reads score data."""
from __future__ import annotations
import time
STARTED = time.monotonic()  # includes imports and setup in the external watchdog budget
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RECIPE = 'b2048-lr3e4-mae'
PREFIX_EPOCH = 15
END_EPOCH = 25
LR = 3e-4
MIN_LR = 3e-5
BATCH = 2048


def cosine_lr(examples, n):
    progress = examples / n
    if progress < 2:
        return LR * progress / 2
    phase = min(1., (progress - 2) / 58)
    return MIN_LR + .5 * (LR - MIN_LR) * (1 + math.cos(math.pi * phase))


def branch_lr(mode, examples, n):
    return MIN_LR if mode == 'reduced' else cosine_lr(examples, n)


def identity(manifest_pin):
    from scripts import prepare_calendar_optimization_inputs as cache
    from scripts import run_calendar_optimization as base
    # The cache validator checks the unchanged original contract and every array.
    # Pin both that contract's sources and this separate intervention runner.
    sources = dict(cache.contract()['sources'])
    sources.update({'scripts/run_calendar_optimization_fresh.py': cache.sha(ROOT / 'scripts/run_calendar_optimization_fresh.py'),
                    'scripts/run_calendar_lr_continuation.py': cache.sha(Path(__file__))})
    return {'protocol': 'calendar-lr-continuation-v1', 'cache_manifest_sha256': manifest_pin,
            'sources': sources, 'recipe': RECIPE, 'architecture': 'none+Transformer128x4~none~none',
            'cohort': 'SPX-PX6-CAL-GRID5-DEC-v1', 'seed': 0, 'prefix_epochs': PREFIX_EPOCH,
            'end_epochs': END_EPOCH, 'batch': BATCH, 'microbatch': base.MICROBATCH,
            'optimizer': 'AdamW fused, weight_decay=.01, clip_norm=1',
            'schedule': '2-epoch warmup; cosine through epoch 60 to 3e-5',
            'objective': 'mae', 'precision': 'FP32 parameters and optimizer; CUDA BF16 autocast',
            'selection': 'minimum complete-epoch select MAE, ties earliest',
            'heldout_policy': 'fit/select only; no 2018-19 score, original validation or test'}


def verify_prefix(path, expected_sha, expected_identity):
    import torch
    from scripts import prepare_calendar_optimization_inputs as cache
    if cache.sha(path) != expected_sha:
        raise ValueError('prefix checkpoint SHA-256 mismatch')
    status = json.loads((path.parent / 'status.json').read_text())
    if (status.get('status') != 'complete' or status.get('mode') != 'prefix' or
            status.get('checkpoint_sha256') != expected_sha):
        raise ValueError('prefix completion record does not match checkpoint')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('identity') != expected_identity or state.get('mode') != 'prefix':
        raise ValueError('prefix identity/source/cache mismatch')
    if state.get('epoch') != PREFIX_EPOCH or state.get('cursor') != 0:
        raise ValueError('prefix must end at complete epoch 15')
    if len(state.get('curves', [])) != PREFIX_EPOCH or any(
            row['epoch'] != i for i, row in enumerate(state['curves'], 1)):
        raise ValueError('prefix curves are incomplete')
    required = ('model', 'optimizer', 'order', 'generator_state', 'torch_rng_state',
                'cuda_rng_states', 'best_model', 'best_epoch', 'updates', 'examples')
    if any(k not in state for k in required):
        raise ValueError('prefix missing continuation state')
    return state


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--out', type=Path, required=True, help='New dedicated output directory')
    p.add_argument('--code-commit', required=True)
    p.add_argument('--mode', choices=('prefix', 'cosine', 'reduced'), required=True)
    p.add_argument('--prefix-checkpoint', type=Path)
    p.add_argument('--prefix-sha256')
    p.add_argument('--wall-seconds', type=int, required=True, help='Whole-process wall limit, including setup and evaluation')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if not 60 <= a.wall_seconds <= 28800:
        p.error('--wall-seconds must be between 60 and 28800')
    if ((a.mode == 'prefix' and (a.prefix_checkpoint is not None or a.prefix_sha256 is not None)) or
            (a.mode != 'prefix' and (a.prefix_checkpoint is None or a.prefix_sha256 is None))):
        p.error('branches require both prefix arguments; prefix mode accepts neither')
    if not re.fullmatch(r'[0-9a-f]{40}', a.code_commit):
        p.error('--code-commit must be a full lowercase 40-character Git SHA')
    if not re.fullmatch(r'[0-9a-f]{64}', a.manifest_sha256):
        p.error('--manifest-sha256 must be a lowercase SHA-256')
    if a.prefix_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}', a.prefix_sha256):
        p.error('--prefix-sha256 must be a lowercase SHA-256')
    return a


def restore_prefix(state, model, optimizer, generator):
    import torch
    model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
    generator.set_state(state['generator_state']); torch.set_rng_state(state['torch_rng_state'])
    torch.cuda.set_rng_state_all(state['cuda_rng_states'])


def do_work(a, *, continuation=None):
    import numpy as np
    import torch
    from scripts import run_calendar_optimization as base
    from scripts import run_calendar_optimization_fresh as fresh
    from scripts import prepare_calendar_optimization_inputs as cache
    from model.prediction_token_transformer import PredictionTokenTransformer
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if a.code_commit != commit:
        raise ValueError('code-commit must equal checkout HEAD; runner source is hashed separately')
    folds, audit, manifest = fresh.load_cached_inputs(a.cache, a.manifest_sha256)
    if len(folds['fit'].history) != 144244 or len(folds['select'].history) != 36032:
        raise ValueError('unexpected fit/select window counts')
    ident = dict(identity(a.manifest_sha256), code_commit=a.code_commit)
    if continuation is not None:
        ident.update(protocol='calendar-full-schedule-v1', prefix_epochs=25, end_epochs=60)
    config = {'identity': ident, 'mode': a.mode, 'code_commit': a.code_commit,
              'prefix_sha256': a.prefix_sha256, 'audit': audit, 'wall_seconds': a.wall_seconds}
    if continuation is not None:
        if a.mode != 'cosine':
            raise ValueError('continuation only permits the original cosine schedule')
        config['continuation'] = continuation['lineage']
    write_json(a.out / 'config.json', config)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('exactly one GPU is required')
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('native CUDA BF16 support is required')
    runtime = {'torch': torch.__version__, 'cuda': torch.version.cuda,
               'gpu': torch.cuda.get_device_name(0)}
    torch.manual_seed(0); torch.cuda.manual_seed_all(0); np.random.seed(0); random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    model = PredictionTokenTransformer(depth=4, dropout=.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    generator = torch.Generator().manual_seed(0)
    fit = folds['fit']; scale = manifest['scales']['input']; target_scale = np.asarray(manifest['scales']['targets'])
    x = torch.as_tensor((fit.history / scale).astype(np.float32), device=device)
    t = torch.as_tensor(fit.past_minutes, device=device)
    y = torch.as_tensor((fit.returns / target_scale).astype(np.float32), device=device)
    epoch = examples = updates = 0
    curves = []; best_model = None; best_epoch = None
    order = torch.randperm(len(x), generator=generator)
    if a.mode != 'prefix':
        state = (verify_prefix(a.prefix_checkpoint, a.prefix_sha256, ident) if continuation is None else
                 continuation['verify'](a.prefix_checkpoint, a.prefix_sha256))
        prefix_epoch = PREFIX_EPOCH if continuation is None else 25
        if state.get('runtime') != runtime:
            raise ValueError('prefix runtime differs from branch runtime')
        if (state['examples'] != prefix_epoch * len(x) or
                state['updates'] != prefix_epoch * math.ceil(len(x) / BATCH) or
                not torch.equal(torch.sort(state['order']).values, torch.arange(len(x)))):
            raise ValueError('prefix exposure or next-epoch order mismatch')
        restore_prefix(state, model, opt, generator)
        epoch, examples, updates = (state[k] for k in ('epoch', 'examples', 'updates'))
        curves, best_model, best_epoch, order = (state[k] for k in ('curves', 'best_model', 'best_epoch', 'order'))
    last_epoch = (60 if continuation is not None else
                  PREFIX_EPOCH if a.mode == 'prefix' else END_EPOCH)
    with (a.out / 'optimizer-steps.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['update', 'epoch', 'examples_seen', 'batch_size', 'objective', 'gradient_norm_before_clip', 'learning_rate', 'step_seconds'])
        while epoch < last_epoch:
            model.train()
            for cursor in range(0, len(order), BATCH):
                ids = order[cursor:cursor + BATCH].to(device)
                lr = branch_lr(a.mode, examples + len(ids), len(x))
                for group in opt.param_groups: group['lr'] = lr
                torch.cuda.synchronize(); started = time.perf_counter()
                opt.zero_grad(set_to_none=True); loss_value = 0.
                for micro_ids in ids.split(base.MICROBATCH):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = base.training_objective(model(x[micro_ids], t[micro_ids]), y[micro_ids], target_scale, 'mae')
                    fraction = len(micro_ids) / len(ids)
                    (loss * fraction).backward(); loss_value += float(loss.detach()) * fraction
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step(); torch.cuda.synchronize()
                examples += len(ids); updates += 1
                writer.writerow([updates, epoch + 1, examples, len(ids), loss_value, float(norm), lr, time.perf_counter() - started])
                stream.flush()
            epoch += 1
            _, train_metrics = base.evaluate(model, fit, scale, target_scale, device)
            _, select_metrics = base.evaluate(model, folds['select'], scale, target_scale, device)
            row = {'epoch': epoch, 'complete_epoch': True, 'updates': updates, 'examples_seen': examples,
                   'train_mean_mae_bp': train_metrics['mean_mae_bp'], 'select_mean_mae_bp': select_metrics['mean_mae_bp'],
                   'train_training_objective': train_metrics['mean_mae_bp'] / float(target_scale.mean()),
                   'train_normalized_smooth_l1': train_metrics['normalized_smooth_l1'],
                   'select_normalized_smooth_l1': select_metrics['normalized_smooth_l1']}
            for fold, metrics in [('train', train_metrics), ('select', select_metrics)]:
                row.update({f'{fold}_mae_{h}m_bp': metrics['mae_by_horizon_bp'][str(h)] for h in base.HORIZONS})
            curves.append(row)
            if base.select_checkpoint(curves) == epoch:
                best_epoch = epoch
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            order = torch.randperm(len(x), generator=generator)
            write_json(a.out / 'learning-curves.json', curves)
            state = {'identity': ident, 'runtime': runtime, 'mode': a.mode, 'epoch': epoch, 'cursor': 0, 'model': model.state_dict(),
                     'optimizer': opt.state_dict(), 'order': order, 'generator_state': generator.get_state(),
                     'torch_rng_state': torch.get_rng_state(), 'cuda_rng_states': torch.cuda.get_rng_state_all(),
                     'curves': curves, 'best_model': best_model, 'best_epoch': best_epoch, 'updates': updates,
                     'examples': examples, 'parent_prefix_sha256': a.prefix_sha256}
            base.save_torch(a.out / 'epoch-last.pt', state)
    write_json(a.out / 'status.json', {'status': 'complete', 'mode': a.mode, 'epoch': epoch,
               'best_epoch': best_epoch, 'checkpoint_sha256': cache.sha(a.out / 'epoch-last.pt'),
               'runtime': runtime,
               'score_evaluations': 0, 'limitations': 'bounded diagnostic; no convergence or forecast improvement claim'})


def worker(a):
    # Exclusive creation ensures no implicit resume or overwrite.
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / 'status.json', {'status': 'running', 'mode': a.mode})
    try:
        do_work(a)
    except Exception as exc:
        write_json(a.out / 'status.json', {'status': 'failed', 'mode': a.mode,
                   'error_type': type(exc).__name__, 'error': str(exc)})
        raise


def main():
    a = parse()
    if a.worker:
        worker(a); return
    # Independent watchdog includes imports, cache validation, evaluations, and writes.
    # Reserve 5 seconds for termination before the stated limit.
    if a.out.exists(): raise FileExistsError(a.out)
    remaining = a.wall_seconds - (time.monotonic() - STARTED) - 5
    if remaining <= 0: raise TimeoutError('budget exhausted before worker start')
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--worker'], start_new_session=True)
    try:
        code = child.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try: child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL); child.wait()
        if a.out.is_dir():
            write_json(a.out / 'status.json', {'status': 'wall_limit_incomplete', 'mode': a.mode})
        print('WALL_LIMIT_INCOMPLETE: inspect status and checkpoint; do not treat as complete', flush=True)
        raise SystemExit(124)
    if code:
        status_file = a.out / 'status.json'
        if a.out.is_dir() and (not status_file.exists() or json.loads(status_file.read_text()).get('status') == 'running'):
            write_json(status_file, {'status': 'failed', 'mode': a.mode, 'worker_exit_code': code})
        raise SystemExit(code)


if __name__ == '__main__': main()
