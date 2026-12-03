#!/usr/bin/env python3
"""Fit-only, frozen-weight B05 loss-gradient diagnostic; no optimization or selection."""
from __future__ import annotations
import time
START = time.monotonic()
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from scripts import prepare_calendar_optimization_inputs as cache
from model.prediction_token_transformer import PredictionTokenTransformer

CHECKPOINT_SHA = '3423133b4394d31529152db7730a34d7ad0af20e723f0e450eed336d2c80aa9a'
CACHE_SHA = '5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
SOURCE = '876531482b5981134c059453b76a742046cf60be'


def readout_gradients(hidden, prediction, target, scales):
    """Per-window readout weight and bias gradients, each objective averaged over horizons."""
    residual = prediction - target
    ds = residual.clamp(-1, 1) / residual.shape[1]
    dm = residual.sign() * (scales / scales.mean()) / residual.shape[1]
    def grad(d):
        return torch.cat(((d.unsqueeze(-1) * hidden).sum(dim=1), d.sum(dim=1, keepdim=True)), dim=1)
    return grad(ds), grad(dm)


def sample_indices(years):
    indices = []
    for year in range(2008, 2016):
        ids = np.flatnonzero(years == year)
        if len(ids) < 128:
            raise ValueError(f'insufficient fit examples in {year}')
        indices.extend(ids[np.linspace(0, len(ids) - 1, 128, dtype=np.int64)])
    return np.asarray(indices, dtype=np.int64)


def fit_inputs(directory):
    manifest_path = directory / 'manifest.json'
    if cache.sha(manifest_path) != CACHE_SHA:
        raise ValueError('cache manifest hash mismatch')
    manifest = json.loads(manifest_path.read_text())
    if manifest['schema'] != 1 or manifest['contract'] != cache.contract():
        raise ValueError('cache contract mismatch')
    arrays = {}
    for field in cache.FIELDS:
        p = directory / f'fit-{field}.npy'
        meta = manifest['arrays']['fit'][field]
        if cache.sha(p) != meta['sha256']:
            raise ValueError(f'fit {field} hash mismatch')
        arr = np.load(p, mmap_mode='r', allow_pickle=False)
        if list(arr.shape) != meta['shape'] or str(arr.dtype) != meta['dtype']:
            raise ValueError(f'fit {field} schema mismatch')
        arrays[field] = arr
    n = 144244
    if (arrays['history'].shape != (n, 4, 35) or arrays['returns'].shape != (n, 6)
        or arrays['times'].shape != (n,) or arrays['past_minutes'].shape != (n, 35)
        or manifest['audit']['folds']['fit']['retained_windows'] != n
        or np.any(np.diff(arrays['times']) <= np.timedelta64(0, 'ns'))
        or arrays['times'][0] < np.datetime64('2008-01-01')
        or arrays['times'][-1] >= np.datetime64('2016-01-01')):
        raise ValueError('fit window contract mismatch')
    from types import SimpleNamespace
    input_scale, target_scale = __import__('scripts.run_calendar_optimization', fromlist=['fit_scales']).fit_scales(SimpleNamespace(**arrays))
    if input_scale != manifest['scales']['input'] or not np.array_equal(target_scale, manifest['scales']['targets']):
        raise ValueError('fit scale mismatch')
    return arrays, input_scale, target_scale


def load_checkpoint(path):
    if cache.sha(path) != CHECKPOINT_SHA:
        raise ValueError('checkpoint hash mismatch')
    status = json.loads((path.parent / 'status.json').read_text())
    if any(status.get(k) != v for k, v in {'status': 'complete', 'mode': 'cosine', 'epoch': 60,
                                              'best_epoch': 25, 'checkpoint_sha256': CHECKPOINT_SHA}.items()):
        raise ValueError('completion status mismatch')
    state = torch.load(path, map_location='cpu', weights_only=False)
    ident = state['identity']
    if (state['mode'] != 'cosine' or state['epoch'] != 60 or state['cursor'] != 0
        or state['best_epoch'] != 25 or ident.get('code_commit') != SOURCE
        or ident.get('cache_manifest_sha256') != CACHE_SHA
        or ident.get('protocol') != 'calendar-full-schedule-v1'
        or ident.get('architecture') != 'none+Transformer128x4~none~none'
        or ident.get('cohort') != 'SPX-PX6-CAL-GRID5-DEC-v1'
        or any(ident.get('sources', {}).get(k) != v for k, v in cache.contract()['sources'].items())):
        raise ValueError('checkpoint source or identity mismatch')
    return state['best_model']


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all(): raise ValueError('nonfinite statistic')
    return {'mean': float(x.mean()), 'quantiles': dict(zip(('0', '0.25', '0.5', '0.75', '0.9', '0.99', '1'),
                 map(float, np.quantile(x, [0, .25, .5, .75, .9, .99, 1]))))}


def correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else None


def report(values, years):
    def one(mask):
        v = {k: a[mask] for k, a in values.items()}
        return {'count': int(mask.sum()), 'metrics': {k: stats(a) for k, a in v.items()},
                'pearson_target_magnitude': {k: correlation(v['target_magnitude_bp'], v[k]) for k in
                    ('smooth_loss', 'aligned_mae', 'smooth_readout_norm', 'mae_readout_norm')}}
    return {'all': one(np.ones(len(years), dtype=bool)),
            'by_year': {str(y): one(years == y) for y in range(2008, 2016)}}


def magnitude_strata(magnitude, metrics, thresholds):
    """Disjoint bins use fit-population thresholds; norm mass is not net influence."""
    edges = [-np.inf, *thresholds, np.inf]
    labels = ('at_or_below_p50', 'p50_to_p90', 'p90_to_p99', 'above_p99')
    result = {}
    for j, label in enumerate(labels):
        mask = (magnitude > edges[j]) & (magnitude <= edges[j + 1])
        result[label] = {'count': int(mask.sum()), 'norms': {}}
        for name, values in metrics.items():
            total = float(values.sum())
            result[label]['norms'][name] = {
                'mean': float(values[mask].mean()) if mask.any() else None,
                'share_of_summed_norms': float(values[mask].sum() / total) if total else None}
    return result


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def work(a):
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / 'status.json', {'status': 'running'})
    try:
        if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
            raise RuntimeError('exactly one H200 is required')
        if subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip() != a.code_commit:
            raise ValueError('code commit differs from checkout HEAD')
        arrays, input_scale, target_scale = fit_inputs(a.cache)
        model = PredictionTokenTransformer(depth=4, dropout=.1).cuda().float().eval()
        model.load_state_dict(load_checkpoint(a.checkpoint), strict=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.mha.set_fastpath_enabled(False)
        scales = torch.tensor(target_scale, device='cuda', dtype=torch.float32)
        years = arrays['times'].astype('datetime64[Y]').astype(int) + 1970
        sample = sample_indices(years)
        values = {k: [] for k in ('target_magnitude_bp', 'smooth_loss', 'aligned_mae', 'smooth_readout_norm', 'mae_readout_norm', 'readout_cosine')}
        for start in range(0, len(years), 256):
            sl = slice(start, min(start + 256, len(years)))
            x = torch.tensor(np.asarray(arrays['history'][sl]) / input_scale, device='cuda', dtype=torch.float32)
            t = torch.tensor(np.asarray(arrays['past_minutes'][sl]), device='cuda', dtype=torch.float32)
            y = torch.tensor(np.asarray(arrays['returns'][sl]) / target_scale, device='cuda', dtype=torch.float32)
            with torch.no_grad():
                hidden = model.encode(x, t)[:, 35:]
                pred = model.readout(hidden).squeeze(-1)
                gs, gm = readout_gradients(hidden, pred, y, scales)
                residual = pred - y
                block = (torch.tensor(np.abs(arrays['returns'][sl]).mean(axis=1)),
                         F.smooth_l1_loss(pred, y, reduction='none').mean(1),
                         (residual.abs() * scales / scales.mean()).mean(1),
                         gs.norm(dim=1), gm.norm(dim=1), F.cosine_similarity(gs, gm, dim=1, eps=1e-12))
                for key, item in zip(values, block): values[key].append(item.cpu().numpy())
        values = {k: np.concatenate(v) for k, v in values.items()}
        full = {k: [] for k in ('smooth_norm', 'mae_norm', 'cosine')}
        params = tuple(p for p in model.parameters() if p.requires_grad)
        for i in sample:
            x = torch.tensor(np.asarray(arrays['history'][i:i+1]) / input_scale, device='cuda', dtype=torch.float32)
            t = torch.tensor(np.asarray(arrays['past_minutes'][i:i+1]), device='cuda', dtype=torch.float32)
            y = torch.tensor(np.asarray(arrays['returns'][i:i+1]) / target_scale, device='cuda', dtype=torch.float32)
            pred = model(x, t)
            s = F.smooth_l1_loss(pred, y)
            m = ((pred - y).abs() * scales / scales.mean()).mean()
            gs = torch.autograd.grad(s, params, retain_graph=True)
            gm = torch.autograd.grad(m, params)
            ss = sum((g * g).sum() for g in gs); mm = sum((g * g).sum() for g in gm)
            dot = sum((u * v).sum() for u, v in zip(gs, gm))
            full['smooth_norm'].append(ss.sqrt().item()); full['mae_norm'].append(mm.sqrt().item())
            full['cosine'].append((dot / (ss.sqrt() * mm.sqrt()).clamp_min(1e-12)).item())
        full = {k: np.asarray(v) for k, v in full.items()}
        thresholds = np.quantile(values['target_magnitude_bp'], [.5, .9, .99]).tolist()
        np.savez_compressed(a.out / 'per-window-private.npz', years=years, sample_indices=sample,
                            **{f'population_{k}': v for k, v in values.items()},
                            **{f'sample_full_{k}': v for k, v in full.items()})
        result = {'protocol': 'price-loss-influence-v1', 'checkpoint_sha256': CHECKPOINT_SHA,
                  'checkpoint_source_commit': SOURCE, 'diagnostic_commit': a.code_commit, 'cache_manifest_sha256': CACHE_SHA,
                  'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'precision': 'FP32 eval; TF32 disabled'},
                  'sample_rule': '128 evenly spaced fit indices within each calendar year, endpoints included; metadata only',
                  'private_array_artifact_sha256': cache.sha(a.out / 'per-window-private.npz'),
                  'sample_count': len(sample), 'sample_indices_sha256_int64_le': hashlib.sha256(sample.astype('<i8').tobytes()).hexdigest(),
                  'target_magnitude_thresholds_bp': thresholds,
                  'population_readout': report(values, years),
                  'population_target_magnitude_strata': magnitude_strata(values['target_magnitude_bp'], {k: values[k] for k in ('smooth_readout_norm', 'mae_readout_norm')}, thresholds),
                  'sample_target_magnitude_strata': magnitude_strata(values['target_magnitude_bp'][sample], {k: full[k] for k in ('smooth_norm', 'mae_norm')}, thresholds),
                  'sample_full_parameter': {'all': {k: stats(v) for k, v in full.items()},
                     'by_year': {str(y): {k: stats(v[years[sample] == y]) for k, v in full.items()} for y in range(2008, 2016)}},
                  'limitations': 'Descriptive gradients at one frozen checkpoint, not training trajectories, causation, or a forecast comparison. Full-parameter statistics describe only the sampled windows. FP32 evaluation without dropout differs from BF16-autocast training with dropout. Cosine uses epsilon 1e-12 for zero norms. Norm mass is a sum of individual magnitudes, not a net batch gradient; cancellation matters. MHA fastpath is disabled, but no-grad and autograd may still use different kernels.'}
        write(a.out / 'summary.json', result)
        write(a.out / 'status.json', {'status': 'complete', 'fit_windows': len(years), 'full_gradient_windows': len(sample), 'elapsed_seconds': time.monotonic() - START})
    except Exception as exc:
        write(a.out / 'status.json', {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('cache', 'checkpoint', 'out'): p.add_argument('--' + flag, required=True, type=Path)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker: work(a); return
    if a.out.exists(): raise FileExistsError(a.out)
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--worker'], start_new_session=True)
    try: code = child.wait(timeout=max(0, 895 - (time.monotonic() - START)))
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try: child.wait(timeout=2)
        except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait()
        if a.out.is_dir(): write(a.out / 'status.json', {'status': 'wall_limit_incomplete'})
        raise SystemExit(124)
    if code: raise SystemExit(code)


if __name__ == '__main__': main()
