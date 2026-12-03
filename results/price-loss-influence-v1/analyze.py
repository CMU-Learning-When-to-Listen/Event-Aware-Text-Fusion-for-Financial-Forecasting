#!/usr/bin/env python3
"""Verify and aggregate a completed private B05 diagnostic, without exporting rows.

Usage: python results/price-loss-influence-v1/analyze.py PRIVATE_DIR --out PUBLIC_DIR
Requires numpy and matplotlib. Outputs are aggregate-only; PRIVATE_DIR stays private.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

N, K = 144244, 1024
CHECKPOINT = '3423133b4394d31529152db7730a34d7ad0af20e723f0e450eed336d2c80aa9a'
CACHE = '5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
SOURCE = '876531482b5981134c059453b76a742046cf60be'
DIAGNOSTIC = 'ae8cc28f384d022837a526015d1b8dea0ea8ffcd'
POP_KEYS = ('target_magnitude_bp', 'smooth_loss', 'aligned_mae', 'smooth_readout_norm', 'mae_readout_norm', 'readout_cosine')
FULL_KEYS = ('smooth_norm', 'mae_norm', 'cosine')
LABELS = ('at_or_below_p50', 'p50_to_p90', 'p90_to_p99', 'above_p99')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {'mean': float(a.mean()), 'quantiles': dict(zip(
        ('0', '0.25', '0.5', '0.75', '0.9', '0.99', '1'),
        map(float, np.quantile(a, [0, .25, .5, .75, .9, .99, 1]))))}


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else None


def report(values, years):
    def one(mask):
        v = {key: arr[mask] for key, arr in values.items()}
        return {'count': int(mask.sum()), 'metrics': {k: stats(a) for k, a in v.items()},
                'pearson_target_magnitude': {k: corr(v['target_magnitude_bp'], v[k]) for k in
                    ('smooth_loss', 'aligned_mae', 'smooth_readout_norm', 'mae_readout_norm')}}
    return {'all': one(np.ones(len(years), dtype=bool)),
            'by_year': {str(y): one(years == y) for y in range(2008, 2016)}}


def strata(magnitude, metrics, thresholds):
    edges = [-np.inf, *thresholds, np.inf]
    result = {}
    for j, label in enumerate(LABELS):
        mask = (magnitude > edges[j]) & (magnitude <= edges[j + 1])
        norms = {}
        for name, values in metrics.items():
            values = np.asarray(values, dtype=np.float64)
            total = float(values.sum())
            norms[name] = {'mean': float(values[mask].mean()) if mask.any() else None,
                           'share_of_summed_norms': float(values[mask].sum() / total) if total else None}
        result[label] = {'count': int(mask.sum()), 'norms': norms}
    return result


def compare(actual, recorded, path='summary'):
    """Reject discrepancies; allow only small floating-point serialization differences."""
    if isinstance(actual, dict):
        if not isinstance(recorded, dict) or actual.keys() != recorded.keys():
            raise ValueError(f'{path}: keys mismatch')
        for key in actual: compare(actual[key], recorded[key], f'{path}.{key}')
    elif isinstance(actual, list):
        if not isinstance(recorded, list) or len(actual) != len(recorded): raise ValueError(f'{path}: length mismatch')
        for i, (a, b) in enumerate(zip(actual, recorded)): compare(a, b, f'{path}[{i}]')
    elif isinstance(actual, float):
        # Producer population-stratum reductions used FP32 scalar arrays.
        # Preserve exact row hashes, but allow a few FP32 ulps when comparing
        # their means/sums to this CPU FP64 recomputation.
        tolerance = 5 * np.finfo(np.float32).eps if path.startswith('population_target_magnitude_strata') else 1e-7
        if not isinstance(recorded, (int, float)) or not np.isclose(actual, recorded, rtol=tolerance, atol=1e-10):
            raise ValueError(f'{path}: numerical mismatch')
    elif actual != recorded:
        raise ValueError(f'{path}: mismatch')


def analyze(private):
    status = json.loads((private / 'status.json').read_text())
    summary = json.loads((private / 'summary.json').read_text())
    if status.get('status') != 'complete' or status.get('fit_windows') != N or status.get('full_gradient_windows') != K:
        raise ValueError('incomplete status or wrong counts')
    pins = {'protocol': 'price-loss-influence-v1', 'checkpoint_sha256': CHECKPOINT,
            'cache_manifest_sha256': CACHE, 'checkpoint_source_commit': SOURCE, 'diagnostic_commit': DIAGNOSTIC,
            'sample_count': K}
    if any(summary.get(k) != v for k, v in pins.items()): raise ValueError('summary identity mismatch')
    npz = private / 'per-window-private.npz'
    if sha(npz) != summary['private_array_artifact_sha256']: raise ValueError('private NPZ hash mismatch')
    expected = {'years', 'sample_indices', *(f'population_{k}' for k in POP_KEYS), *(f'sample_full_{k}' for k in FULL_KEYS)}
    with np.load(npz, allow_pickle=False) as z:
        if set(z.files) != expected: raise ValueError('private NPZ fields mismatch')
        years, sample = z['years'], z['sample_indices']
        values = {k: z[f'population_{k}'] for k in POP_KEYS}
        full = {k: z[f'sample_full_{k}'] for k in FULL_KEYS}
    if years.shape != (N,) or years.dtype.kind not in 'iu' or sample.shape != (K,) or sample.dtype.kind not in 'iu':
        raise ValueError('year/sample schema mismatch')
    if any(a.shape != (N,) or not np.isfinite(a).all() for a in values.values()) or any(
            a.shape != (K,) or not np.isfinite(a).all() for a in full.values()):
        raise ValueError('invalid scalar arrays')
    if not np.all((years >= 2008) & (years <= 2015)) or np.any(np.diff(years) < 0):
        raise ValueError('invalid fit years')
    if any((values[k] < 0).any() for k in POP_KEYS[:5]) or any((full[k] < 0).any() for k in FULL_KEYS[:2]):
        raise ValueError('negative magnitude, loss or norm')
    expected_sample = []
    for year in range(2008, 2016):
        ids = np.flatnonzero(years == year)
        if len(ids) < 128: raise ValueError('insufficient per-year population')
        expected_sample.extend(ids[np.linspace(0, len(ids) - 1, 128, dtype=np.int64)])
    if not np.array_equal(sample, expected_sample): raise ValueError('sampling rule mismatch')
    sample_hash = hashlib.sha256(sample.astype('<i8').tobytes()).hexdigest()
    if sample_hash != summary['sample_indices_sha256_int64_le']: raise ValueError('sample hash mismatch')
    thresholds = np.quantile(values['target_magnitude_bp'], [.5, .9, .99]).tolist()
    recomputed = {'target_magnitude_thresholds_bp': thresholds,
        'population_readout': report(values, years),
        'population_target_magnitude_strata': strata(values['target_magnitude_bp'],
            {k: values[k] for k in ('smooth_readout_norm', 'mae_readout_norm')}, thresholds),
        'sample_target_magnitude_strata': strata(values['target_magnitude_bp'][sample],
            {k: full[k] for k in ('smooth_norm', 'mae_norm')}, thresholds),
        'sample_full_parameter': {'all': {k: stats(v) for k, v in full.items()},
            'by_year': {str(y): {k: stats(v[years[sample] == y]) for k, v in full.items()} for y in range(2008, 2016)}}}
    for k, v in recomputed.items(): compare(v, summary[k], k)
    provenance = {**pins, 'private_array_artifact_sha256': summary['private_array_artifact_sha256'],
                  'sample_indices_sha256_int64_le': sample_hash, 'sample_rule': summary['sample_rule'],
                  'runtime': summary['runtime'], 'elapsed_seconds': status.get('elapsed_seconds'),
                  'verification': 'NPZ and sample hashes, counts, sampling rule, and reported aggregates recomputed on CPU',
                  'aggregation_precision': 'FP64 CPU recomputation; producer FP32 population-stratum reductions checked within five FP32 eps relative tolerance',
                  'limitations': summary['limitations']}
    return recomputed, provenance


def plot(data, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['≤ p50', 'p50–p90', 'p90–p99', '> p99']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout='constrained')
    specs = [(axes[0], 'population_target_magnitude_strata', 'smooth_readout_norm', 'mae_readout_norm', 'All fit windows · readout'),
             (axes[1], 'sample_target_magnitude_strata', 'smooth_norm', 'mae_norm', '1,024 sampled windows · full parameters')]
    x = np.arange(4)
    for ax, key, s, m, title in specs:
        for offset, metric, name, color in [(-.18, s, 'SmoothL1', '#326a8f'), (.18, m, 'Aligned MAE', '#cb7953')]:
            v = [data[key][label]['norms'][metric]['share_of_summed_norms'] for label in LABELS]
            ax.bar(x + offset, [100 * n if n is not None else 0 for n in v], .36, label=name, color=color)
        ax.set_xticks(x, labels); ax.set_title(title); ax.set_xlabel('Fit target-magnitude percentile')
        ax.grid(axis='y', alpha=.25); ax.set_axisbelow(True)
    axes[0].set_ylabel('Share of summed individual norms (%)')
    axes[1].legend(frameon=False)
    fig.suptitle('Gradient norm mass by target magnitude', fontsize=13)
    fig.savefig(path, dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('private_dir', type=Path); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    data, provenance = analyze(args.private_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    names = ('metrics.json', 'provenance.json', 'norm-mass.png')
    if any((args.out / name).exists() for name in names): raise FileExistsError('output files already exist')
    for name, obj in [('metrics.json', data), ('provenance.json', provenance)]:
        (args.out / name).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    plot(data, args.out / 'norm-mass.png')
    print('Verified aggregate metrics, provenance and plot written; private rows remain in place.')


if __name__ == '__main__': main()
