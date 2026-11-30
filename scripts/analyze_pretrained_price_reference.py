#!/usr/bin/env python3
"""Recompute fixed C04 aggregates from private prediction files, without inference."""
import argparse
import json
from pathlib import Path
import numpy as np

FOLDS = ('outer2014_15', 'outer2016_17', 'outer2018_19')
FORECASTS = ('Ridge', 'TrainMedian', 'Persistence', 'ChronosBoltTiny-35', 'ChronosBoltTiny-512')
PROTOCOL = Path(__file__).resolve().parents[1] / 'results/pretrained-price-reference-v1/protocol.json'


def aggregate(private_dir, protocol):
    rng = np.random.default_rng(protocol['seed'])
    folds, comparisons = {}, []
    for fold in FOLDS:
        with np.load(private_dir / f'{fold}-private.npz', allow_pickle=False) as z:
            truth = z['truth']
            dates = z['anchor_times'].astype('datetime64[D]')
            if truth.ndim != 2 or truth.shape[1] != 6 or dates.shape != (len(truth),):
                raise ValueError(f'{fold}: invalid target or anchor shape')
            if np.isnat(dates).any() or not np.isfinite(truth).all():
                raise ValueError(f'{fold}: invalid targets or dates')
            for key in FORECASTS:
                if z[key].shape != truth.shape or not np.isfinite(z[key]).all():
                    raise ValueError(f'{fold}: invalid {key}')
            fold_metrics = {}
            for key in FORECASTS:
                error = np.abs(truth - z[key])
                fold_metrics[key] = {'mean_mae_bp': float(error.mean()),
                                     'mae_by_horizon_bp': error.mean(axis=0).tolist()}
            folds[fold] = {'metrics': fold_metrics, 'windows': len(truth),
                           'dates': len(np.unique(dates))}
            unique, inv = np.unique(dates, return_inverse=True)
            n = len(unique)
            size = np.bincount(inv, minlength=n)
            for a, b in protocol['comparisons']:
                difference = (np.abs(truth-z[a]) - np.abs(truth-z[b])).mean(axis=1)
                sums = np.bincount(inv, weights=difference, minlength=n)
                row = {'fold': fold, 'first': a, 'second': b,
                       'gain_bp': float(difference.mean())}
                for block in protocol['block_lengths']:
                    samples = []
                    for _ in range(protocol['replicates']):
                        starts = rng.integers(0, n, size=(n+block-1)//block)
                        chosen = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
                        samples.append(sums[chosen].sum() / size[chosen].sum())
                    row[f'ci{block}'] = np.quantile(samples, [.025, .975]).tolist()
                comparisons.append(row)
    return {'folds': folds, 'comparisons': comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    protocol = json.loads(PROTOCOL.read_text())
    result = aggregate(args.private_dir, protocol)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'recomputed.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
