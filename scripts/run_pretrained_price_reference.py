#!/usr/bin/env python3
"""Fixed CPU inference and matched development-fold audit for C04."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

MODEL_SHA256 = '75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32'
CONFIG_SHA256 = '278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0'
REVISION = 'a0e552de83495b5c28c14c71c374f3e33280b340'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def common_support(times, ordinals, anchors, lower, upper, context=512):
    """Filter existing DEC anchors for contiguous longer score-only support.

    timestamps are bar starts; upper bounds bar ends. No target values accepted.
    """
    times = np.asarray(times, dtype='datetime64[ns]')
    ordinal = np.asarray(ordinals)
    anchors = np.asarray(anchors, dtype=np.int64)
    if context < 35 or len(times) != len(ordinal) or np.any(np.diff(times) <= np.timedelta64(0, 'ns')) or np.any(np.diff(ordinal) <= 0):
        raise ValueError('invalid support inputs')
    if np.any(anchors < 0) or np.any(anchors + 6 >= len(times)):
        raise ValueError('anchor outside support')
    starts = anchors - context + 1
    valid = starts >= 0
    safe = np.maximum(starts, 0)
    gaps = np.r_[0, np.cumsum(np.diff(ordinal) != 1)]
    valid &= times[safe] >= np.datetime64(lower)
    valid &= times[anchors + 6] + np.timedelta64(5, 'm') <= np.datetime64(upper)
    valid &= times[anchors + 6] == times[anchors] + np.timedelta64(30, 'm')
    valid &= gaps[anchors + 6] == gaps[safe]
    return anchors[valid]


def median_returns(forecasts, anchor):
    """Map six positive price medians to cumulative log returns in bp."""
    predictions = np.asarray(forecasts, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    if predictions.ndim != 2 or predictions.shape[1] != 6 or anchor.shape != (len(predictions),):
        raise ValueError('expected six medians and one anchor per row')
    if not np.isfinite(predictions).all() or not np.isfinite(anchor).all() or np.any(predictions <= 0) or np.any(anchor <= 0):
        raise ValueError('positive finite prices required')
    return 10000 * np.log(predictions / anchor[:, None])


def smoke(model_dir):
    import torch
    import transformers
    from chronos import ChronosBoltPipeline
    for name, expected in [('config.json', CONFIG_SHA256), ('model.safetensors', MODEL_SHA256)]:
        if digest(model_dir / name) != expected:
            raise ValueError(f'Unexpected {name} hash')
    torch.set_num_threads(2)
    model = ChronosBoltPipeline.from_pretrained(str(model_dir), local_files_only=True)
    if model.quantiles != [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        raise ValueError('Unexpected quantiles')
    x = 100 + torch.arange(512, dtype=torch.float32).repeat(64, 1) * .001
    started = time.perf_counter()
    forecast = model.predict(x, prediction_length=6)
    elapsed = time.perf_counter() - started
    if forecast.shape != (64, 9, 6) or not torch.isfinite(forecast).all():
        raise ValueError('Unexpected prediction')
    converted = median_returns(forecast[:, 4, :].numpy(), x[:, -1].numpy())
    return {'mode': 'synthetic-only', 'revision': REVISION, 'batch': 64, 'context': 512,
            'horizons': 6, 'threads': 2, 'seconds': elapsed, 'return_shape': list(converted.shape),
            'torch': torch.__version__, 'transformers': transformers.__version__}



FOLDS = {'outer2014_15': ('2014-01-01', '2016-01-01'),
         'outer2016_17': ('2016-01-01', '2018-01-01'),
         'outer2018_19': ('2018-01-01', '2019-05-22T14:05:00')}
PRICE_SHA = '6a873b1d72d27f9188c6bf12acb756775916be8ed9ff42d9e9dd98028f68de2a'


def timestamp_audit(prices, saved):
    """Read only date column; do not decode any OHLC or saved target arrays."""
    import pandas as pd
    from data.decision_price_endpoints import TRAIN_END, calendar_grid, calendar_anchor_indices
    if digest(prices) != PRICE_SHA:
        raise ValueError('price fingerprint mismatch')
    date = pd.read_csv(prices, usecols=['date'], parse_dates=['date'])['date']
    date = date[date + pd.Timedelta(minutes=5) <= TRAIN_END].sort_values().drop_duplicates()
    grid = calendar_grid(date.min(), TRAIN_END)
    ordinal = pd.Index(grid).get_indexer(date.to_numpy(dtype='datetime64[ns]'))
    times = date.to_numpy(dtype='datetime64[ns]')[ordinal >= 0]
    ordinal = ordinal[ordinal >= 0]
    report = {}
    for name, (lower, upper) in FOLDS.items():
        original = calendar_anchor_indices(times, ordinal, lower, upper)
        eligible = common_support(times, ordinal, original, lower, upper)
        with np.load(saved / name / 'private-score-predictions.npz', allow_pickle=False) as z:
            saved_times = z['anchor_times'].astype('datetime64[ns]')
            if not np.array_equal(times[original], saved_times):
                raise ValueError(f'{name}: original anchor mismatch')
            required = {'truth', 'Ridge', 'TrainMedian'}
            if not required.issubset(z.files):
                raise ValueError(f'{name}: missing saved baseline')
        report[name] = {'original_windows': len(original), 'eligible_windows': len(eligible),
                        'excluded': len(original) - len(eligible),
                        'eligible_dates': len(np.unique(times[eligible].astype('datetime64[D]'))),
                        'anchor_sha256': hashlib.sha256(times[eligible].tobytes()).hexdigest(),
                        'saved_file_sha256': digest(saved / name / 'private-score-predictions.npz')}
    return report


def evaluate(prices, saved, model_dir, output, frozen_sha):
    """One fixed CPU pass; verify protocol and all baselines before inference."""
    import os
    import pandas as pd
    import torch
    import transformers
    from chronos import ChronosBoltPipeline
    from data.decision_price_endpoints import (TRAIN_END, CHANNELS, load_calendar_prices,
                                                calendar_anchor_indices, make_clock_cohort)
    if os.environ.get('HF_HUB_OFFLINE') != '1':
        raise ValueError('HF_HUB_OFFLINE=1 required')
    if digest(Path(__file__)) != frozen_sha:
        raise ValueError('frozen source hash mismatch')
    for name, expected in [('config.json', CONFIG_SHA256), ('model.safetensors', MODEL_SHA256)]:
        if digest(model_dir / name) != expected:
            raise ValueError('model file hash mismatch')
    if output.exists():
        raise ValueError('output already exists')
    started = time.monotonic()
    metadata = timestamp_audit(prices, saved)
    bars, ordinal, cleaning = load_calendar_prices(prices, upper=TRAIN_END)
    times = bars.date.to_numpy(dtype='datetime64[ns]')
    values = bars[CHANNELS].to_numpy(dtype=np.float64)
    prepared = {}
    # Verify saved targets and anchor equality before any prediction.
    for name, (lower, upper) in FOLDS.items():
        original = calendar_anchor_indices(times, ordinal, lower, upper)
        eligible = common_support(times, ordinal, original, lower, upper)
        cohort = make_clock_cohort(values, times, original, 'decision')
        index = np.searchsorted(original, eligible)
        with np.load(saved / name / 'private-score-predictions.npz', allow_pickle=False) as z:
            if not np.array_equal(cohort.times, z['anchor_times'].astype('datetime64[ns]')):
                raise ValueError('saved anchors mismatch')
            delta = float(np.max(np.abs(cohort.returns - z['truth'])))
            if delta > 1e-9:
                raise ValueError('saved targets mismatch > 1e-9 bp')
            baselines = {k: z[k][index].copy() for k in ('Ridge', 'TrainMedian')}
        truth = cohort.returns[index]
        if not all(a.shape == truth.shape and np.isfinite(a).all() for a in baselines.values()):
            raise ValueError('bad baseline arrays')
        prepared[name] = (eligible, truth, baselines, delta)
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    model = ChronosBoltPipeline.from_pretrained(str(model_dir), local_files_only=True)
    if model.quantiles != [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]:
        raise ValueError('unexpected quantiles')
    close = values[:, 3]
    report = {'model_revision': REVISION, 'model_sha256': MODEL_SHA256,
              'source_sha256': frozen_sha, 'metadata': metadata, 'cleaning': cleaning,
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'threads': 2, 'batch_size': 64, 'folds': {}}
    for name, (anchors, truth, baselines, delta) in prepared.items():
        predictions = {**baselines, 'Persistence': np.zeros_like(truth)}
        timings = {}
        for length in (35, 512):
            inference_start = time.monotonic()
            chunks = []
            for start in range(0, len(anchors), 64):
                if time.monotonic() - started > 3600:
                    raise TimeoutError('60 minute wall-clock budget exceeded')
                a = anchors[start:start+64]
                contexts = close[a[:,None] + np.arange(-length+1,1)].astype(np.float32)
                forecast = model.predict(torch.from_numpy(contexts), prediction_length=6)
                if tuple(forecast.shape) != (len(a),9,6):
                    raise ValueError('unexpected forecast shape')
                chunks.append(median_returns(forecast[:,4,:].numpy(), close[a]))
            predictions[f'ChronosBoltTiny-{length}'] = np.concatenate(chunks)
            timings[str(length)] = time.monotonic() - inference_start
        metrics = {}
        for key, pred in predictions.items():
            error = np.abs(truth - pred)
            metrics[key] = {'mean_mae_bp': float(error.mean()),
                            'mae_by_horizon_bp': error.mean(axis=0).tolist()}
        np.savez_compressed(output / f'{name}-private.npz', anchor_times=times[anchors].astype(str),
                            truth=truth, **predictions)
        report['folds'][name] = {'metrics': metrics, 'inference_seconds': timings, 'max_saved_truth_difference_bp': delta}
    report['elapsed_seconds'] = time.monotonic() - started
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'metadata', 'evaluate'))
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--prices', type=Path)
    parser.add_argument('--saved', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--frozen-sha')
    args = parser.parse_args()
    if args.mode == 'smoke':
        result = smoke(args.model_dir)
    elif args.mode == 'metadata':
        result = timestamp_audit(args.prices, args.saved)
    else:
        result = evaluate(args.prices, args.saved, args.model_dir, args.output, args.frozen_sha)
    print(json.dumps(result, sort_keys=True))
