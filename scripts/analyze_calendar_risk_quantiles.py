"""Recompute fixed raw-pinball contrasts from private saved forecasts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.run_calendar_risk_quantiles import pinball_by_example, quantile_metrics


def contrasts(truth, forecasts, times):
    dates, inverse = np.unique(np.asarray(times).astype('datetime64[D]'), return_inverse=True)
    counts = np.bincount(inverse)
    results = {}
    for candidate, baseline in [('past_rms_quantiles', 'train_quantiles'),
            ('gbdt_quantiles', 'train_quantiles'), ('gbdt_quantiles', 'past_rms_quantiles')]:
        reference_loss = pinball_by_example(truth, forecasts[baseline]).mean((1, 2))
        loss = pinball_by_example(truth, forecasts[candidate]).mean((1, 2))
        gain = reference_loss - loss
        sums = np.bincount(inverse, weights=gain)
        row = {'gain_bp': float(gain.mean()),
               'relative_percent': float(100 * gain.mean() / reference_loss.mean()), 'date_blocks': {}}
        for block in (5, 10):
            rng = np.random.default_rng(20261128)
            means = []
            for _ in range(2000):
                starts = rng.integers(0, len(dates), int(np.ceil(len(dates) / block)))
                ids = ((starts[:, None] + np.arange(block)) % len(dates)).ravel()[:len(dates)]
                means.append(sums[ids].sum() / counts[ids].sum())
            row['date_blocks'][str(block)] = {'ci95_bp': np.quantile(means, [.025, .975]).tolist(),
                                             'resamples': 2000}
        results[candidate + '_vs_' + baseline] = row
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.predictions, allow_pickle=False) as z:
        forecasts = {k: z[k] for k in ['train_quantiles', 'past_rms_quantiles', 'gbdt_quantiles']}
        result = {'score_metrics': {k: quantile_metrics(z['truth'], v) for k, v in forecasts.items()},
                  'paired_score_raw_pinball': contrasts(z['truth'], forecasts, z['anchor_times'])}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
