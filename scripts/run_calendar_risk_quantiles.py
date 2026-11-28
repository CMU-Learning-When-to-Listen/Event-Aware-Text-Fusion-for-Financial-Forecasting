#!/usr/bin/env python3
"""Fixed C05 conditional-quantile diagnostics, separate from signed-return MAE."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from scripts.run_calendar_price_baselines import GBDT, HORIZONS, scale_features
from scripts.run_calendar_price_features import past_only_features

QUANTILES = np.array([.1, .5, .9])
RMS_FEATURE = 'intraday_close_rms_last34_intervals_bp'
FLOOR_QUANTILE = .1
FLOOR_MIN_BP = 1e-6


def validate_targets(targets):
    targets = np.asarray(targets, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 6 or not len(targets) or not np.isfinite(targets).all():
        raise ValueError('Expected nonempty finite six-horizon bp targets')
    return targets


def validate_rms(rms):
    rms = np.asarray(rms, dtype=np.float64)
    if rms.ndim != 1 or not len(rms) or not np.isfinite(rms).all() or np.any(rms < 0):
        raise ValueError('Expected nonnegative finite past RMS vector')
    return rms


class TrainQuantiles:
    """Per-horizon fit-only unconditional empirical quantiles, method=linear."""
    def fit(self, targets):
        targets = validate_targets(targets)
        self.quantiles_ = np.quantile(targets, QUANTILES, axis=0, method='linear').T
        self.fit_samples_ = len(targets)
        return self

    def predict(self, n):
        if not hasattr(self, 'quantiles_') or n < 1:
            raise ValueError('Fit first and request positive row count')
        return np.broadcast_to(self.quantiles_, (n, 6, 3)).copy()


class PastRMSQuantiles:
    """Past-volatility scale with fit-only standardized-return quantiles.

    This is a scale family with zero-return reference location; horizon-specific
    calibration can have nonzero median. sqrt(h/5) is a fixed normalization,
    not an estimated diffusion law (it cancels within each calibrated horizon).
    """
    def fit(self, rms, targets):
        rms, targets = validate_rms(rms), validate_targets(targets)
        if len(rms) != len(targets):
            raise ValueError('Fit RMS and targets must align')
        positive = rms[rms > 0]
        self.floor_bp_ = (max(FLOOR_MIN_BP, float(np.quantile(positive, FLOOR_QUANTILE, method='linear')))
                          if len(positive) else 1.)
        scales = self.scales(rms)
        standardized = targets / scales
        self.standardized_quantiles_ = np.quantile(standardized, QUANTILES, axis=0, method='linear').T
        self.fit_samples_ = len(rms)
        self.fit_positive_rms_samples_ = len(positive)
        return self

    def scales(self, rms):
        if not hasattr(self, 'floor_bp_'):
            raise ValueError('Fit calibration first')
        rms = validate_rms(rms)
        return np.maximum(rms, self.floor_bp_)[:, None] * np.sqrt(np.asarray(HORIZONS)/5)[None, :]

    def predict(self, rms):
        if not hasattr(self, 'standardized_quantiles_'):
            raise ValueError('Fit calibration first')
        return self.scales(rms)[:, :, None] * self.standardized_quantiles_[None, :, :]


def pinball_by_example(truth, prediction):
    truth = validate_targets(truth)
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.shape != (*truth.shape, 3) or not np.isfinite(prediction).all():
        raise ValueError('Expected finite [N,6,3] quantile forecasts')
    error = truth[:, :, None] - prediction
    return np.maximum(QUANTILES[None, None, :]*error, (QUANTILES-1)[None, None, :]*error)


def interval80_metrics(truth, lower, upper):
    """Proper central interval score is undefined for inverted endpoints."""
    truth = validate_targets(truth)
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if lower.shape != truth.shape or upper.shape != truth.shape or not np.isfinite([lower, upper]).all():
        raise ValueError('Finite interval endpoints must match targets')
    if np.any(lower > upper):
        return None
    width = upper-lower
    interval_score = width+10*np.maximum(lower-truth, 0)+10*np.maximum(truth-upper, 0)
    coverage = ((truth >= lower) & (truth <= upper)).astype(np.float64)
    return {'mean_interval_score_bp': float(interval_score.mean()), 'mean_width_bp': float(width.mean()),
        'coverage': float(coverage.mean()),
        'by_horizon': {str(h): {'interval_score_bp': float(interval_score[:, j].mean()),
            'width_bp': float(width[:, j].mean()), 'coverage': float(coverage[:, j].mean())}
            for j, h in enumerate(HORIZONS)}}


def quantile_metrics(truth, prediction):
    raw_loss = pinball_by_example(truth, prediction)
    prediction = np.asarray(prediction, dtype=np.float64)
    rearranged = np.sort(prediction, axis=-1)
    sorted_loss = pinball_by_example(truth, rearranged)
    adjacent_cross = np.any(np.diff(prediction, axis=-1) < 0, axis=-1)
    endpoint_cross = prediction[:, :, 0] > prediction[:, :, 2]
    def loss_summary(loss):
        return {'mean_pinball_bp': float(loss.mean()),
            'by_quantile_mean_pinball_bp': {str(q): float(loss[:, :, i].mean()) for i, q in enumerate(QUANTILES)},
            'by_horizon_mean_pinball_bp': {str(h): float(loss[:, j].mean()) for j, h in enumerate(HORIZONS)}}
    return {'raw': loss_summary(raw_loss), 'rearranged': loss_summary(sorted_loss),
        'raw_adjacent_quantile_crossing_rate': float(adjacent_cross.mean()),
        'raw_endpoint_crossing_rate': float(endpoint_cross.mean()),
        'raw_adjacent_crossing_rate_by_horizon': {str(h): float(adjacent_cross[:, j].mean()) for j, h in enumerate(HORIZONS)},
        'raw_interval80': interval80_metrics(truth, prediction[:, :, 0], prediction[:, :, 2]),
        'raw_interval80_defined_for_all_rows': not bool(endpoint_cross.any()),
        'rearranged_interval80': interval80_metrics(truth, rearranged[:, :, 0], rearranged[:, :, 2])}


def tree_specifications():
    """Exactly18 fixed estimators, no select/score-dependent setting."""
    return {(h, qi): HistGradientBoostingRegressor(loss='quantile', quantile=float(q), **GBDT)
            for h in range(6) for qi, q in enumerate(QUANTILES)}


def run(args):
    from scripts.run_calendar_clock_pair import build_folds, sha, write_json
    from data.decision_price_endpoints import load_calendar_prices, TRAIN_END, PRICE_SHA256, CLOCK_IDS
    import sklearn
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    bars, ordinal, cleaning = load_calendar_prices(args.prices, upper=TRAIN_END)
    folds, audit = build_folds(bars, ordinal, 'decision')
    reference_config = json.loads((args.reference/'config.json').read_text())
    reference_audit = json.loads((args.reference/'audit.json').read_text())
    if (reference_config['clock'] != 'decision' or reference_config['price_sha256'] != PRICE_SHA256
            or reference_config['features'] != 167 or reference_audit != {'cleaning': cleaning, **audit}):
        raise ValueError('C02 reference clock, data, feature count or fold provenance differs')
    if sha(ROOT/'scripts/run_calendar_price_features.py') != reference_config['source_sha256']['scripts/run_calendar_price_features.py']:
        raise ValueError('C02 feature source changed')
    features, rms = {}, {}
    expected = {'fit': 144244, 'select': 36032, 'score': 24855}
    for name, fold in folds.items():
        if len(fold.history) != expected[name]:
            raise ValueError('Unexpected original DEC development population')
        features[name], names = past_only_features(fold.history, fold.past_minutes, fold.times)
        if names != reference_config['feature_names']:
            raise ValueError('C02 feature identities differ')
        rms[name] = features[name][:, names.index(RMS_FEATURE)]
    estimators = tree_specifications()
    config = {'run_id': 'calendar-risk-quantiles-v1', 'code_commit': args.code_commit,
        'clock': 'decision', 'cohort_id': CLOCK_IDS['decision'], 'price_sha256': PRICE_SHA256,
        'upper': str(TRAIN_END), 'reference_run': 'calendar-price-features-v1',
        'features': 167, 'feature_names': names,
        'architectures': {'train_quantiles': 'TrainQuantiles', 'past_rms_quantiles': 'PastRMSQuantiles',
                          'gbdt_quantiles': 'none+GBDT~none~none'},
        'forecast_task': 'signed-return conditional quantiles .1/.5/.9; separate risk/distribution diagnostic',
        'quantiles': QUANTILES.tolist(), 'horizons_minutes': list(HORIZONS),
        'empirical_quantile_method': 'numpy.quantile method=linear; per horizon; fit only',
        'rms_feature': RMS_FEATURE, 'rms_floor': {'positive_fit_rms_quantile': FLOOR_QUANTILE,
            'minimum_bp': FLOOR_MIN_BP, 'all_zero_fit_fallback_bp': 1.},
        'rms_calibration': 'scales=max(rms,fit_floor)*sqrt(horizon/5); fit-only y/scale quantiles per horizon; no evaluation calibration',
        'rms_scale_interpretation': 'sqrt(h/5) is normalization only and cancels with per-horizon calibration; no diffusion law is inferred',
        'gbdt_fixed_parameters': GBDT,
        'gbdt_resolved_parameters_by_quantile': {str(q): estimators[0, i].get_params() for i, q in enumerate(QUANTILES)},
        'primary_metric': 'raw mean pinball in bp, equal weight over windows,6horizons,3quantiles',
        'secondary_metrics': 'predeclared sorted pinball and80% interval score/coverage/width; raw quantile crossings and raw interval metrics when valid',
        'rearrangement': 'always sort3quantile predictions per row/horizon; retain/report raw proper loss; no score-dependent repair choice',
        'scaler_policy': 'same C02 StandardScaler, fit fold only; no target scaling for quantile GBDT',
        'selection_policy': 'no tuning or estimator/checkpoint selection; fixed100iterations and all18GBDT models',
        'score_policy': 'one final score pass per fixed reference after all fits/calibrations; reused development only',
        'reference_config_sha256': sha(args.reference/'config.json'),
        'reference_audit_sha256': sha(args.reference/'audit.json'),
        'source_sha256': {p: sha(ROOT/p) for p in ('scripts/run_calendar_risk_quantiles.py',
            'scripts/run_calendar_price_features.py', 'scripts/run_calendar_price_baselines.py',
            'scripts/run_calendar_clock_pair.py', 'data/decision_price_endpoints.py', 'data/dense_price_endpoints.py')},
        'environment': {'sklearn': sklearn.__version__, 'numpy': np.__version__}, 'threadpool_limit': 4,
        'original_validation_labels_computed': False, 'market_test_scored': False}
    write_json(args.out/'config.json', config)
    write_json(args.out/'audit.json', {'cleaning': cleaning, **audit})
    if args.audit_only:
        print('RISK_QUANTILE_AUDIT_ONLY_OK', flush=True)
        return
    with threadpool_limits(limits=4):
        scaler, scaled = scale_features(*(features[s] for s in ('fit', 'select', 'score')))
        truth = folds['fit'].returns
        unconditional = TrainQuantiles().fit(truth)
        rms_reference = PastRMSQuantiles().fit(rms['fit'], truth)
        model_rows = []
        for (h, qi), tree in estimators.items():
            begin = time.perf_counter()
            tree.fit(scaled[0], truth[:, h])
            row = {'horizon_minutes': HORIZONS[h], 'quantile': float(QUANTILES[qi]),
                   'fit_seconds': time.perf_counter()-begin, 'iterations': tree.n_iter_}
            model_rows.append(row)
            write_json(args.out/'fit-progress.json', model_rows)
            print(json.dumps(row), flush=True)
        with (args.out/'private-weights.pkl').open('wb') as stream:
            pickle.dump({'scaler': scaler, 'TrainQuantiles': unconditional, 'PastRMSQuantiles': rms_reference,
                'gbdt_quantiles': estimators, 'config': config}, stream, protocol=pickle.HIGHEST_PROTOCOL)
        results = {}
        for name, x in zip(('fit', 'select', 'score'), scaled):
            fold = folds[name]
            if name == 'score':
                # All estimation is done and the marker prevents mistaking a
                # partial scoring interruption for a clean automatic rerun.
                write_json(args.out/'score-started.json', {'policy': config['score_policy']})
            predictions = {'train_quantiles': unconditional.predict(len(x)),
                           'past_rms_quantiles': rms_reference.predict(rms[name])}
            trees = np.empty((len(x), 6, 3), dtype=np.float64)
            for (h, qi), tree in estimators.items():
                trees[:, h, qi] = tree.predict(x)
            predictions['gbdt_quantiles'] = trees
            results[name] = {key: quantile_metrics(fold.returns, value) for key, value in predictions.items()}
            np.savez_compressed(args.out/f'private-{name}-predictions.npz', anchor_times=fold.times.astype(str),
                truth=fold.returns, **predictions)
    result = {'configuration': config, 'fold_metrics': results, 'gbdt_fit': model_rows,
        'calibration': {'fit_empirical_quantiles_bp': unconditional.quantiles_.tolist(),
            'fit_rms_floor_bp': rms_reference.floor_bp_, 'fit_positive_rms_samples': rms_reference.fit_positive_rms_samples_,
            'fit_standardized_return_quantiles': rms_reference.standardized_quantiles_.tolist()},
        'runtime_seconds': time.perf_counter()-started, 'score_evaluations_per_reference': 1,
        'market_test_scored': False, 'original_validation_labels_computed': False,
        'limitations': ['All folds are previously used old-training-era development; score comparisons are exploratory.',
            'Risk/quantile forecasts do not replace the primary signed-return MAE research question or establish tradability.',
            'Reported coverage is marginal empirical development coverage, not conditional or finite-sample coverage guarantee.',
            'Overlapping windows and repeated research choices limit statistical independence.',
            'Fixed100tree iterations are a bounded recipe, not proof of optimization convergence.',
            'The RMS scale family excludes overnight increments and is not a full volatility process.']}
    write_json(args.out/'metrics.json', result)
    write_json(args.out/'checksums.json', {p.name: sha(p) for p in sorted(args.out.iterdir()) if p.is_file() and p.name != 'checksums.json'})
    print('CALENDAR_RISK_QUANTILES_FINISHED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prices', 'out', 'reference'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--audit-only', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
