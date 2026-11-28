#!/usr/bin/env python3
"""CPU price baselines on purged old-train calendar development folds."""
import argparse
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
HORIZONS = (5, 10, 15, 20, 25, 30)

ALPHAS = (1, 100, 10000)
GBDT = dict(max_iter=100, max_leaf_nodes=15, min_samples_leaf=50,
            l2_regularization=1, early_stopping=False, learning_rate=.1)


def all_metrics(truth, prediction):
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 6:
        raise ValueError('Expected matched six-horizon forecasts')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('Nonfinite truth or prediction')
    mae = np.abs(truth-prediction).mean(axis=0)
    result = {'mean_mae_bp': float(mae.mean()),
              'mae_by_horizon_bp': {str(h): float(v) for h, v in zip(HORIZONS, mae)}}
    mse = np.mean((truth - prediction) ** 2, axis=0)
    return {**result, 'mean_mse_bp2': float(mse.mean()),
            'mse_by_horizon_bp2': {str(h): float(v) for h, v in zip(HORIZONS, mse)}}


def scale_features(fit, select, score):
    """Fit only on fit history; evaluation arrays cannot affect means/scales."""
    scaler = StandardScaler().fit(fit)
    return scaler, tuple(scaler.transform(x) for x in (fit, select, score))


def choose_ridge(x_fit, y_fit, x_select, y_select):
    """No score inputs: select the lowest six-horizon SELECT MAE, then alpha."""
    candidates, records = {}, {}
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha).fit(x_fit, y_fit)
        candidates[alpha] = model
        records[str(alpha)] = {'fit': all_metrics(y_fit, model.predict(x_fit)),
                               'select': all_metrics(y_select, model.predict(x_select))}
    chosen = min(ALPHAS, key=lambda a: (records[str(a)]['select']['mean_mae_bp'], a))
    return candidates[chosen], chosen, records


def run(args):
    from scripts.run_calendar_clock_pair import build_folds, sha, write_json
    from data.decision_price_endpoints import load_calendar_prices, TRAIN_END, PRICE_SHA256, CLOCK_IDS
    import sklearn
    import threadpoolctl
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    bars, ordinal, cleaning = load_calendar_prices(args.prices, upper=TRAIN_END)
    folds, audit = build_folds(bars, ordinal, args.clock)
    expected = {'fit': 144244, 'select': 36032, 'score': 24855}
    features = {}
    for name, fold in folds.items():
        assert len(fold.history) == expected[name], (name, len(fold.history))
        features[name] = fold.history.reshape(len(fold.history), -1).astype(np.float64)
        assert features[name].shape[1] == 140
        assert np.isfinite(features[name]).all() and np.isfinite(fold.returns).all()
    config = {'run_id': 'calendar-price-baselines-v1', 'clock': args.clock,
              'cohort_id': CLOCK_IDS[args.clock], 'code_commit': args.code_commit,
              'price_sha256': PRICE_SHA256, 'upper': str(TRAIN_END), 'features': '140 flattened OHLC-history values only',
              'scaler_policy': 'StandardScaler fit only on fit fold',
              'architectures': {'ridge': 'none+Ridge~none~none', 'gbdt': 'none+GBDT~none~none'},
              'ridge_alphas': list(ALPHAS), 'ridge_selection': 'minimum select mean six-horizon MAE; ties choose smaller alpha; no refit',
              'gbdt_fixed_parameters': GBDT, 'gbdt_resolved_parameters': HistGradientBoostingRegressor(**GBDT).get_params(),
              'ridge_resolved_parameters': Ridge().get_params(), 'threadpool_limit': 4,
              'score_policy': 'single final score pass after select-only Ridge choice; no score feedback',
              'original_validation_labels_computed': False, 'market_test_scored': False,
              'source_sha256': {p: sha(ROOT/p) for p in ('scripts/run_calendar_price_baselines.py',
                  'scripts/run_calendar_clock_pair.py', 'data/decision_price_endpoints.py', 'data/dense_price_endpoints.py')},
              'environment': {'sklearn': sklearn.__version__, 'numpy': np.__version__,
                              'threadpoolctl': threadpoolctl.__version__}}
    write_json(args.out/'config.json', config)
    write_json(args.out/'audit.json', {'cleaning': cleaning, **audit})
    with threadpool_limits(limits=4):
        scaler, scaled = scale_features(*(features[s] for s in ('fit', 'select', 'score')))
        xfit, xselect, xscore = scaled
        np.savez_compressed(args.out/'private-scales.npz', mean=scaler.mean_, scale=scaler.scale_, var=scaler.var_,
                            n_samples_seen=scaler.n_samples_seen_)
        ridge, alpha, ridge_records = choose_ridge(xfit, folds['fit'].returns, xselect, folds['select'].returns)
        trees = [HistGradientBoostingRegressor(**GBDT).fit(xfit, folds['fit'].returns[:, i]) for i in range(len(HORIZONS))]
        median = np.median(folds['fit'].returns, axis=0)
        weights = {'scaler': scaler, 'ridge': ridge, 'gbdt_by_horizon': trees, 'fit_train_median': median,
                   'selected_alpha': alpha, 'config': config}
        with (args.out/'private-weights.pkl').open('wb') as stream:
            pickle.dump(weights, stream, protocol=pickle.HIGHEST_PROTOCOL)
        results = {}
        # All tuning is complete before the score loop; no code path changes models thereafter.
        for name, x in zip(('fit', 'select', 'score'), scaled):
            truth = folds[name].returns
            predictions = {'ridge': ridge.predict(x), 'gbdt': np.column_stack([m.predict(x) for m in trees]),
                           'trainMedian': np.broadcast_to(median, truth.shape), 'Persistence': np.zeros_like(truth)}
            results[name] = {key: all_metrics(truth, pred) for key, pred in predictions.items()}
            if name == 'score':
                np.savez_compressed(args.out/'private-score-predictions.npz', anchor_times=folds[name].times.astype(str),
                                    truth=truth, **predictions)
    artifacts = {p.name: sha(p) for p in sorted(args.out.iterdir()) if p.is_file()}
    result = {'configuration': config, 'selected_alpha': alpha, 'ridge_candidate_fit_select_metrics': ridge_records,
              'fold_metrics': results, 'fit_train_median_bp': median.tolist(),
              'scales_sha256': artifacts['private-scales.npz'], 'artifact_sha256': artifacts,
              'runtime_seconds': time.perf_counter()-started, 'score_evaluations_per_baseline': 1,
              'market_test_scored': False, 'limitations': ['All folds are within the former training period; score is development, not final test.',
              'Overlapping windows are correlated.', 'Matched cohort and clock are required for comparisons.',
              'GBDT uses fixed settings with no internal early-stopping split; library defaults are version-recorded.']}
    write_json(args.out/'metrics.json', result)
    write_json(args.out/'checksums.json', {p.name: sha(p) for p in sorted(args.out.iterdir()) if p.is_file() and p.name != 'checksums.json'})
    print('CALENDAR_PRICE_BASELINES_FINISHED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clock', choices=('decision', 'embargo'), required=True)
    for name in ('prices', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
