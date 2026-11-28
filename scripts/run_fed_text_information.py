#!/usr/bin/env python3
"""Fixed regularized text/metadata references on the existing Fed development cohort.

Run --audit-only first. Full execution requires the hash of that reviewed audit.
Only original train/validation are permitted; validation is reused development data.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import sklearn

from scripts.encode_fed_qwen_chunks import load_rows, sha
import data.fed_spx_endpoints as endpoints

RUN_ID = 'fed-text-information-v1'
ALPHAS = (1., 100., 10000.)
NAMES = ('TrainMedian', 'EventMetadata', 'TFIDF', 'QwenFirst2048', 'QwenFull')
ARCHITECTURES = {
    'TrainMedian': 'TrainMedian', 'EventMetadata': 'EventMetadata',
    'TFIDF': 'TFIDF+none~Pool~Ridge',
    'QwenFirst2048': 'Qwen3-Embedding-0.6B(frozen)+none~First2048~Ridge',
    'QwenFull': 'Qwen3-Embedding-0.6B(frozen)+none~TokenWeightedPool~Ridge'}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def instant_weights(instants):
    keys, inverse, counts = np.unique(np.asarray(instants).astype(str), return_inverse=True, return_counts=True)
    return 1. / counts[inverse]


def weighted_median(y, weights):
    y, weights = np.asarray(y), np.asarray(weights)
    output = []
    for column in y.T:
        order = np.argsort(column, kind='stable')
        output.append(column[order[np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2, side='left')]])
    return np.asarray(output)


def weighted_metrics(y, pred, weights):
    error = np.average(np.abs(y - pred), axis=0, weights=weights)
    return {'mean_mae_bp': float(error.mean()), 'mae_by_horizon_bp': {
        str(h): float(v) for h, v in zip(endpoints.HORIZONS, error)}}


def full_embeddings(z):
    offsets, counts = z['doc_offsets'], z['chunk_token_counts']
    vectors = []
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        if b <= a or int(counts[a:b].sum()) != z['doc_token_counts'][i]:
            raise ValueError('Invalid chunk token accounting')
        v = np.average(z['chunk_embeddings'][a:b].astype(np.float64), axis=0, weights=counts[a:b])
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError('Nonfinite/zero full-document embedding')
        vectors.append(v / norm)
    return np.asarray(vectors)


def date_folds(rows, supports):
    """Four date blocks fixed from metadata; purge physical support intersections."""
    dates = np.asarray([r['market_et'][:10] for r in rows])
    blocks = np.array_split(np.unique(dates), 4)
    if any(not len(b) for b in blocks):
        raise ValueError('At least four release dates required')
    folds, audit = [], []
    for i in range(1, 4):
        fit0 = np.flatnonzero(np.isin(dates, np.concatenate(blocks[:i])))
        dev = np.flatnonzero(np.isin(dates, blocks[i]))
        dev_bars = set().union(*(supports[j] for j in dev))
        fit = np.asarray([j for j in fit0 if not (supports[j] & dev_bars)], dtype=int)
        if not len(fit) or not len(dev):
            raise ValueError('Empty purged fold')
        fit_bars = set().union(*(supports[j] for j in fit))
        if fit_bars & dev_bars or set(dates[fit]) & set(dates[dev]):
            raise ValueError('Cross-fold support/date sharing')
        folds.append((fit, dev))
        audit.append({'fold': i, 'fit_docs_before_purge': len(fit0), 'fit_docs': len(fit),
            'development_docs': len(dev), 'purged_event_ids': [rows[j]['event_id'] for j in fit0 if j not in fit],
            'fit_last_date': str(max(dates[fit])), 'development_first_date': str(min(dates[dev])),
            'development_last_date': str(max(dates[dev])),
            'fit_instants': len({rows[j]['market_et'] for j in fit}),
            'development_instants': len({rows[j]['market_et'] for j in dev}), 'cross_fold_shared_bars': 0})
    return folds, {'date_blocks': [[str(b[0]), str(b[-1]), len(b)] for b in blocks], 'folds': audit}


def bounded_legacy_prices(path, upper):
    """Preserve legacy sort/dedup/09:30..16:00 policy; parse OHLC only <= upper.

    Date metadata of the unsorted file is scanned, and its frozen bytes are hashed.
    Later OHLC strings are never converted to numbers or used to construct labels.
    """
    raw = pd.read_csv(path, dtype=str)
    times = pd.to_datetime(raw['date'], errors='raise')
    raw = raw.loc[times <= pd.Timestamp(upper)].copy()
    raw['date'] = times[times <= pd.Timestamp(upper)]
    for column in ('Open', 'High', 'Low', 'Close'):
        raw[column] = pd.to_numeric(raw[column], errors='raise')
    dup = raw[raw.date.duplicated(keep=False)]
    if len(dup) and dup.groupby('date')[['Open', 'High', 'Low', 'Close']].nunique().max().max() > 1:
        raise ValueError('Conflicting duplicate prices')
    bars = raw.drop_duplicates('date').sort_values('date')
    hm = bars.date.dt.strftime('%H:%M')
    bars = bars.loc[(hm >= '09:30') & (hm <= '16:00')].reset_index(drop=True)
    if bars.date.max() > pd.Timestamp(upper):
        raise ValueError('Price upper bound failed')
    return bars, {'numeric_price_upper_bar_start': str(upper)}


def load_inputs(args):
    if args.alignment is not None:
        if sha(args.alignment) != endpoints.INPUT_SHA256['alignment']:
            raise ValueError('Explicit alignment must be byte-identical frozen input')
        endpoints.ALIGNMENT = args.alignment
    rows, features = {}, {}
    embedding_provenance = json.loads((args.embeddings / 'aggregate.json').read_text())
    for split in ('train', 'val'):
        source = load_rows(args.text_dir, split)
        if sha(args.embeddings / (split + '.npz')) != embedding_provenance['private_file_sha256'][split + '.npz']:
            raise ValueError('Completed Qwen feature hash mismatch')
        z = np.load(args.embeddings / (split + '.npz'), allow_pickle=False)
        order = z['event_ids'].astype(str).tolist()
        source_map = {r['event_id']: r for r in source}
        if len(set(order)) != len(order) or set(order) != set(source_map):
            raise ValueError('Exact text/embedding membership mismatch')
        rows[split] = [source_map[event_id] for event_id in order]
        if not np.isfinite(z['first2048_embeddings']).all():
            raise ValueError('Nonfinite prefix features')
        features[split] = {'QwenFirst2048': z['first2048_embeddings'].astype(np.float64),
                           'QwenFull': full_embeddings(z)}

    # This metadata-only split is fixed and fingerprinted before computing targets.
    empty_support = [set() for _ in rows['train']]
    _, initial_dates = date_folds(rows['train'], empty_support)
    metadata_plan = {'event_order': {s: [r['event_id'] for r in rows[s]] for s in rows},
                     'date_split_before_targets': initial_dates}
    write_json(args.out / 'metadata-plan.json', metadata_plan)
    alignment = pd.read_csv(endpoints.ALIGNMENT)
    alignment = alignment.loc[alignment['event_id'].isin(metadata_plan['event_order']['train'] +
                                                        metadata_plan['event_order']['val'])].copy()
    # The seven target bars start at origin-5min ... origin+25min.
    upper = (pd.to_datetime(alignment.available_et).dt.ceil('5min') + pd.Timedelta(minutes=25)).max()
    captured = {}
    def limited_load(path):
        bars, report = bounded_legacy_prices(path, upper)
        captured['bars'] = bars
        return bars, report
    with patch.object(endpoints, 'load_prices', limited_load):
        cohorts, endpoint_audit = endpoints.load_endpoint_cohorts(args.prices)
    times = pd.DatetimeIndex(captured['bars'].date)
    supports, labels, metadata = {}, {}, {}
    for split in ('train', 'val'):
        c = cohorts[split]
        index = c.rows.set_index('event_id')
        aligned = alignment.set_index('event_id')
        support, truth = [], []
        for r in rows[split]:
            event = index.loc[r['event_id']]
            if (pd.Timestamp(event.market_et) != pd.Timestamp(r['market_et']).tz_localize(None)
                    or str(event.event_type) != r['event_type']):
                raise ValueError('Event metadata/endpoint mismatch')
            if pd.Timestamp(event.text_cutoff_utc) != pd.Timestamp(r['text_cutoff_utc']):
                raise ValueError('Text cutoff mismatch')
            old = aligned.loc[r['event_id']]
            first = times.get_loc(pd.Timestamp(old.input_first_bar))
            last = times.get_loc(pd.Timestamp(old.input_last_bar))
            if last - first != 34:
                raise ValueError('Unexpected legacy history support')
            origin = pd.Timestamp(event.origin_et)
            target = times.get_indexer(pd.date_range(origin - pd.Timedelta(minutes=5), periods=7, freq='5min'))
            if np.any(target < 0):
                raise ValueError('Missing target support')
            support.append(set(range(first, last + 1)) | set(target.tolist()))
            truth.append(c.returns[c.rows.index[c.rows.event_id == r['event_id']][0]])
        supports[split], labels[split] = support, np.asarray(truth)
        metadata[split] = {'documents': len(rows[split]),
            'instants': len({r['market_et'] for r in rows[split]}),
            'dates': len({r['market_et'][:10] for r in rows[split]}),
            'types': pd.Series([r['event_type'] for r in rows[split]]).value_counts().to_dict(),
            'target_sha256': hashlib.sha256(labels[split].tobytes()).hexdigest()}
    if set().union(*supports['train']) & set().union(*supports['val']):
        raise ValueError('Text cohorts share train/validation physical price bars')
    # Original validation endpoint provenance is checked event by event, never count alone.
    with zipfile.ZipFile(args.legacy_validation_zip) as archive:
        legacy = np.load(io.BytesIO(archive.read('val-paired.npz')), allow_pickle=False)
        keys = legacy.files
        old_ids = legacy['event_ids'].astype(str) if 'event_ids' in keys else legacy['event_id'].astype(str)
        old_truth = legacy['truth']
        look = {x: i for i, x in enumerate(old_ids)}
        order = [look[r['event_id']] for r in rows['val']]
        if set(old_ids) != set(metadata_plan['event_order']['val']):
            raise ValueError('Legacy validation ID membership mismatch')
        max_target_difference = float(np.max(np.abs(old_truth[order] - labels['val'])))
        np.testing.assert_allclose(old_truth[order], labels['val'], rtol=0, atol=1e-11)
    folds, fold_audit = date_folds(rows['train'], supports['train'])
    if fold_audit['date_blocks'] != initial_dates['date_blocks']:
        raise ValueError('Date boundaries changed after label construction')
    audit = {'run_id': RUN_ID, 'source_sha256': {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))},
        'inputs': {'prices_sha256': sha(args.prices), 'alignment_sha256': sha(endpoints.ALIGNMENT),
            'catalog_sha256': sha(endpoints.CATALOG),
            'text_jsonl_sha256': {s: sha(args.text_dir / (s + '.jsonl')) for s in rows},
            'qwen_npz_sha256': {s: sha(args.embeddings / (s + '.npz')) for s in rows},
            'legacy_validation_zip_sha256': sha(args.legacy_validation_zip)},
        'metadata_plan_sha256': sha(args.out / 'metadata-plan.json'),
        'splits': metadata, 'folds': fold_audit,
        'legacy_validation_targets_eventwise_allclose': {'rtol': 0, 'atol_bp': 1e-11,
            'max_absolute_difference_bp': max_target_difference, 'event_ids_exact': True},
        'qwen_model': {'id': embedding_provenance['model_id'], 'revision': embedding_provenance['model_revision'],
                       'aggregate_sha256': sha(args.embeddings / 'aggregate.json')},
        'endpoint_audit': endpoint_audit, 'numeric_price_upper_bar_start': str(upper),
        'numeric_prices_after_bound_parsed': False, 'test_labels_constructed': False,
        'cross_split_shared_price_bars': 0, 'horizons_minutes': list(endpoints.HORIZONS),
        'candidate_names': list(NAMES), 'alphas': list(ALPHAS),
        'selection': 'Train-only three expanding date-grouped full-support-purged folds; pooled instant-weighted MAE',
        'full_pooling': 'Token-count-weighted mean of normalized chunk embeddings, then L2 normalize',
        'objective': 'Weighted squared error with Ridge L2; alpha selected on mean endpoint MAE',
        'validation_role': 'Reused exploratory development validation; fixed candidates evaluated once',
        'environment': {'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__}}
    return rows, features, labels, folds, audit


def representations(name, fit_rows, eval_rows, fit_features, eval_features):
    if name == 'TFIDF':
        transform = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, min_df=2, dtype=np.float64)
        return (transform.fit_transform([r['model_text'] for r in fit_rows]),
                transform.transform([r['model_text'] for r in eval_rows]))
    if name == 'EventMetadata':
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        def categories(rows):
            return [[r['event_type'], str(pd.Timestamp(r['market_et']).weekday())] for r in rows]
        def cyclic(rows):
            minute = np.array([pd.Timestamp(r['market_et']).hour * 60 + pd.Timestamp(r['market_et']).minute for r in rows])
            angle = 2 * np.pi * minute / 1440
            return np.stack([np.sin(angle), np.cos(angle)], axis=1)
        return (np.concatenate([encoder.fit_transform(categories(fit_rows)), cyclic(fit_rows)], axis=1),
                np.concatenate([encoder.transform(categories(eval_rows)), cyclic(eval_rows)], axis=1))
    scale = StandardScaler()
    scale.fit(fit_features[name], sample_weight=instant_weights([r['market_et'] for r in fit_rows]))
    return scale.transform(fit_features[name]), scale.transform(eval_features[name])


def subset(features, ids):
    return {key: value[ids] for key, value in features.items()}


def fit_predict(name, alpha, fit_rows, eval_rows, fit_features, eval_features, y):
    weights = instant_weights([r['market_et'] for r in fit_rows])
    if name == 'TrainMedian':
        return np.broadcast_to(weighted_median(y, weights), (len(eval_rows), y.shape[1])).copy()
    x, v = representations(name, fit_rows, eval_rows, fit_features, eval_features)
    estimator = Ridge(alpha=alpha, fit_intercept=True, solver='lsqr', tol=1e-8, max_iter=10000)
    estimator.fit(x, y, sample_weight=weights)
    return estimator.predict(v)


def block_gain(y, baseline, candidate, instants, block=5, draws=2000):
    weights = instant_weights(instants)
    dates, inverse = np.unique(np.asarray(instants).astype(str).astype('U10'), return_inverse=True)
    errors = (np.abs(y - baseline) - np.abs(y - candidate)).mean(axis=1)
    numerator = np.bincount(inverse, weights=weights * errors)
    denominator = np.bincount(inverse, weights=weights)
    rng = np.random.default_rng(20261128)
    means = []
    for _ in range(draws):
        starts = rng.integers(0, len(dates), size=int(np.ceil(len(dates) / block)))
        ids = ((starts[:, None] + np.arange(block)) % len(dates)).ravel()[:len(dates)]
        means.append(numerator[ids].sum() / denominator[ids].sum())
    return {'gain_bp': float(numerator.sum() / denominator.sum()),
            'date_block_length': block, 'resamples': draws,
            'ci95_bp': np.quantile(means, [.025, .975]).tolist()}


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'metrics.json').exists() or (args.out / 'validation-started.json').exists():
        raise ValueError('Already evaluated: do not re-score existing validation')
    rows, features, labels, folds, audit = load_inputs(args)
    audit_path = args.out / 'audit.json'
    encoded = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + '\n'
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    if not args.audit_only and (not audit_path.exists() or args.reviewed_audit_sha256 != sha(audit_path)
                                or audit_path.read_text() != encoded):
        raise ValueError('Full fitting requires byte-identical reviewed audit and its SHA256')
    audit_path.write_text(encoded)
    if args.audit_only:
        print(json.dumps({'audit_sha256': digest, 'splits': audit['splits'], 'folds': audit['folds']}), flush=True)
        return
    selection, selected = {}, {}
    for name in NAMES:
        scores = []
        for alpha in ((0.,) if name == 'TrainMedian' else ALPHAS):
            fold_metrics, total_error, total_weight = [], 0., 0.
            for fit, dev in folds:
                pred = fit_predict(name, alpha, [rows['train'][i] for i in fit], [rows['train'][i] for i in dev],
                    subset(features['train'], fit), subset(features['train'], dev), labels['train'][fit])
                w = instant_weights([rows['train'][i]['market_et'] for i in dev])
                metric = weighted_metrics(labels['train'][dev], pred, w)
                total_error += metric['mean_mae_bp'] * w.sum()
                total_weight += w.sum()
                fold_metrics.append(metric)
            scores.append({'alpha': alpha, 'pooled_mean_mae_bp': total_error / total_weight, 'folds': fold_metrics})
        selected[name] = min(scores, key=lambda s: (s['pooled_mean_mae_bp'], -s['alpha']))['alpha']
        selection[name] = scores
    write_json(args.out / 'selection.json', {'selected_alpha': selected, 'train_folds_only': selection})
    write_json(args.out / 'validation-started.json', {'audit_sha256': digest, 'code_commit': args.code_commit,
                                                    'policy': 'No resume or repeated validation fit'})
    predictions = {}
    for name in NAMES:
        predictions[name] = fit_predict(name, selected[name], rows['train'], rows['val'],
            features['train'], features['val'], labels['train'])
        if not np.isfinite(predictions[name]).all():
            raise ValueError('Nonfinite predictions')
    instants = np.array([r['market_et'] for r in rows['val']])
    w = instant_weights(instants)
    result = {'run_id': RUN_ID, 'code_commit': args.code_commit, 'audit_sha256': digest,
        'architectures': ARCHITECTURES, 'selected_alpha': selected,
        'selection': selection, 'validation': {name: weighted_metrics(labels['val'], pred, w)
                                            for name, pred in predictions.items()},
        'gains_over_train_median': {name: {str(b): block_gain(labels['val'], predictions['TrainMedian'], pred, instants, b)
                                          for b in (5, 10)} for name, pred in predictions.items() if name != 'TrainMedian'},
        'gains_over_metadata': {name: {str(b): block_gain(labels['val'], predictions['EventMetadata'], pred, instants, b)
                                      for b in (5, 10)} for name, pred in predictions.items() if name in ('TFIDF', 'QwenFirst2048', 'QwenFull')},
        'validation_evaluations': 1, 'test_labels_constructed': False,
        'limitations': ['Original validation has been reused; all findings exploratory.',
            'Squared-error fit differs from MAE selection and does not establish median-optimal performance.',
            'Small, temporally shifted event-type composition; modern encoder pretraining may contain later knowledge.',
            'Token chunks are not recovered original paragraphs; weighted pooling loses document order.',
            'Intervals condition on fixed candidate selection; no multiplicity adjustment.',
            'Price+metadata and joint models are separate pending comparisons.']}
    np.savez_compressed(args.out / 'private-val-predictions.npz', event_ids=np.array([r['event_id'] for r in rows['val']]),
        market_et=instants, truth=labels['val'], weights=w, **predictions)
    write_json(args.out / 'metrics.json', result)
    print(json.dumps({'finished': RUN_ID, 'validation': result['validation'], 'selected_alpha': selected}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('prices', 'text-dir', 'embeddings', 'legacy-validation-zip', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--alignment', type=Path, help='Optional byte-identical frozen alignment copy')
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--reviewed-audit-sha256')
    run(p.parse_args())


if __name__ == '__main__':
    main()
