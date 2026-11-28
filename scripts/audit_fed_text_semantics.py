#!/usr/bin/env python3
"""Train-only category probes and strictly past text-change feature preparation.

No validation text, prices or return targets are accepted. Category accuracy is
not evidence of financial predictability. Difference features are not surprises.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.run_fed_text_information import date_folds, full_embeddings, instant_weights, write_json

KINDS = ('fomc_statement', 'fomc_minutes')
EVENT_TYPES = ('fed_board_monetary_release', 'fed_speech', 'fed_testimony', 'fomc_minutes', 'fomc_statement')
POLICY_TERMS = ('inflation', 'unemployment', 'federal funds', 'target range',
                'interest rate', 'balance sheet', 'accommodation', 'employment', 'economic activity')
NUMBERS = re.compile(r'(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:\s*(?:percent|%|basis points?))?', re.I)


def previous_public(rows, kinds=KINDS):
    """Nearest eligible same-kind cache row, never a same-instant document.

    Conservative cache-ready time is market+5min. It must precede current text
    cutoff, as must the prior text cutoff and market instant. This source archive
    may miss actual earlier public releases; call this nearest *available* prior.
    """
    previous = np.full(len(rows), -1, dtype=np.int64)
    for i, current in enumerate(rows):
        if current['event_type'] not in kinds:
            continue
        cutoff = pd.Timestamp(current['text_cutoff_utc'])
        market = pd.Timestamp(current['market_et'])
        eligible = []
        for j, prior in enumerate(rows):
            if prior['event_type'] != current['event_type']:
                continue
            prior_cutoff, prior_market = pd.Timestamp(prior['text_cutoff_utc']), pd.Timestamp(prior['market_et'])
            if (prior_cutoff < cutoff and prior_market < market and
                    prior_market + pd.Timedelta(minutes=5) < cutoff):
                eligible.append(j)
        if eligible:
            previous[i] = max(eligible, key=lambda j: (pd.Timestamp(rows[j]['market_et']), rows[j]['event_id']))
    return previous


def novelty_fold(rows, fit, dev, previous, features):
    """Fit lexical vocabulary on permitted fit/current and prior text only."""
    permitted = sorted(set(fit.tolist()) | {int(previous[j]) for j in fit if previous[j] >= 0})
    transform = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, min_df=2, dtype=np.float64)
    transform.fit([rows[i]['model_text'] for i in permitted])
    output = {}
    for name, ids in [('fit', fit), ('development', dev)]:
        mask = previous[ids] >= 0
        current = transform.transform([rows[i]['model_text'] for i in ids])
        past = transform.transform([rows[previous[i]]['model_text'] if previous[i] >= 0 else '' for i in ids])
        delta = (current - past).multiply(mask[:, None]).tocsr()
        delta.eliminate_zeros()
        qwen = {key: (x[ids] - x[np.maximum(previous[ids], 0)]) * mask[:, None]
                for key, x in features.items()}
        output[name] = {'ids': ids, 'has_previous': mask.astype(np.int8), 'TFIDF': delta, **qwen}
    return output, {'vocabulary_size': len(transform.vocabulary_),
                    'vocabulary_fit_event_ids': [rows[i]['event_id'] for i in permitted]}


def lexical_counts(rows):
    output = []
    for row in rows:
        model, original = row['model_text'], row['text']
        model_numbers, original_numbers = NUMBERS.findall(model), NUMBERS.findall(original)
        output.append({'event_id': row['event_id'], 'event_type': row['event_type'],
            'numeric_spans_model_text': len(model_numbers), 'numeric_spans_source_text': len(original_numbers),
            'source_numeric_occurrences_missing_after_model_text': sum((Counter(original_numbers) - Counter(model_numbers)).values()),
            'policy_phrase_counts': {term: len(re.findall(r'\b' + re.escape(term) + r'\b', model, re.I))
                                     for term in POLICY_TERMS}})
    return output


def classify_fold(rows, features, fit, dev):
    y = np.asarray([r['event_type'] for r in rows])
    w = instant_weights([rows[i]['market_et'] for i in fit])
    v = instant_weights([rows[i]['market_et'] for i in dev])
    counts = {name: float(w[y[fit] == name].sum()) for name in sorted(set(y[fit]))}
    majority = max(counts, key=lambda name: (counts[name], name))
    predictions = {'Majority': np.repeat(majority, len(dev))}
    degenerate = len(counts) == 1
    for name in ('TFIDF', 'QwenFirst2048', 'QwenFull'):
        if degenerate:
            predictions[name] = predictions['Majority'].copy()
            continue
        if name == 'TFIDF':
            transform = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=2000)
            x = transform.fit_transform([rows[i]['model_text'] for i in fit])
            z = transform.transform([rows[i]['model_text'] for i in dev])
        else:
            scale = StandardScaler().fit(features[name][fit], sample_weight=w)
            x, z = scale.transform(features[name][fit]), scale.transform(features[name][dev])
        estimator = RidgeClassifier(alpha=100., solver='lsqr', tol=1e-8, max_iter=10000)
        estimator.fit(x, y[fit], sample_weight=w)
        predictions[name] = estimator.predict(z)
    metrics = {name: {'accuracy': float(accuracy_score(y[dev], prediction, sample_weight=v)),
        'macro_f1_fixed_five_types': float(f1_score(y[dev], prediction, labels=list(EVENT_TYPES), average='macro', sample_weight=v, zero_division=0)),
        'macro_f1_development_present_types': float(f1_score(y[dev], prediction, labels=sorted(set(y[dev])), average='macro', sample_weight=v, zero_division=0))}
        for name, prediction in predictions.items()}
    return metrics, predictions, {'fit_categories': sorted(counts), 'fit_instant_weight_by_category': counts,
        'development_categories': sorted(set(y[dev])), 'development_types_absent_from_fit': sorted(set(y[dev]) - set(y[fit])),
        'single_class_fit_fallback': degenerate}


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    rows = load_rows(args.text_dir, 'train')
    z = np.load(args.embeddings / 'train.npz', allow_pickle=False)
    source = {r['event_id']: r for r in rows}
    ids = z['event_ids'].astype(str).tolist()
    if set(ids) != set(source) or len(ids) != 171:
        raise ValueError('Exact171 train document membership required')
    rows = [source[event_id] for event_id in ids]
    provenance = json.loads((args.embeddings / 'aggregate.json').read_text())
    if sha(args.embeddings / 'train.npz') != provenance['private_file_sha256']['train.npz']:
        raise ValueError('Qwen train feature hash mismatch')
    audit = json.loads(args.forecast_audit.read_text())
    folds, split = date_folds(rows, [set() for _ in rows])
    if split['date_blocks'] != audit['folds']['date_blocks'] or any(
            f['cross_fold_shared_bars'] for f in audit['folds']['folds']):
        raise ValueError('Requires already verified disjoint forecast-protocol date folds')
    features = {'QwenFirst2048': z['first2048_embeddings'].astype(np.float64), 'QwenFull': full_embeddings(z)}
    previous = previous_public(rows)
    counts = lexical_counts(rows)
    write_json(args.out / 'private-lexical-counts.json', counts)
    selected = np.array([i for i, r in enumerate(rows) if r['event_type'] in KINDS])
    pairs = [{'event_id': rows[i]['event_id'], 'type': rows[i]['event_type'],
        'previous_event_id': rows[previous[i]]['event_id'] if previous[i] >= 0 else None,
        'gap_days': float((pd.Timestamp(rows[i]['market_et']) - pd.Timestamp(rows[previous[i]]['market_et'])).total_seconds() / 86400) if previous[i] >= 0 else None}
        for i in selected]
    write_json(args.out / 'private-past-pairs.json', pairs)
    novelty = []
    from scipy import sparse
    for k, (fit, dev) in enumerate(folds, 1):
        fit, dev = fit[np.isin(fit, selected)], dev[np.isin(dev, selected)]
        values, details = novelty_fold(rows, fit, dev, previous, features)
        details.update({'fold': k, 'fit_documents': len(fit), 'development_documents': len(dev)})
        for name, value in values.items():
            sparse.save_npz(args.out / f'private-novelty-fold{k}-{name}-tfidf.npz', value['TFIDF'])
            np.savez_compressed(args.out / f'private-novelty-fold{k}-{name}-qwen.npz',
                event_ids=np.array([rows[i]['event_id'] for i in value['ids']]), previous_ids=previous[value['ids']],
                has_previous=value['has_previous'], first2048_delta=value['QwenFirst2048'], full_delta=value['QwenFull'])
            details[name + '_with_previous'] = int(value['has_previous'].sum())
        novelty.append(details)
    result = {'status': 'feature preparation; no return fitting', 'code_commit': args.code_commit,
        'source_sha256': {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))},
        'input_sha256': {'train_jsonl': sha(args.text_dir / 'train.jsonl'),
            'qwen_train_npz': sha(args.embeddings / 'train.npz'), 'forecast_audit': sha(args.forecast_audit)},
        'train_only': True, 'validation_opened': False, 'prices_or_return_targets_opened': False,
        'train_documents': len(rows), 'date_blocks': split['date_blocks'],
        'novelty_types': list(KINDS), 'novelty_documents': len(selected),
        'with_previous': int((previous[selected] >= 0).sum()),
        'without_previous': int((previous[selected] < 0).sum()), 'novelty_folds': novelty,
        'previous_policy': 'same kind, prior cutoff < current cutoff, prior market < current market and prior market+5min < current cutoff; latest eligible market then ID tie-break',
        'missing_policy': 'All difference features zero plus has_previous=0; unknown difference, not evidence of unchanged language',
        'lexical_missing_source_numeric_occurrences': sum(c['source_numeric_occurrences_missing_after_model_text'] for c in counts),
        'lexical_aggregate_by_type': {kind: {
            'documents': sum(r['event_type'] == kind for r in rows),
            'numeric_spans': sum(c['numeric_spans_model_text'] for c in counts if c['event_type'] == kind),
            'policy_phrase_occurrences': {term: sum(c['policy_phrase_counts'][term] for c in counts if c['event_type'] == kind) for term in POLICY_TERMS}}
            for kind in EVENT_TYPES},
        'limitations': ['Predecessor is nearest in the available archive, which is not an exhaustive public history.',
            'Previous development documents may be used only when already public; no vocabulary is fit on development text.',
            'Text differences are not monetary surprises without expectations.',
            'Lexical numeric/keyword counts do not prove embedding preservation or return value.']}
    if args.fit_probes:
        metrics, private_predictions = [], {}
        for k, (fit, dev) in enumerate(folds, 1):
            scores, prediction, categories = classify_fold(rows, features, fit, dev)
            metrics.append({'fold': k, 'fit_documents': len(fit), 'development_documents': len(dev),
                            'metrics': scores, **categories})
            for name, pred in prediction.items():
                private_predictions[f'fold{k}_{name}'] = pred
            private_predictions[f'fold{k}_event_ids'] = np.array([rows[i]['event_id'] for i in dev])
        np.savez_compressed(args.out / 'private-category-probe-predictions.npz', **private_predictions)
        result['category_probes'] = metrics
        result['category_probe_alpha'] = 100.
        dev_ids = np.concatenate([dev for _, dev in folds])
        y = np.asarray([r['event_type'] for r in rows])[dev_ids]
        weights = instant_weights([rows[i]['market_et'] for i in dev_ids])
        result['pooled_category_probes'] = {}
        for name in ('Majority', 'TFIDF', 'QwenFirst2048', 'QwenFull'):
            pred = np.concatenate([private_predictions[f'fold{k}_{name}'] for k in range(1, 4)])
            result['pooled_category_probes'][name] = {
                'documents': len(dev_ids), 'instants': int(round(weights.sum())),
                'accuracy': float(accuracy_score(y, pred, sample_weight=weights)),
                'macro_f1_fixed_five_types': float(f1_score(y, pred, labels=list(EVENT_TYPES), average='macro', sample_weight=weights, zero_division=0))}
    write_json(args.out / 'preparation.json', result)
    print(json.dumps({key: result[key] for key in ('status', 'train_documents', 'novelty_documents', 'with_previous', 'without_previous')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('text-dir', 'embeddings', 'forecast-audit', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--fit-probes', action='store_true', help='Fit fixed category probes on train-only folds; no returns')
    run(p.parse_args())


if __name__ == '__main__':
    main()
