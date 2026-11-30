#!/usr/bin/env python3
"""Fixed training-only chronological lexical return reference."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scripts.run_fed_text_information import instant_weights


def lexical_matrices(fit_rows, dev_rows):
    """Fit vocabulary and weighted column scaling solely on fold-fit text."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, min_df=2)
    fit = vectorizer.fit_transform([row['model_text'] for row in fit_rows]).toarray()
    dev = vectorizer.transform([row['model_text'] for row in dev_rows]).toarray()
    scaler = StandardScaler().fit(fit, sample_weight=instant_weights([r['market_et'] for r in fit_rows]))
    return scaler.transform(fit), scaler.transform(dev), vectorizer


def run(args):
    import argparse, hashlib, json, time
    from sklearn.linear_model import Ridge
    from threadpoolctl import threadpool_limits
    from scripts.fed_reference_training import load_train
    from scripts.run_fed_price_text_references import ALPHAS, fit_predict, matrices, subset
    from scripts.run_fed_text_information import weighted_metrics
    if args.out.exists():
        raise FileExistsError('Output already exists; refusing overwrite')
    protocol = json.loads(args.protocol.read_text())
    for file, digest in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen source hash mismatch: ' + file)
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    start = time.monotonic()
    rows, features, y, folds, provenance = load_train(args, include_embeddings=False)
    # A pre-extracted train-only reference is required: it must contain no validation fields.
    reference = json.loads(args.train_reference.read_text())
    if provenance['folds'] != reference['folds']:
        raise ValueError('Fold/purge parity mismatch')
    selection = {name: [] for name in ('TrainMedian', 'PriceMetadata', 'PriceMetadataTfidf')}
    with threadpool_limits(limits=4):
        for name in selection:
            for alpha in ((0.,) if name == 'TrainMedian' else ALPHAS):
                detail = []; total = 0.; accum = 0.
                for fit, dev in folds:
                    fr = [rows[i] for i in fit]; dr = [rows[i] for i in dev]
                    ff, df = subset(features, fit), subset(features, dev)
                    if name == 'PriceMetadataTfidf':
                        x, z, _ = matrices('PriceMetadata', fr, dr, ff, df)
                        tx, tz, _ = lexical_matrices(fr, dr)
                        model = Ridge(alpha=alpha, solver='lsqr', tol=1e-8, max_iter=10000)
                        model.fit(np.column_stack([x, tx]), y[fit], sample_weight=instant_weights([r['market_et'] for r in fr]))
                        pred = model.predict(np.column_stack([z, tz]))
                    else:
                        pred = fit_predict(name, alpha, fr, dr, ff, df, y[fit])
                    w = instant_weights([r['market_et'] for r in dr]); m = weighted_metrics(y[dev], pred, w)
                    detail.append(m); accum += m['mean_mae_bp'] * w.sum(); total += w.sum()
                selection[name].append({'alpha': alpha, 'pooled_mae_bp': accum / total, 'folds': detail})
                if name in ('TrainMedian', 'PriceMetadata'):
                    old = next(v for v in reference['selection'][name] if v['alpha'] == alpha)
                    actual = [v for item in detail for v in (item['mean_mae_bp'], *item['mae_by_horizon_bp'].values())] + [accum/total]
                    expected = [v for item in old['folds'] for v in (item['mean_mae_bp'], *item['mae_by_horizon_bp'].values())] + [old['pooled_mae_bp']]
                    if not np.allclose(actual, expected, rtol=0, atol=1e-9):
                        raise ValueError(f'Parity mismatch {name} alpha {alpha}')
    result = {'selection': selection, 'selected_alpha': {name: min(values, key=lambda v: (v['pooled_mae_bp'], -v['alpha']))['alpha'] for name, values in selection.items()}, 'parity_absolute_tolerance_bp': 1e-9, 'runtime_seconds': time.monotonic()-start, 'scope': 'train-only chronological OOF, no validation or test'}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    provenance['protocol_sha256'] = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    (args.out/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('price-cache','qwen-cache','text-dir','protocol','train-reference','out'):
        p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())

if __name__ == '__main__':
    main()
