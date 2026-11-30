#!/usr/bin/env python3
"""Recompute the frozen synthetic probe from locally supplied cached vectors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error

SENTENCES_SHA = 'c8779dc0e4f6f023b4b89881e96c27dd13b828ed3ace1d07923770b5e1d60e2a'
LEGACY_SHA = '8a637eb25571d404a0c086719b33e28ee1aa496a7bd53572005a43cca307d1ac'
DEFAULT_SHA = '17728fcff8a501b2545ba1c1b8da878098a6856dfcd64713206bd9c8eeed1b00'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-vectors', type=Path, required=True)
    p.add_argument('--default-vectors', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='New output JSON file')
    a = p.parse_args()
    sentence_path = Path(__file__).resolve().parents[1] / 'results/qwen-input-policy-probe-v1/sentences.json'
    for path, expected in ((sentence_path, SENTENCES_SHA), (a.legacy_vectors, LEGACY_SHA), (a.default_vectors, DEFAULT_SHA)):
        if digest(path) != expected:
            raise ValueError('Input hash mismatch: ' + str(path))
    rows = json.loads(sentence_path.read_text())
    vectors = []
    for path in (a.legacy_vectors, a.default_vectors):
        with np.load(path, allow_pickle=False) as data:
            v = data['vectors']
        if v.shape != (24, 1024) or not np.isfinite(v).all():
            raise ValueError('Expected finite (24, 1024) vectors')
        vectors.append(v)
    y = np.array([int(r['direction'] == 'up') for r in rows])
    magnitude = np.array([r['magnitude_bp'] for r in rows])
    template = np.array([r['template'] for r in rows])
    fit = np.isin(template, ['A', 'B'])
    def scores(v):
        x = v * 32
        classifier = RidgeClassifier(alpha=1).fit(x[fit], y[fit])
        regressor = Ridge(alpha=1).fit(x[fit], magnitude[fit])
        return {name: {'n': int(mask.sum()),
                       'direction_accuracy': float(accuracy_score(y[mask], classifier.predict(x[mask]))),
                       'direction_constant_baseline_accuracy': 0.5,
                       'magnitude_mae_bp': float(mean_absolute_error(magnitude[mask], regressor.predict(x[mask]))),
                       'magnitude_constant_50_mae_bp': float(mean_absolute_error(magnitude[mask], np.full(mask.sum(), 50)))}
                for name, mask in [('fit', fit), ('C', template == 'C'), ('D', template == 'D')]}
    def distances(v):
        pairs = {'direction_pairs': [], 'magnitude_pairs': []}
        for i, arow in enumerate(rows):
            for j in range(i + 1, len(rows)):
                b = rows[j]
                if arow['template'] != b['template']:
                    continue
                if arow['magnitude_bp'] == b['magnitude_bp'] and arow['direction'] != b['direction']:
                    key = 'direction_pairs'
                elif arow['direction'] == b['direction'] and arow['magnitude_bp'] != b['magnitude_bp']:
                    key = 'magnitude_pairs'
                else:
                    continue
                pairs[key].append((float(np.linalg.norm(v[i] - v[j])), float(1 - np.dot(v[i], v[j]))))
        return {k: {'count': len(p), 'mean_euclidean': float(np.mean([x[0] for x in p])),
                    'mean_cosine_distance': float(np.mean([x[1] for x in p]))} for k, p in pairs.items()}
    old, new = vectors
    delta = np.linalg.norm(new - old, axis=1)
    cos = 1 - np.sum(new * old, axis=1)
    result = {'legacy': scores(old), 'special_tokens': scores(new),
              'legacy_distance_summary': distances(old), 'special_distance_summary': distances(new),
              'paired_vector_change': {'count': 24, 'mean_euclidean': float(delta.mean()),
                  'min_euclidean': float(delta.min()), 'max_euclidean': float(delta.max()),
                  'mean_cosine_distance': float(cos.mean())}}
    with a.out.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')


if __name__ == '__main__':
    main()
