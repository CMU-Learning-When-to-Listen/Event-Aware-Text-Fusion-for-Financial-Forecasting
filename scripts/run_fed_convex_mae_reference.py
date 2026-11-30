"""Certified MAE + L2 reference; train-only, never opens validation or test."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
from scipy import sparse
import clarabel

if clarabel.__version__ != "0.9.0":
    raise RuntimeError("Install clarabel==0.9.0 explicitly in an isolated environment")
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Avoid importing heavyweight model/__init__.py for data-only utilities.
if 'model' not in sys.modules:
    model = types.ModuleType('model')
    model.__path__ = [str(ROOT / 'model')]
    sys.modules['model'] = model
from scripts.run_fed_price_text_references import (ALPHAS, matrices, price_features,
    physical_support, subset, fit_predict)
from scripts.run_fed_text_information import (instant_weights, weighted_median,
    weighted_metrics, date_folds, full_embeddings, write_json)
from scripts.fed_reference_training import load_train
from scripts.encode_fed_qwen_chunks import load_rows, sha

NAMES = ('MetadataAvailability', 'PriceMetadata', 'PriceMetadataFull', 'PriceMetadataDelta')
FTOL = 1e-12
MAXITER = 10000
GAP_TOL = 1e-5
FEAS_TOL = 1e-8


def solve_mae(x, y, weights, alpha):
    """Dual QP; fail closed unless the reconstructed primal is certified."""
    x, y, weights = np.asarray(x, float), np.asarray(y, float), np.asarray(weights, float)
    if x.ndim != 2 or y.shape != (len(x),) or weights.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(weights).all() or np.any(weights <= 0) or alpha <= 0:
        raise ValueError('Invalid solver input')
    q = weights / weights.sum()
    lam = alpha / weights.sum()
    gram = x @ x.T / lam
    n = len(y)
    P = sparse.triu(sparse.csc_matrix(gram), format='csc')
    A = sparse.vstack([sparse.csc_matrix(np.ones((1, n))), sparse.eye(n), -sparse.eye(n)], format='csc')
    b = np.concatenate([[0.], q, q])
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 500
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    result = clarabel.DefaultSolver(P, -y, A, b,
        [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(2 * n)], settings).solve()
    a = np.asarray(result.x)
    # Deterministically move the numerical point into the dual feasible set.
    a = a - a.mean()
    a *= min(1., (1. - 1e-14) / np.max(np.abs(a) / q)) if np.any(a) else 1.
    beta = x.T @ a / lam
    intercept = float(weighted_median((y - x @ beta)[:, None], q)[0])
    primal = float(q @ np.abs(y - x @ beta - intercept) + lam / 2 * (beta @ beta))
    dual = float(y @ a - 0.5 * a @ gram @ a)
    gap = primal - dual
    equality = float(abs(a.sum()))
    bounds = float(max(0., np.max(np.abs(a) - q)))
    certificate = {'primal':primal, 'dual':dual, 'gap':float(gap), 'equality_violation':equality,
        'bound_violation':bounds, 'success':str(result.status) == 'Solved', 'message':str(result.status),
        'iterations':int(result.iterations), 'certified':bool(str(result.status) == 'Solved' and -1e-10 <= gap <= GAP_TOL
            and equality <= FEAS_TOL and bounds <= FEAS_TOL)}
    return beta, intercept, certificate



def run(args):
    if sha(Path(__file__)) != args.reviewed_script_sha256:
        raise ValueError('Script hash differs from frozen reviewed version')
    if args.out.exists():
        raise FileExistsError('Output directory already exists')
    args.out.mkdir(parents=True)
    rows, features, y, folds, provenance = load_train(args, include_embeddings=True)
    provenance['clarabel'] = clarabel.__version__
    provenance['source_sha256']['scripts/run_fed_convex_mae_reference.py'] = sha(Path(__file__))
    write_json(args.out / 'audit.json', provenance)
    results = {}
    with threadpool_limits(limits=4):
        for name in NAMES:
            results[name] = {}
            for alpha in ALPHAS:
                entries = []
                for fit, dev in folds:
                    fit_rows, dev_rows = [rows[i] for i in fit], [rows[i] for i in dev]
                    fit_features, dev_features = subset(features, fit), subset(features, dev)
                    weights = instant_weights([r['market_et'] for r in fit_rows])
                    wdev = instant_weights([r['market_et'] for r in dev_rows])
                    x, z, _ = matrices(name, fit_rows, dev_rows, fit_features, dev_features)
                    # One weighted RMS shared across both horizons, calculated only on fit rows.
                    rms = float(np.sqrt(np.average(np.mean(y[fit] ** 2, axis=1), weights=weights)))
                    if not np.isfinite(rms) or rms <= 0:
                        raise ValueError('Invalid fit-only target RMS')
                    predictions, certificates = [], []
                    for horizon in range(2):
                        beta, intercept, cert = solve_mae(x, y[fit, horizon] / rms, weights, alpha)
                        predictions.append((z @ beta + intercept) * rms)
                        certificates.append(cert)
                    ridge = fit_predict(name, alpha, fit_rows, dev_rows, fit_features, dev_features, y[fit])
                    certified = all(c['certified'] for c in certificates)
                    entries.append({'fit_target_global_rms_bp':rms, 'certificates':certificates,
                        'mae_metrics':weighted_metrics(y[dev], np.column_stack(predictions), wdev) if certified else None,
                        'ridge_metrics':weighted_metrics(y[dev], ridge, wdev), 'dev_weight_sum':float(wdev.sum())})
                results[name][str(alpha)] = entries
    selections, pooled = {}, {}
    for name, candidates in results.items():
        selections[name], pooled[name] = {}, {}
        for method in ('mae', 'ridge'):
            eligible = []
            for alpha, entries in candidates.items():
                if all(e[method + '_metrics'] is not None for e in entries):
                    total = sum(e['dev_weight_sum'] for e in entries)
                    score = sum(e[method + '_metrics']['mean_mae_bp'] * e['dev_weight_sum'] for e in entries) / total
                    eligible.append((score, -float(alpha)))
            pooled[name][method] = {str(-a): score for score, a in eligible}
            # A missing MAE candidate invalidates selection rather than silently narrowing the grid.
            selections[name][method] = (-min(eligible)[1] if len(eligible) == len(ALPHAS) else None)
    write_json(args.out / 'train-cv.json', {'results':results, 'selected_alpha':selections,
        'pooled_mae_bp':pooled, 'status':'complete' if all(v['mae'] is not None for v in selections.values()) else 'certificate_failure',
        'validation_opened':False, 'test_opened':False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('price-cache', 'qwen-cache', 'text-dir', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--reviewed-script-sha256', required=True)
    run(parser.parse_args())
