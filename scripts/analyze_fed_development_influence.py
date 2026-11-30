#!/usr/bin/env python3
"""Frozen, saved-prediction-only development influence diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ARMS = ('PriceMetadata', 'PriceMetadataFull', 'PriceMetadataDelta')
TYPES = ('speech', 'board', 'stmt', 'min', 'testimony', 'unknown')

def weighted_mae(truth, prediction, weights):
    return float(np.average(np.abs(truth - prediction).mean(axis=1), weights=weights))

def leave_one_date_out(gain, weights, dates):
    """Remove whole dates and renormalize the original document weights."""
    return {d: float(np.average(gain[dates != d], weights=weights[dates != d]))
            for d in np.unique(dates)}

def analyze(z):
    y = z['truth']; w = z['weights']; times = z['market_et'].astype(str)
    ids = z['event_ids'].astype(str); dates = np.array([s[:10] for s in times])
    assert y.shape == (149, 2) and len(ids) == len(w) == len(times) == 149
    _, inv, counts = np.unique(times, return_inverse=True, return_counts=True)
    assert np.array_equal(w, 1. / counts[inv]) and np.isfinite(y).all()
    for arm in ARMS:
        assert z[arm].shape == y.shape and np.isfinite(z[arm]).all()
    errors = {a: np.abs(y-z[a]).mean(axis=1) for a in ARMS}
    def group(mask):
        n = int(mask.sum())
        if not n:
            return {'documents': 0, 'dates': 0, 'mae_bp': None, 'paired_gain_bp': None}
        maes = {a: weighted_mae(y[mask], z[a][mask], w[mask]) for a in ARMS}
        return {'documents': n, 'dates': int(len(np.unique(dates[mask]))), 'mae_bp': maes,
                'paired_gain_bp': {a: maes['PriceMetadata']-maes[a] for a in ARMS[1:]}}
    total = group(np.ones(len(y), dtype=bool))
    for a, value in zip(ARMS, (18.338819,18.457273,18.266538)):
        assert f"{total['mae_bp'][a]:.6f}" == f'{value:.6f}'
    prefixes = np.array([s.split('_', 1)[0] for s in ids]); kinds = np.array([s if s in TYPES[:-1] else 'unknown' for s in prefixes])
    years = np.array([s[:4] for s in times])
    groups = {'year': {year: group(years == year) for year in np.unique(years)},
              'event_type': {kind: group(kinds == kind) for kind in TYPES}}
    diagnostics = {}; private = {}
    for arm in ARMS[1:]:
        gain = errors['PriceMetadata'] - errors[arm]
        loo = leave_one_date_out(gain, w, dates)
        contribution = {d: float(np.sum(w[dates == d]*gain[dates == d])/w.sum()) for d in np.unique(dates)}
        absolute = np.sort(np.abs(list(contribution.values())))[::-1]; denom = absolute.sum()
        vals = np.array(list(loo.values()))
        diagnostics[arm] = {'leave_one_date_out_gain_bp': {'min': float(vals.min()), 'max': float(vals.max()),
                            'positive': int((vals>0).sum()), 'negative': int((vals<0).sum()), 'zero': int((vals==0).sum())},
                            'absolute_date_contribution_concentration': {str(k): float(absolute[:k].sum()/denom) if denom else None for k in (1,5,10)}}
        private[arm] = {'leave_one_date_out_gain_bp': loo, 'date_contribution_bp': contribution}
    return {'global': total, 'groups': groups, 'influence': diagnostics}, private

def main():
    p = argparse.ArgumentParser(); p.add_argument('--input', type=Path, required=True); p.add_argument('--output', type=Path, required=True); p.add_argument('--private', type=Path, required=True); args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as z: result, private = analyze(z)
    args.output.mkdir(parents=True, exist_ok=True); args.private.mkdir(parents=True, exist_ok=True)
    (args.output/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    (args.private/'date-diagnostics.json').write_text(json.dumps(private, indent=2)+'\n')
    provenance = {'source_result': 'fed-price-text-references-v1', 'prediction_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(), 'protocol_sha256': hashlib.sha256((args.private/'protocol.md').read_bytes()).hexdigest(), 'weight': 'inverse document count per market_et instant, retained and normalized within each subset', 'scope': 'saved validation predictions only; no training, tuning, test, raw prices or text'}
    (args.output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7,3.2))
    for i, arm in enumerate(ARMS[1:]):
        x=result['influence'][arm]['leave_one_date_out_gain_bp']; ax.plot([x['min'],x['max']],[i,i], lw=5); ax.scatter(result['global']['paired_gain_bp'][arm],i,c='black',zorder=3)
    ax.axvline(0,color='gray',lw=1); ax.set_yticks([0,1],['Full text','Delta text']); ax.set_xlabel('Paired gain vs Price + Metadata (bp; positive favors text)'); ax.set_title('Whole-date deletion range; dot = all dates'); fig.tight_layout(); fig.savefig(args.output/'figure.png',dpi=160); plt.close(fig)
if __name__ == '__main__': main()
