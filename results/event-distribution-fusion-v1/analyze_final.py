#!/usr/bin/env python3
"""Create aggregate-only public final evidence from the verified private receipt.

Usage: python analyze_final.py --private DIR --out DIR
No individual predictions, labels, dates, private paths, or accounts are exported.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(path.read_text())


def write(path, obj): path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')


def plot(metrics, path):
    names = ['joint-Price', 'joint-Metadata', 'joint-Text', 'detached-Price', 'detached-Metadata', 'detached-Text']
    values = [metrics['metrics'][n]['primary_20_30_mae_bp'] for n in names]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={'width_ratios': [1.45, 1]}, layout='constrained')
    x = np.arange(6)
    bars = ax.bar(x, values, color=['#a7b7c2','#4c86a5','#174f70','#d5c2ab','#c78956','#98521f'])
    ax.set_xticks(x, ['Price','Metadata','Text','Price','Metadata','Text'], rotation=30, ha='right')
    ax.set_ylabel('20/30-minute weighted MAE (bp)'); ax.set_ylim(0, max(values)*1.20)
    ax.set_title('149-document development cohort', loc='left')
    ax.axvline(2.5, color='#a5adb1', lw=.8)
    ax.text(1, max(values)*1.09, 'Joint', ha='center', fontsize=10)
    ax.text(4, max(values)*1.09, 'Detached', ha='center', fontsize=10)
    for bar, value in zip(bars, values): ax.text(bar.get_x()+bar.get_width()/2, value+.22, f'{value:.2f}', ha='center', fontsize=9)
    ax.grid(axis='y', alpha=.22); ax.set_axisbelow(True)
    pairs = ['joint-Text_vs_joint-Metadata', 'detached-Text_vs_detached-Metadata']
    for y, pair in enumerate(pairs):
        for dy, block, color in [(-.1, '5', '#174f70'), (.1, '10', '#c78956')]:
            item = metrics['paired_gain'][pair][block]; lo, hi = item['ci95_bp']; gain = item['gain_bp']
            bx.errorbar(gain, y+dy, xerr=[[gain-lo], [hi-gain]], fmt='o', color=color, capsize=3, label=f'{block}-date blocks' if y==0 else None)
    bx.axvline(0, color='#626b70', lw=.8, ls='--')
    bx.set_yticks([0,1], ['Joint', 'Detached']); bx.invert_yaxis()
    bx.set_xlabel('Text vs metadata gain (bp; positive favors text)')
    bx.set_title('Exploratory 95% intervals', loc='left'); bx.legend(frameon=False, fontsize=9)
    bx.grid(axis='x', alpha=.22); bx.set_axisbelow(True)
    fig.suptitle('Event-token distribution fusion on reused development', fontsize=13)
    fig.savefig(path, dpi=180); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); p=args.private; out=args.out
    audit=read(p/'audit.json'); scored=read(p/'score/metrics.json'); freeze=read(p/'freeze.json')
    pred=read(p/'predictions/frozen-predictions.json'); dev=read(p/'development/audit.json'); complete=read(p/'scoring-complete.json')
    if (audit['status']!='verified' or freeze['status']!='complete' or complete['status']!='complete'
        or sha(p/'freeze.json')!=audit['freeze_sha256'] or sha(p/'development/audit.json')!=audit['development_audit_sha256']
        or sha(p/'score/metrics.json')!=audit['scoring_metrics_sha256'] or sha(p/'score/private-scored-predictions.npz')!=scored['private_prediction_sha256']
        or sha(p/'predictions/predictions.npz')!=pred['predictions_sha256'] or sha(p/'predictions/frozen-predictions.json')!=scored['predictions_receipt_sha256']
        or dev['freeze_sha256']!=audit['freeze_sha256'] or pred['development_labels_opened'] is not False
        or audit['metrics_recomputed']!=scored['metrics'] or audit['contrasts_recomputed']!=scored['paired_gain']):
        raise ValueError('private verification/receipt chain mismatch')
    if (audit['documents'], audit['dates'], audit['instants'])!=(scored['documents'], scored['dates'], scored['release_instants']):
        raise ValueError('population mismatch')
    arms={}
    for name in ('joint-Metadata','joint-Text','detached-Metadata','detached-Text'):
        item=freeze['arms'][name]; check=audit['refits'][name]
        if sha(p/item['checkpoint_path'])!=item['checkpoint_sha256'] or sha(p/item['status_path'])!=item['status_sha256']:
            raise ValueError('refit files changed')
        if (check['passes'],check['updates'])!=(item['selected_passes'],item['optimizer_updates']): raise ValueError('refit mismatch')
        arms[name]={k:item[k] for k in ('selected_passes','optimizer_updates','examples_seen','replay_seen','checkpoint_sha256','foundation_sha256','initial_tensor_sha256','final_tensor_sha256','frozen_base_tensor_sha256')}
    result={'schema':'event-distribution-final-aggregate-v1','status':'completed_exploratory',
            'population':{'documents':audit['documents'],'release_dates':audit['dates'],'release_instants':audit['instants'],
                          'full_training_documents':171,'inner_fit_documents':114,'inner_development_documents':57},
            'primary':'joint-Text_vs_joint-Metadata','metric':'equal-instant weighted mean of 20- and 30-minute median absolute errors in bp',
            'metrics':audit['metrics_recomputed'],'paired_gain':audit['contrasts_recomputed'],'refits':arms,
            'intervals':'2,000 circular date-block percentile bootstrap resamples, block lengths 5 and 10 dates; positive gain favors candidate; no multiple-comparison correction',
            'scope':'Finite four-arm refit and one scoring batch completed on a previously exposed development cohort; no independent confirmation or causal component attribution.'}
    provenance={'schema':'event-distribution-final-provenance-v1','source_commit':complete['source'],
                'source_sha256':pred['source_sha256'],'input_sha256':dev['source_sha256'],
                'train_event_pack_sha256':freeze['event_pack_sha256'],'train_event_audit_sha256':freeze['event_audit_sha256'],
                'dense_manifest_sha256':freeze['dense_manifest_sha256'],'selection_sha256':freeze['selection_sha256'],
                'freeze_sha256':audit['freeze_sha256'],'development_audit_sha256':audit['development_audit_sha256'],
                'development_features_sha256':dev['features_sha256'],'development_labels_sha256':dev['labels_sha256'],
                'frozen_predictions_sha256':pred['predictions_sha256'],'frozen_prediction_receipt_sha256':scored['predictions_receipt_sha256'],
                'scored_private_arrays_sha256':scored['private_prediction_sha256'],'source_metrics_sha256':audit['scoring_metrics_sha256'],
                'refits':arms,'pair_initial_and_base_fingerprints_match':audit['pair_initial_and_base_fingerprints_match'],
                'metadata_scaler_shared':audit['metadata_scaler_shared'],'metadata_scaler_max_absolute_diff':dev['metadata_scaler_max_absolute_diff'],
                'development_labels_opened_during_prediction':pred['development_labels_opened'],
                'runtime':pred['runtime'],'verification':audit['method'],
                'limitations':scored['limitation'],'wandb':'Ten new runs: cloud sync pending; do not treat as uploaded.'}
    out.mkdir(parents=True,exist_ok=True)
    write(out/'final-metrics.json',result);write(out/'provenance.json',provenance);plot(result,out/'final-figure.png')
    print('Verified aggregate metrics, provenance and figure written.')


if __name__=='__main__': main()
