#!/usr/bin/env python3
"""Aggregate a completed DEC train-only selection without exporting private rows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.run_fed_text_information import block_gain, instant_weights, weighted_metrics

ARMS = ('PriceOnly', 'MLP-Metadata', 'MLP-Text', 'Attn-Metadata', 'Attn-Text')
PAIRS = (('MLP-Text', 'MLP-Metadata'), ('Attn-Text', 'Attn-Metadata'),
         ('MLP-Text', 'PriceOnly'), ('Attn-Text', 'PriceOnly'))


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--train-jsonl', type=Path, required=True)
    parser.add_argument('--price-manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New public aggregate directory')
    args = parser.parse_args()
    if args.train_jsonl.name != 'train.jsonl':
        parser.error('--train-jsonl must point to the frozen train.jsonl')
    if args.out.exists():
        raise FileExistsError('Aggregate output directory must be new')
    audit_path = args.run_dir/'audit.json'
    selection_path = args.run_dir/'selection.json'
    audit, selection = read_json(audit_path), read_json(selection_path)
    if (selection['audit_sha256'] != sha(audit_path) or not audit.get('selection_only')
            or audit.get('backbone_clock') != 'decision' or audit.get('input_policy') != 'model-default-v2'
            or audit.get('split_documents') != {'train': 171}
            or set(selection['selected_updates']) != set(ARMS) or set(selection['inner']) != set(ARMS)):
        raise ValueError('Incomplete or mismatched train-only selection audit')
    if sha(args.train_jsonl) != '7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760':
        raise ValueError('Frozen training text bytes changed')
    rows = load_rows(args.train_jsonl.parent, 'train')
    if sha(args.price_manifest) != '5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4':
        raise ValueError('Native price manifest changed')
    manifest = read_json(args.price_manifest)
    by_id = {row['event_id']: row for row in rows}
    if len(by_id) != 171:
        raise ValueError('Frozen training membership mismatch')
    arrays, traces, inputs = {}, {}, {'audit.json': sha(audit_path), 'selection.json': sha(selection_path),
                                     'train.jsonl': sha(args.train_jsonl)}
    reference = None
    for name in ARMS:
        trace_path = args.run_dir/(name+'-inner.json')
        private = args.run_dir/(name+'-inner-private-dev.npz')
        state = args.run_dir/(name+'-inner-private-selected.pt')
        trace = read_json(trace_path)
        if trace != selection['inner'][name]:
            raise ValueError('Selection and trace differ: '+name)
        curve = trace['curve']
        if (not curve or curve[0]['update'] != 0 or
                any(b['update'] <= a['update'] for a, b in zip(curve, curve[1:])) or
                any(not np.isfinite(r['dev_mae_bp']) or not np.isfinite(r['train_mae_bp']) for r in curve)):
            raise ValueError('Missing/nonfinite selection curve: '+name)
        best = min(curve, key=lambda r: r['dev_mae_bp'])
        if (trace['selected_updates'] != best['update'] or
                selection['selected_updates'][name] != best['update'] or
                trace['completed_updates'] != curve[-1]['update']):
            raise ValueError('Selected update is not earliest development minimum: '+name)
        selected_state = torch.load(state, map_location='cpu', weights_only=False)
        if (selected_state['selected_updates'] != best['update'] or
                not all(torch.isfinite(v).all() for v in selected_state['state_dict'].values())):
            raise ValueError('Selected private weights mismatch: '+name)
        with np.load(private, allow_pickle=False) as z:
            d = {k: z[k].copy() for k in ('event_ids', 'predictions', 'truth', 'weights')}
        ids = d['event_ids'].astype(str)
        n = len(ids)
        if (n == 0 or len(set(ids)) != n or any(x not in by_id for x in ids) or
                d['truth'].shape != (n, 2) or d['predictions'].shape != (n, 2) or d['weights'].shape != (n,) or
                not all(np.isfinite(d[k]).all() for k in ('truth', 'predictions', 'weights')) or
                np.any(d['weights'] <= 0)):
            raise ValueError('Invalid private development artifact: '+name)
        instants = np.array([by_id[x]['market_et'] for x in ids])
        weights = instant_weights(instants)
        if not np.allclose(d['weights'], weights, rtol=1e-6, atol=1e-7):
            raise ValueError('Release-instant weights differ: '+name)
        if reference is None:
            reference = d
        elif any(not np.array_equal(d[k], reference[k]) for k in ('event_ids', 'truth', 'weights')):
            raise ValueError('Development rows/order/truth/weights differ: '+name)
        metric = weighted_metrics(d['truth'], d['predictions'], weights)
        if not np.isclose(metric['mean_mae_bp'], best['dev_mae_bp'], rtol=1e-5, atol=1e-4):
            raise ValueError('Recomputed selected score differs: '+name)
        arrays[name] = d
        traces[name] = trace
        for path in (trace_path, private, state):
            inputs[path.name] = sha(path)
    dev_ids_sha = hashlib.sha256('\n'.join(reference['event_ids'].astype(str)).encode()).hexdigest()
    if (dev_ids_sha != audit['chronology']['dev_ids_sha256'] or
            len(set(instants.astype('U10'))) != audit['chronology']['dev_dates'] or
            len(instants) != audit['chronology']['dev_documents']):
        raise ValueError('Development count differs from reviewed audit')
    metrics = {name: weighted_metrics(reference['truth'], arrays[name]['predictions'], weights) for name in ARMS}
    # Standard references are evaluated on exactly the same saved development rows.
    row_indices = {row['event_id']: i for i, row in enumerate(rows)}
    dev_indices = [row_indices[x] for x in reference['event_ids'].astype(str)]
    state_path = args.run_dir/'private-train-states.npz'
    with np.load(state_path, allow_pickle=False) as z:
        base = z['base'].copy()
    if base.shape != (171, 6) or not np.isfinite(base).all():
        raise ValueError('Frozen price predictions invalid')
    baseline_predictions = {
        'FrozenPrice': base[dev_indices][:, [3, 5]],
        'Persistence': np.zeros_like(reference['truth']),
        'DenseTrainMedian': np.broadcast_to(np.asarray(manifest['scales']['median'])[[3, 5]], reference['truth'].shape),
    }
    baseline_metrics = {name: weighted_metrics(reference['truth'], value, weights)
                        for name, value in baseline_predictions.items()}
    inputs['native-price-manifest.json'] = sha(args.price_manifest)
    inputs[state_path.name] = sha(state_path)
    comparisons = {candidate+'_vs_'+baseline: {str(block): block_gain(reference['truth'],
        arrays[baseline]['predictions'], arrays[candidate]['predictions'], instants, block=block)
        for block in (5, 10)} for candidate, baseline in PAIRS}
    for candidate, baseline in PAIRS:
        for item in comparisons[candidate+'_vs_'+baseline].values():
            item['identical_selected_forecasts'] = bool(np.array_equal(arrays[candidate]['predictions'], arrays[baseline]['predictions']))
    for baseline, values in baseline_predictions.items():
        comparisons['PriceOnly_vs_'+baseline] = {str(block): block_gain(reference['truth'],
            values, arrays['PriceOnly']['predictions'], instants, block=block) for block in (5, 10)}
    report = {'run_id': audit['run_id'], 'status': 'completed_train_only_selection',
        'selection_on_same_development_events': True, 'independent_confirmation': False,
        'development_documents': len(instants), 'development_dates': len(set(instants.astype('U10'))),
        'development_instants': len(set(instants)), 'selected_updates': selection['selected_updates'],
        'selected_development_metrics': metrics, 'baselines': baseline_metrics, 'paired_gain': comparisons,
        'gain_definition': 'baseline MAE minus candidate MAE in bp; equal mean of 20/30-minute errors',
        'limitations': ['Development outcomes select stopping and are reused for these descriptive comparisons.',
            'Small event sample, overlapping exposures and correlated releases limit precision; intervals condition on selected fits.',
            'Date-block bootstrap uses 2000 circular draws and is exploratory with no multiplicity correction.',
            'A zero-width interval for identical zero-correction forecasts is algebraic identity, not precision about the information value of text.',
            'Historical project exposure and modern encoder vintage limit inference; no independent confirmation.']}
    provenance = {'run_id': audit['run_id'], 'code_commit': audit['code_commit'],
        'input_policy': audit['input_policy'], 'backbone_clock': audit['backbone_clock'],
        'checkpoint_sha256': audit['checkpoint_sha256'], 'backbone_manifest_sha256': audit['backbone_manifest_sha256'],
        'analysis_script_sha256': sha(Path(__file__)), 'input_sha256': inputs,
        'resampling': {'implementation': 'scripts.run_fed_text_information.block_gain',
                       'date_block_lengths': [5, 10], 'draws': 2000, 'seed': 20261128},
        'private_event_rows_exported': False}
    curves = {name: {'selected_updates': traces[name]['selected_updates'],
                      'curve': traces[name]['curve']} for name in ARMS}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, obj in [('metrics.json', report), ('learning-curves.json', curves), ('provenance.json', provenance)]:
        (args.out/name).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ARMS:
        curve = traces[name]['curve']
        for ax, field in zip(axes, ('train_mae_bp', 'dev_mae_bp')):
            ax.plot([r['update'] for r in curve], [r[field] for r in curve], label=name)
            ax.set_xlabel('Full-batch updates')
            chosen = next(r for r in curve if r['update'] == traces[name]['selected_updates'])
            ax.scatter([chosen['update']], [chosen[field]], s=18, zorder=4)
    axes[0].set_title('Fit dates'); axes[1].set_title('Development dates (used for selection)')
    axes[0].set_ylabel('Weighted 20/30-minute MAE (bp)')
    axes[1].axhline(baseline_metrics['Persistence']['mean_mae_bp'], color='#777777', linestyle=':', label='Persistence')
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(args.out/'learning-curves.png', dpi=160); plt.close(fig)
    print(json.dumps({'status': report['status'], 'arms': len(ARMS), 'output': str(args.out)}))


if __name__ == '__main__':
    main()
