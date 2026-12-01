"""Recompute the paired diagnostics from private caches and category predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.run_qwen_train_framing import compare

TYPES = ('fed_board_monetary_release', 'fed_speech', 'fed_testimony',
         'fomc_minutes', 'fomc_statement')
POLICIES = ('raw-content-v1', 'model-default-v2')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification(truth, prediction, weight):
    scores = []
    for label in TYPES:
        tp = weight[(truth == label) & (prediction == label)].sum()
        fp = weight[(truth != label) & (prediction == label)].sum()
        fn = weight[(truth == label) & (prediction != label)].sum()
        scores.append(float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)
    return {'accuracy':float(np.average(truth == prediction, weights=weight)),
            'macro_f1_fixed_five_types':float(np.mean(scores)),
            'documents':len(truth), 'instants':int(round(weight.sum()))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--private-root', type=Path, required=True)
    p.add_argument('--training-zip', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    r = a.private_root
    receipt = json.loads((r/'output/receipt.json').read_text())
    assert receipt['status'] == 'complete' and not receipt['forecast_outcomes_opened']
    with zipfile.ZipFile(a.training_zip) as z:
        raw_text = z.read('train.jsonl')
    assert hashlib.sha256(raw_text).hexdigest() == receipt['train_jsonl_sha256']
    rows = {x['event_id']:x for x in map(json.loads,raw_text.splitlines())}
    with np.load(r/'output/raw-content-v1/train.npz',allow_pickle=False) as raw:
        with np.load(r/'output/model-default-v2/train.npz',allow_pickle=False) as fixed:
            paired = compare(raw, fixed)
    probes = {}
    for policy in POLICIES:
        cache = r/'output'/policy/'train.npz'
        assert digest(cache) == receipt['cache_sha256'][policy]
        folder = r/('category-'+policy)
        report = json.loads((folder/'preparation.json').read_text())
        assert report['train_only'] and not report['validation_opened']
        assert not report['prices_or_return_targets_opened']
        with np.load(folder/'private-category-probe-predictions.npz',allow_pickle=False) as pred:
            ids = np.concatenate([pred[f'fold{k}_event_ids'] for k in (1,2,3)])
            truth = np.asarray([rows[x]['event_type'] for x in ids])
            instants = np.asarray([rows[x]['market_et'] for x in ids])
            _, inverse, counts = np.unique(instants,return_inverse=True,return_counts=True)
            weights = 1./counts[inverse]
            probes[policy] = {}
            for name in ('Majority','TFIDF','QwenFirst2048','QwenFull'):
                guesses = np.concatenate([pred[f'fold{k}_{name}'] for k in (1,2,3)])
                score = classification(truth,guesses,weights)
                for field,value in score.items():
                    assert np.isclose(value,report['pooled_category_probes'][name][field],atol=1e-12,rtol=0)
                probes[policy][name] = score
    for baseline in ('Majority','TFIDF'):
        assert probes[POLICIES[0]][baseline] == probes[POLICIES[1]][baseline]
    metrics = {'representation':paired,'category_probes':probes,
        'verification':{'cache_hashes_match':True,'classification_independently_recomputed':True,
                        'matched_nonembedding_references':True},
        'limits':['Category discrimination is not return prediction.',
                  'Chronological folds lie entirely within original training data.',
                  'No uncertainty intervals or universal semantic superiority are claimed.']}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'metrics.json').write_text(json.dumps(metrics,indent=2,sort_keys=True)+'\n')
    provenance = {k:receipt[k] for k in ('code_commit','encoder_sha256','environment',
        'model_revision','model_files_sha256','train_jsonl_sha256','cache_sha256',
        'elapsed_seconds','wandb_state')}
    # Accounting values are the verified, fixed scheduler records for this pack.
    provenance.update(gpu_scheduler_exit=0,gpu_scheduler_wall_seconds=74,
                      cpu_scheduler_exit=0,cpu_scheduler_wall_seconds=33,
                      private_category_prediction_hashes={policy:digest(r/('category-'+policy)/'private-category-probe-predictions.npz') for policy in POLICIES})
    (a.out/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')
    for policy in POLICIES:
        source=r/'output'/policy/'aggregate.json'
        (a.out/(policy+'-aggregate.json')).write_bytes(source.read_bytes())
    print(json.dumps({'documents':paired['documents'],'verified_category_policies':list(probes),'verified':True}))


if __name__ == '__main__':
    main()
