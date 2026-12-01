"""Verify and summarize the frozen training-only reader comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

POLICIES = ('raw-content-v1','model-default-v2')
CONTROLS = ('PriceOnly','MLP-Metadata','Attn-Metadata')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--private-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert (a.private_root/'process-exit-code.txt').read_text().strip()=='0'
    a.out.mkdir(parents=True,exist_ok=True)
    selections, audits, result = {}, {}, {}
    for policy in POLICIES:
        folder=a.private_root/policy
        audit=json.loads((folder/'audit.json').read_text())
        s=json.loads((folder/'selection.json').read_text())
        assert audit['selection_only'] and audit['split_documents']=={'train':171}
        assert not audit['original_validation_labels_accessed'] and not audit['market_test_scored']
        assert audit['input_policy']==policy and s['audit_sha256']==sha(folder/'audit.json')
        selections[policy],audits[policy],result[policy]=s,audit,{}
        assert set(s['inner'])==set(audit['arms'])
        for arm,trace in s['inner'].items():
            curve=trace['curve']
            best=min(curve,key=lambda row:row['dev_mae_bp'])
            assert best['update']==s['selected_updates'][arm]==trace['selected_updates']
            assert all(np.isfinite(row[k]) for row in curve for k in ('train_mae_bp','dev_mae_bp'))
            result[policy][arm]={'selected_update':best['update'],
                'completed_updates':trace['completed_updates'],
                'initial_train_mae_bp':curve[0]['train_mae_bp'],
                'final_train_mae_bp':curve[-1]['train_mae_bp'],
                'initial_inner_dev_mae_bp':curve[0]['dev_mae_bp'],
                'best_evaluated_inner_dev_mae_bp':best['dev_mae_bp'],
                'final_inner_dev_mae_bp':curve[-1]['dev_mae_bp']}
        (a.out/(policy+'-selection.json')).write_bytes((folder/'selection.json').read_bytes())
        (a.out/(policy+'-audit.json')).write_bytes((folder/'audit.json').read_bytes())
    for arm in CONTROLS:
        c0=selections[POLICIES[0]]['inner'][arm]['curve']
        c1=selections[POLICIES[1]]['inner'][arm]['curve']
        assert len(c0)==len(c1)
        for x,y in zip(c0,c1):
            assert x['update']==y['update']
            for key in ('train_mae_bp','dev_mae_bp','gradient_norm_preclip'):
                assert (x[key] is None and y[key] is None) or np.isclose(x[key],y[key],atol=1e-6,rtol=0)
    with np.load(a.private_root/POLICIES[0]/'private-train-states.npz',allow_pickle=False) as x:
        with np.load(a.private_root/POLICIES[1]/'private-train-states.npz',allow_pickle=False) as y:
            assert set(x.files)==set(y.files)
            assert all(np.array_equal(x[k],y[k]) for k in x.files)
    output={'arms':result,'verified_equal_controls':list(CONTROLS),
        'price_states_bitwise_equal':True,'original_validation_opened':False,'market_test_opened':False,
        'selection_scope':'Earliest minimum among evaluated original-training-period development checkpoints; no final refit.',
        'chronology':audits[POLICIES[0]]['chronology'],
        'limits':['Inherited price checkpoint; previously exposed development period.',
                  'Checkpoints are evaluated every25 updates; no claim about unmeasured intermediate steps.',
                  'A zero-update selection cannot establish absence of useful text information.']}
    (a.out/'metrics.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'verified_controls':list(CONTROLS),'selected_updates':{p:s['selected_updates'] for p,s in selections.items()}}))


if __name__=='__main__':main()
