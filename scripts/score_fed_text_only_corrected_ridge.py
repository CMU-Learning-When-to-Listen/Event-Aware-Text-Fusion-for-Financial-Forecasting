#!/usr/bin/env python3
"""Score the two frozen text/metadata references on previously exposed development."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.fed_text_only_corrected_ridge import CAMPAIGN,PINS,ARMS,pin,sha,dump,weights

def interval(values,w,instants,block):
    dates,inv=np.unique(np.asarray(instants).astype(str).astype('U10'),return_inverse=True)
    num=np.bincount(inv,weights=w*values);den=np.bincount(inv,weights=w)
    if len(dates)<block or (den<=0).any():raise ValueError('invalid date blocks')
    rng=np.random.default_rng(20261128);draws=[]
    for _ in range(2000):
        starts=rng.integers(0,len(dates),size=int(np.ceil(len(dates)/block)));idx=((starts[:,None]+np.arange(block))%len(dates)).ravel()[:len(dates)]
        draws.append(num[idx].sum()/den[idx].sum())
    return {'gain_bp':float(num.sum()/den.sum()),'block_dates':block,'draws':2000,'ci95_bp':np.quantile(draws,[.025,.975]).tolist()}

def score(a):
    root=a.frozen.parent.resolve()
    if a.frozen.name!='frozen' or a.out.resolve()!=(root/'score').resolve():raise ValueError('campaign-local paths required')
    pin(a.frozen/'frozen.json',a.frozen_sha256);f=json.loads((a.frozen/'frozen.json').read_text())
    if f.get('schema')!=CAMPAIGN+'-frozen-v1' or f.get('status')!='frozen' or f.get('input_sha256')!=PINS or f.get('validation_labels_opened') is not False:raise ValueError('frozen provenance')
    expected_sources={'scripts/fed_text_only_corrected_ridge.py','scripts/score_fed_text_only_corrected_ridge.py'}
    if set(f['source_sha256'])!=expected_sources:raise ValueError('source set')
    for name,digest in f['source_sha256'].items():pin(ROOT/name,digest)
    for name,key in (('heads.npz','heads_sha256'),('predictions.npz','predictions_sha256'),('selection.json','selection_sha256')):pin(a.frozen/name,f[key])
    selection=json.loads((a.frozen/'selection.json').read_text())
    if selection.get('train_folds_only') is not True or selection.get('validation_labels_opened') is not False or set(selection['selected'])!=set(ARMS):raise ValueError('selection provenance')
    pin(a.reference_receipt,PINS['full_reference_receipt']);reference=json.loads(a.reference_receipt.read_text())
    if reference['freeze_sha256']!=PINS['full_freeze'] or reference['labels_sha256']!=PINS['labels'] or reference['predictions_sha256']!=f['reference_sha256']:raise ValueError('full reference provenance')
    pin(a.reference,f['reference_sha256'])
    with np.load(a.frozen/'predictions.npz',allow_pickle=False) as z:
        if set(z.files)!={'event_ids','release_instants','weights',*ARMS}:raise ValueError('prediction fields')
        d={k:z[k].copy() for k in z.files}
    with np.load(a.reference,allow_pickle=False) as z:
        for k in ('event_ids','release_instants'):
            if not np.array_equal(d[k].astype(str),z[k].astype(str)):raise ValueError('reference identity')
        if not np.array_equal(d['weights'],z['weights']) or d['weights'].dtype!=z['weights'].dtype:raise ValueError('reference weights')
    if d['event_ids'].shape!=(149,) or len(set(d['event_ids'].astype(str)))!=149 or not np.allclose(d['weights'],weights(d['release_instants']),rtol=1e-6,atol=1e-7):raise ValueError('development population')
    for arm in ARMS:
        if d[arm].shape!=(149,2) or not np.isfinite(d[arm]).all():raise ValueError('prediction shape')
    if a.out.exists():raise FileExistsError('score output exists')
    a.out.mkdir(parents=True,exist_ok=False)
    dump(root/'development-scoring-started.json',{'campaign_id':CAMPAIGN,'status':'started','frozen_sha256':a.frozen_sha256})
    # First validation label access occurs only after all freeze checks and guard.
    pin(a.labels,PINS['labels'])
    with np.load(a.labels,allow_pickle=False) as z:ids=z['event_ids'].astype(str);y=z['truth'][:,[3,5]].copy()
    if not np.array_equal(ids,d['event_ids'].astype(str)) or y.shape!=(149,2) or not np.isfinite(y).all():raise ValueError('labels mismatch')
    w=d['weights']; errors={k:np.abs(y-d[k]).mean(axis=1) for k in ARMS};gain=errors[ARMS[0]]-errors[ARMS[1]]
    metrics={k:{'mean_mae_bp':float(np.average(errors[k],weights=w)),'horizon_mae_bp':np.average(np.abs(y-d[k]),axis=0,weights=w).tolist()} for k in ARMS}
    dump(a.out/'metrics.json',{'campaign_id':CAMPAIGN,'status':'completed_repeated_development','documents':149,'dates':len(set(d['release_instants'].astype(str).astype('U10'))),'metrics':metrics,'text_plus_metadata_gain_vs_metadata':{'date_block_5':interval(gain,w,d['release_instants'],5),'date_block_10':interval(gain,w,d['release_instants'],10)},'frozen_sha256':a.frozen_sha256,'limitation':'Full text plus known event metadata; not pure text. Independently trained linear references do not isolate a causal fusion or semantic effect. Repeatedly exposed development; no independent confirmation.'})

def main():
    p=argparse.ArgumentParser()
    for name in ('frozen','reference','reference-receipt','labels','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--frozen-sha256',required=True);score(p.parse_args())
if __name__=='__main__':main()
