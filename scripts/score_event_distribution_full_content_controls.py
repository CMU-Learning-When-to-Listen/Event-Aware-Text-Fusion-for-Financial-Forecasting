#!/usr/bin/env python3
"""Score pre-frozen E04 predictions once; never modify another campaign marker."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from scripts.event_distribution_full_content_controls import (CAMPAIGN,FEATURES,AUDIT,OLD_FREEZE,FREEZE,MANIFEST,REF_RECEIPT,LABELS,pin,sha,dump)


def interval(values,weights,instants,block,draws=2000):
    dates,inverse=np.unique(np.asarray(instants).astype(str).astype('U10'),return_inverse=True)
    num=np.bincount(inverse,weights=weights*values); den=np.bincount(inverse,weights=weights)
    if len(dates)<block or (den<=0).any(): raise ValueError('invalid date blocks')
    rng=np.random.default_rng(20261128); means=[]
    for _ in range(draws):
        starts=rng.integers(0,len(dates),size=int(np.ceil(len(dates)/block)))
        ids=((starts[:,None]+np.arange(block))%len(dates)).ravel()[:len(dates)]
        means.append(num[ids].sum()/den[ids].sum())
    return {'gain_bp':float(num.sum()/den.sum()),'block_dates':block,'draws':draws,'ci95_bp':np.quantile(means,[.025,.975]).tolist()}


def run(a):
    root=a.mapping.parent.resolve()
    if (a.mapping.name!='mapping.json' or a.out.resolve()!=(root/'score').resolve()
            or a.receipt.resolve()!=(root/'predictions/frozen-predictions.json').resolve()
            or a.predictions.resolve()!=(root/'predictions/predictions.npz').resolve()): raise ValueError('campaign-local paths required')
    pin(a.freeze,FREEZE);pin(a.manifest,MANIFEST);pin(a.reference_receipt,REF_RECEIPT);pin(a.mapping,a.mapping_sha256);pin(a.receipt,a.receipt_sha256)
    r=json.loads(a.receipt.read_text()); mapping=json.loads(a.mapping.read_text()); ref=json.loads(a.reference_receipt.read_text())
    expected={'schema':CAMPAIGN+'-predictions-v1','status':'frozen','campaign_id':CAMPAIGN,'freeze_sha256':FREEZE,'manifest_sha256':MANIFEST,'features_sha256':FEATURES,'audit_sha256':AUDIT,'old_freeze_sha256':OLD_FREEZE,'reference_receipt_sha256':REF_RECEIPT,'mapping_sha256':a.mapping_sha256,'labels_sha256':LABELS,'development_labels_opened':False,'real_replay_exact':True,'metadata_invariant_exact':True,'conditions':['real','semantic-zero','past-only-donor']}
    if any(r.get(k)!=v for k,v in expected.items()): raise ValueError('frozen receipt mismatch')
    if mapping.get('schema')!=CAMPAIGN+'-mapping-v1' or mapping.get('feature_sha256')!=FEATURES or mapping.get('matched_count')!=142: raise ValueError('mapping provenance')
    source_names={'scripts/event_distribution_full_content_controls.py','scripts/score_event_distribution_full_content_controls.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py','scripts/prepare_event_distribution_inputs.py','scripts/run_event_distribution_adaptation.py','scripts/score_event_distribution_full_refit.py'}
    if set(r['inference_source_sha256'])!=source_names or r['tensor_sha256']!={k:ref['model_tensor_sha256'][k] for k in ('joint-Text','joint-Metadata')}: raise ValueError('inference provenance')
    for name,digest in r['inference_source_sha256'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT): raise ValueError('source path')
        pin(path,digest)
    pin(a.reference,ref['predictions_sha256']);pin(a.predictions,r['predictions_sha256'])
    with np.load(a.reference,allow_pickle=False) as z: reference={k:z[k].copy() for k in ('event_ids','release_instants','weights','joint-Text','joint-Text_quantiles','joint-Metadata','joint-Metadata_quantiles')}
    with np.load(a.predictions,allow_pickle=False) as z: d={k:z[k].copy() for k in z.files}
    expected_keys={'event_ids','release_instants','weights','matched'}|{f'{arm}_{c}{suffix}' for arm in ('joint-Text','joint-Metadata') for c in ('real','semantic-zero','past-only-donor') for suffix in ('','_quantiles')}
    if set(d)!=expected_keys: raise ValueError('prediction fields')
    for k in ('event_ids','release_instants','weights'):
        if not np.array_equal(d[k],reference[k]):raise ValueError('reference population')
    matched=np.asarray(mapping['donor_indices'])>=0
    if matched.shape!=(149,) or matched.sum()!=142 or not np.array_equal(d['matched'],matched) or mapping['target_event_ids']!=d['event_ids'].astype(str).tolist(): raise ValueError('matched population')
    for suffix in ('','_quantiles'):
        if not np.array_equal(d['joint-Text_past-only-donor'+suffix][~matched],d['joint-Text_real'+suffix][~matched]): raise ValueError('unmatched donor outputs changed')
    for arm in ('joint-Text','joint-Metadata'):
        for cond in ('real','semantic-zero','past-only-donor'):
            p=d[arm+'_'+cond];q=d[arm+'_'+cond+'_quantiles']
            if p.shape!=(149,6) or q.shape!=(149,6,3) or not np.isfinite(q).all() or not np.array_equal(p,q[:,:,1]) or (np.diff(q,axis=-1)<0).any(): raise ValueError('invalid prediction')
            if cond=='real' and (not np.array_equal(p,reference[arm]) or not np.array_equal(q,reference[arm+'_quantiles'])):raise ValueError('reference replay mismatch')
            if arm=='joint-Metadata' and (not np.array_equal(p,reference[arm]) or not np.array_equal(q,reference[arm+'_quantiles'])):raise ValueError('metadata invariance')
    w=d['weights']; instants=d['release_instants']; _,inv,counts=np.unique(instants.astype(str),return_inverse=True,return_counts=True)
    if not np.isfinite(w).all() or not np.allclose(w,1/counts[inv],rtol=1e-6,atol=1e-7): raise ValueError('release weights')
    # Exclusive campaign-local guard exists before the first labels file access.
    if a.out.exists():raise FileExistsError('output exists')
    a.out.mkdir(parents=True,exist_ok=False)
    guard=root/'development-scoring-started.json'
    dump(guard,{'campaign_id':CAMPAIGN,'status':'started','prediction_receipt_sha256':a.receipt_sha256,'mapping_sha256':a.mapping_sha256})
    pin(a.labels,LABELS)
    with np.load(a.labels,allow_pickle=False) as z: ids=z['event_ids'].astype(str); y=z['truth'].copy()
    if not np.array_equal(ids,d['event_ids'].astype(str)) or y.shape!=(149,6) or not np.isfinite(y).all():raise ValueError('label identity')
    results={}
    for condition,keep in (('semantic-zero',np.ones(149,dtype=bool)),('past-only-donor',matched)):
        real=np.abs(y[keep][:,[3,5]]-d['joint-Text_real'][keep][:,[3,5]]).mean(axis=1)
        changed=np.abs(y[keep][:,[3,5]]-d['joint-Text_'+condition][keep][:,[3,5]]).mean(axis=1)
        gain=changed-real; ww=w[keep].astype(float); tt=instants[keep]
        results[condition]={'documents':int(keep.sum()),'dates':len(set(tt.astype(str).astype('U10'))),'real_weighted_mae_bp':float(np.average(real,weights=ww)),'intervention_weighted_mae_bp':float(np.average(changed,weights=ww)),'positive_gain_means_real_better':True,'date_block_5':interval(gain,ww,tt,5),'date_block_10':interval(gain,ww,tt,10)}
    dump(a.out/'metrics.json',{'schema':CAMPAIGN+'-metrics-v1','status':'completed_repeated_development','contrasts':results,'prediction_receipt_sha256':a.receipt_sha256,'mapping_sha256':a.mapping_sha256,'limitations':'Repeatedly exposed development outcomes; donor availability and historical text versions not independently certified; sensitivity is not confirmation or causal text value. No multiplicity adjustment.'})


def main():
    p=argparse.ArgumentParser()
    for name in ('freeze','manifest','reference','reference-receipt','mapping','receipt','predictions','labels','out'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('mapping-sha256','receipt-sha256'):p.add_argument('--'+name,required=True)
    run(p.parse_args())
if __name__=='__main__': main()
