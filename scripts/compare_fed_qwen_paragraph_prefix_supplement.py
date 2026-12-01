#!/usr/bin/env python3
"""Post-result single-pass First2048 supplement on the same 170 training documents."""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.encode_fed_qwen_chunks import sha
from scripts.fed_reference_training import load_train
from scripts.run_fed_price_text_references import ALPHAS,matrices,subset
from scripts.run_fed_text_information import instant_weights,weighted_metrics
from scripts.compare_fed_qwen_paragraphs import (PINS,UNKNOWN,restrict_folds,align_paragraphs,
    validate_paragraph_audit,verify_cache_event_ids,solve,REFERENCE)

PARAGRAPH_SHA='fb78398992f50e609580c54fdc65b51b9cb0547c60e4705a7e2d75a7a593a7dd'
PARAGRAPH_AUDIT_SHA='b4182be9590dc452d60026e2545a2235eab6f962cbf4b6196037c78580fc7b51'
EXPECTED_FOLDS=((42,42),(84,45),(129,41))
ARM='SinglePassFirst2048'


def aligned_prefix(rows,q):
    ids=q['event_ids'].astype(str);vec=q['first2048_embeddings'];counts=q['doc_token_counts']
    first=q['first2048_token_counts'];framed=q['first2048_model_input_token_counts']
    requested=[r['event_id'] for r in rows]
    if len(ids)!=171 or len(set(ids))!=171 or set(ids)!=set(requested) or vec.shape!=(171,1024):raise ValueError('First2048 membership/shape mismatch')
    if (counts.shape!=(171,) or first.shape!=(171,) or framed.shape!=(171,) or (counts<=0).any()
        or not np.array_equal(first,np.minimum(counts,2048)) or not np.array_equal(framed,first+1)
        or not np.isfinite(vec).all() or not np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-5,rtol=1e-5)):
        raise ValueError('First2048 embedding or token accounting invalid')
    lookup={x:i for i,x in enumerate(ids)};return vec[[lookup[x] for x in requested]].astype(np.float64)


def validate_original_receipts(rows,folds,old_scalers,old_oof,y):
    if tuple((len(f),len(v)) for f,v in folds)!=EXPECTED_FOLDS:raise ValueError('fold sizes changed')
    for number,(fit,dev) in enumerate(folds,1):
        fit_ids=np.asarray([rows[i]['event_id'] for i in fit]);dev_ids=np.asarray([rows[i]['event_id'] for i in dev])
        if not np.array_equal(fit_ids,old_scalers[f'FullParagraph_fold{number}_fit_event_ids']) or not np.array_equal(dev_ids,old_scalers[f'FullParagraph_fold{number}_dev_event_ids']):raise ValueError('original fold IDs changed')
        key=f'FullParagraph_a1_fold{number}'
        if not np.array_equal(dev_ids,old_oof[key+'_event_ids']) or not np.array_equal(y[dev],old_oof[key+'_truth']):raise ValueError('original fold targets/IDs mismatch')
        w=instant_weights([rows[i]['market_et'] for i in dev])
        if not np.array_equal(w,old_oof[key+'_weights']):raise ValueError('original fold weights mismatch')


def fit_supplement(rows,features,y,folds,prefix,old_scalers):
    result=[];private={};scalers={}
    with threadpool_limits(limits=4):
        for alpha in ALPHAS:
            detail=[];numerator=denominator=0.
            for number,(fit,dev) in enumerate(folds,1):
                fr=[rows[i] for i in fit];dr=[rows[i] for i in dev];ff=subset(features,fit);df=subset(features,dev)
                ff['full']=prefix[fit];df['full']=prefix[dev]
                x,z,sc=matrices('PriceMetadataFull',fr,dr,ff,df)
                old=f'FullParagraph_fold{number}'
                for field,observed in [('mean',sc.mean_),('scale',sc.scale_),('variance',sc.var_)]:
                    # Same metadata, availability and price preprocessing; only the final text representation changes.
                    if not np.array_equal(observed[:-1024],old_scalers[old+'_'+field][:-1024]):raise ValueError('common feature scaler changed')
                wf=instant_weights([r['market_et'] for r in fr]);wd=instant_weights([r['market_et'] for r in dr])
                pred,cert=solve(x,z,y[fit],wf,alpha);m=weighted_metrics(y[dev],pred,wd)
                detail.append({'fold':number,'fit_documents':len(fit),'development_documents':len(dev),
                    'development_instants':float(wd.sum()),'mae':m,'solver':cert})
                numerator+=m['mean_mae_bp']*wd.sum();denominator+=wd.sum()
                key=f'{ARM}_a{int(alpha)}_fold{number}';private[key+'_prediction']=pred;private[key+'_truth']=y[dev]
                private[key+'_weights']=wd;private[key+'_event_ids']=np.asarray([r['event_id'] for r in dr]);private[key+'_instants']=np.asarray([r['market_et'] for r in dr])
                key=f'{ARM}_fold{number}';scalers[key+'_mean']=sc.mean_;scalers[key+'_scale']=sc.scale_;scalers[key+'_variance']=sc.var_
                scalers[key+'_fit_event_ids']=np.asarray([r['event_id'] for r in fr]);scalers[key+'_dev_event_ids']=np.asarray([r['event_id'] for r in dr])
            result.append({'alpha':alpha,'pooled_mae_bp':numerator/denominator,'folds':detail})
    selected=min(result,key=lambda row:(row['pooled_mae_bp'],-row['alpha']))['alpha']
    return result,selected,private,scalers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('price-cache','qwen-cache','text-dir','paragraph-cache','original-results','original-private','out','private-out'):p.add_argument('--'+key,type=Path,required=True)
    for key in ('original-metrics-sha256','original-provenance-sha256'):p.add_argument('--'+key,required=True)
    a=p.parse_args()
    if a.out.exists() or a.private_out.exists():raise FileExistsError('output already exists')
    if not all(re.fullmatch('[0-9a-f]{64}',x) for x in (a.original_metrics_sha256,a.original_provenance_sha256)):raise ValueError('original result pins required')
    paths={'price':a.price_cache/'train.npz','qwen':a.qwen_cache/'train.npz','text':a.text_dir/'train.jsonl',
           'paragraph':a.paragraph_cache/'train.npz','paragraph_audit':a.paragraph_cache/'aggregate.json'}
    for key,digest in {**PINS,'paragraph':PARAGRAPH_SHA,'paragraph_audit':PARAGRAPH_AUDIT_SHA}.items():
        if sha(paths[key])!=digest:raise ValueError('pinned input mismatch: '+key)
    if sha(a.original_results/'metrics.json')!=a.original_metrics_sha256 or sha(a.original_results/'provenance.json')!=a.original_provenance_sha256:raise ValueError('original result pin mismatch')
    orig=json.loads((a.original_results/'metrics.json').read_text());provenance=json.loads((a.original_results/'provenance.json').read_text())
    if orig['run_id']!='fed-qwen-paragraph-comparison-v1' or orig['documents']!=170 or orig['oof_unique_documents']!=128 or orig['cohort_id']!='FED-PX6TX-ALL-CAL-REL5-EMB-train-PARA170-v1':raise ValueError('original result identity mismatch')
    expected_inputs={**PINS,'paragraph':PARAGRAPH_SHA,'paragraph_audit':PARAGRAPH_AUDIT_SHA}
    if any(provenance['input_sha256'].get(k)!=v for k,v in expected_inputs.items()):raise ValueError('original result inputs mismatch')
    for name in ('oof.npz','scalers-and-fold-ids.npz'):
        if sha(a.original_private/name)!=provenance['private_sha256'][name]:raise ValueError('original private receipt mismatch')
    pm=json.loads((a.price_cache/'metrics.json').read_text());qm=json.loads((a.qwen_cache/'aggregate.json').read_text());pa=json.loads(paths['paragraph_audit'].read_text())
    manifest_path=ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json';manifest=json.loads(manifest_path.read_text())
    if (pm['cohort_id']!='FED-PX6TX-ALL-CAL-REL5-EMB-v1' or pm['private_file_sha256']['train.npz']!=PINS['price']
        or qm['input_policy']!='model-default-v2' or qm['private_file_sha256']['train.npz']!=PINS['qwen']
        or qm['source_jsonl_sha256']!={'train':PINS['text']} or qm['model_revision']!=manifest['revision']
        or qm['model_source_file_sha256']!=manifest['model_files_sha256']):raise ValueError('original train input audit mismatch')
    validate_paragraph_audit(pa,manifest,sha(manifest_path),PARAGRAPH_SHA,lambda name:sha(ROOT/name))
    with np.load(paths['paragraph'],allow_pickle=False) as z:
        ids=z['event_ids'].copy();full=z['full_paragraph_embeddings'].copy();paragraph_prefix=z['paragraph_prefix2048_embeddings'].copy()
    verify_cache_event_ids(ids,pa.get('event_ids_sha256'))
    rows,features,y,folds,prov=load_train(a,include_embeddings=True)
    _,eligible=align_paragraphs(rows,ids,full,paragraph_prefix);folds=restrict_folds(rows,folds,eligible)
    with np.load(paths['qwen'],allow_pickle=False) as q:prefix=aligned_prefix(rows,q)
    with np.load(a.original_private/'scalers-and-fold-ids.npz',allow_pickle=False) as old_scalers,np.load(a.original_private/'oof.npz',allow_pickle=False) as old_oof:
        validate_original_receipts(rows,folds,old_scalers,old_oof,y)
        result,selected,private,scalers=fit_supplement(rows,features,y,folds,prefix,old_scalers)
    metrics={'run_id':'fed-qwen-paragraph-prefix-supplement-v1','scope':'post-result supplement, original train only',
        'cohort_id':orig['cohort_id'],'documents':170,'oof_unique_documents':128,'arm':ARM,'alphas':result,'selected_alpha':selected,
        'limitation':'Supplement specified after original four-arm results; same folds select and report alpha. Not independent confirmation.'}
    prov.pop('folds');prov.update(supplement_source_sha256=sha(Path(__file__)),original_comparison_source_sha256=sha(ROOT/'scripts/compare_fed_qwen_paragraphs.py'),
        original_solver_sha256=sha(REFERENCE),original_metrics_sha256=a.original_metrics_sha256,original_provenance_sha256=a.original_provenance_sha256,
        paragraph_sha256=PARAGRAPH_SHA,paragraph_audit_sha256=PARAGRAPH_AUDIT_SHA,validation_opened=False,test_opened=False)
    a.private_out.mkdir(parents=True);np.savez_compressed(a.private_out/'oof.npz',**private);np.savez_compressed(a.private_out/'scalers-and-fold-ids.npz',**scalers)
    prov['private_sha256']={f.name:sha(f) for f in a.private_out.iterdir() if f.is_file()}
    a.out.mkdir(parents=True)
    for name,obj in (('metrics.json',metrics),('provenance.json',prov)):(a.out/name).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'selected_alpha':selected,'oof_documents':128}))
if __name__=='__main__':main()
