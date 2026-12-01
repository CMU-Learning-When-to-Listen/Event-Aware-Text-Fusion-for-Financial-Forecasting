#!/usr/bin/env python3
"""Fixed DEC five-reader comparison on 170 original-training paragraph documents.

Audit does not materialize return/target arrays; it loads paragraph vectors,
price states and checkpoint, and hashes whole input files. Run stage requires
the exact reviewed audit; no original validation/test or final refit is supported.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
import sklearn
from sklearn.preprocessing import StandardScaler
from scripts import run_fed_joint_reader_pilot as pilot
from scripts.audit_fed_text_semantics import previous_public, EVENT_TYPES
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.run_fed_price_text_references import physical_support
from scripts.run_fed_text_information import instant_weights
from model.forecast_text_adapter import ForecastJointMLP, PriceQueryTextResidual

PARA_SHA='fb78398992f50e609580c54fdc65b51b9cb0547c60e4705a7e2d75a7a593a7dd'
AGG_SHA='b4182be9590dc452d60026e2545a2235eab6f962cbf4b6196037c78580fc7b51'
PRICE_SHA='310c742bf6cc2857d8f45fadb5273644362f5854afe8dd6de875c7bc225ad5dd'
ORIGINAL_QWEN_SHA='a6984387a100fcd5df0f05d94c682875e846eebdc93930216e6fcd451283abc4'
EVENT_SHA='b02d173eebce08db22261a6fc7bcc6704d662df345caa88e292baef4ea5abf0b'
EVENT_AUDIT_SHA='242eddcd479978dd1ac9dcd490c87930e2d4dd5525f4174695f72a0c7c0af5e8'
STATES_SHA='842a20de3d2ed03002a7979016e232f91286684ddd40f7e83f4832015bb9879f'
INITIAL_SHA='d88dd472301fb772dad1da7f4da7f2a1bdb0dcddd629f37249e70b32872f49c2'
OLD_READER_AUDIT='c6d2c906a9bb868ee1291604696bd4e413b58e7162ec32b16dee7b48dee2539e'
TRAIN_SHA='7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760'
UNKNOWN='testimony_quarles20181114a'
ARMS=pilot.ARMS
SOURCES=('scripts/run_fed_paragraph_reader_train.py','scripts/run_fed_joint_reader_pilot.py',
         'model/forecast_text_adapter.py','model/compact_return.py','model/prediction_token_transformer.py',
         'scripts/audit_fed_text_semantics.py','scripts/encode_fed_qwen_chunks.py',
         'scripts/run_fed_price_text_references.py','scripts/run_fed_text_information.py')


def ids_hash(ids):return hashlib.sha256('\n'.join(map(str,ids)).encode()).hexdigest()


def membership(ids,paragraph_ids,fit,dev,unknown=UNKNOWN,expected=(114,56)):
    """Intersect the original audited indices, preserving original price order."""
    ids=np.asarray(ids).astype(str);paragraph_ids=np.asarray(paragraph_ids).astype(str)
    if (len(set(ids))!=len(ids) or len(set(paragraph_ids))!=len(paragraph_ids)
        or set(ids)-set(paragraph_ids)!={unknown} or set(paragraph_ids)-set(ids)):
        raise ValueError('paragraph membership/exclusion mismatch')
    fit=np.asarray(fit,dtype=int);dev=np.asarray(dev,dtype=int)
    if sorted(np.r_[fit,dev].tolist())!=list(range(len(ids))):raise ValueError('old split invalid')
    retain=np.flatnonzero(ids!=unknown);old_to_new=np.full(len(ids),-1,dtype=int);old_to_new[retain]=np.arange(len(retain))
    f=old_to_new[fit];d=old_to_new[dev];f=f[f>=0];d=d[d>=0]
    if (len(f),len(d))!=expected:raise ValueError('unexpected frozen split intersection')
    return retain,f,d


def unpack_paragraphs(z, ordered_ids, expected_full=None):
    """All attention vectors correspond to full paragraphs; no partial prefix vectors."""
    ids=np.asarray(z['event_ids']).astype(str);off=np.asarray(z['doc_offsets']);po=np.asarray(z['paragraph_chunk_offsets'])
    n=len(ids);v=np.asarray(z['chunk_embeddings']); counts=np.asarray(z['chunk_content_token_counts'])
    para=np.asarray(z['paragraph_counts']);doc_counts=np.asarray(z['doc_content_token_counts']);full=np.asarray(z['full_paragraph_embeddings'])
    if (len(set(ids))!=n or set(ids)!=set(ordered_ids) or off.shape!=(n+1,) or off[0]!=0 or np.any(np.diff(off)<=0)
        or para.shape!=(n,) or po.shape!=(int(para.sum())+1,) or po[0]!=0 or np.any(np.diff(po)!=1)
        or po[-1]!=off[-1] or (expected_full is not None and off[-1]!=expected_full)
        or v.ndim!=2 or v.shape[1]!=1024 or len(counts)!=len(v) or off[-1]>len(v)
        or full.shape!=(n,1024) or not np.isfinite(v[:off[-1]]).all() or not np.isfinite(full).all()
        or (counts[:off[-1]]<=0).any() or (counts[:off[-1]]>1024).any()):
        raise ValueError('paragraph cache schema/one-full-chunk-per-paragraph mismatch')
    lookup={k:i for i,k in enumerate(ids)};chunks=[];pooled=[]
    for key in ordered_ids:
        i=lookup[key];start,end=off[i:i+2];w=counts[start:end]
        if end-start!=para[i] or int(w.sum())!=doc_counts[i]:raise ValueError('per-document paragraph accounting')
        mean=np.average(v[start:end].astype(np.float64),axis=0,weights=w);norm=np.linalg.norm(mean)
        if not np.isfinite(norm) or norm<=0:raise ValueError('zero pooled paragraph vector')
        mean=(mean/norm).astype(np.float32)
        if not np.allclose(mean,full[i],rtol=1e-6,atol=1e-6):raise ValueError('cached full paragraph pool mismatch')
        chunks.append(v[start:end].astype(np.float32));pooled.append(mean)
    return chunks,np.stack(pooled)


def donor_changes(all_rows,retained):
    """Recompute nearest eligible predecessors; audit exclusions for both old rules."""
    sub=[all_rows[i] for i in retained];index={r['event_id']:i for i,r in enumerate(sub)}
    result={}
    for name,kinds in [('metadata',None),('all_event_types',tuple(EVENT_TYPES))]:
        old=previous_public(all_rows) if kinds is None else previous_public(all_rows,kinds)
        new=previous_public(sub) if kinds is None else previous_public(sub,kinds)
        changed=[];excluded=[]
        for i,oi in enumerate(retained):
            before=all_rows[old[oi]]['event_id'] if old[oi]>=0 else None
            after=sub[new[i]]['event_id'] if new[i]>=0 else None
            if before!=after:changed.append(sub[i]['event_id'])
            if before is not None and before not in index:excluded.append(sub[i]['event_id'])
        result[name]={'changed_receivers':len(changed),'excluded_original_donor_receivers':len(excluded),
                      'changed_receiver_ids_sha256':ids_hash(changed),'excluded_donor_receiver_ids_sha256':ids_hash(excluded)}
    return result


def prepare(a):
    pins=[(a.paragraph_cache/'train.npz',PARA_SHA),(a.paragraph_cache/'aggregate.json',AGG_SHA),
          (a.price_cache/'train.npz',PRICE_SHA),(a.original_qwen/'train.npz',ORIGINAL_QWEN_SHA),
          (a.event_pack,EVENT_SHA),(a.event_audit,EVENT_AUDIT_SHA),(a.states,STATES_SHA),(a.initial_weights,INITIAL_SHA),
          (a.text_dir/'train.jsonl',TRAIN_SHA)]
    for path,pin in pins:
        if sha(path)!=pin:raise ValueError('input hash mismatch')
    legacy_path=ROOT/'results/fed-dec-reader-train-v1/audit.json'
    if sha(legacy_path)!=OLD_READER_AUDIT:raise ValueError('original reader audit hash mismatch')
    legacy=json.loads(legacy_path.read_text())
    if legacy['settings']!=pilot.SETTINGS or any(sha(ROOT/name)!=digest for name,digest in legacy['source_sha256'].items()):
        raise ValueError('original reader implementation or settings changed')
    agg=json.loads((a.paragraph_cache/'aggregate.json').read_text())
    if (agg.get('documents')!=170 or agg.get('paragraphs')!=5359 or agg.get('full_chunks')!=5359
        or agg.get('prefix_partial_chunks')!=61 or agg.get('excluded_unknown_id')!=UNKNOWN
        or agg.get('train_npz_sha256')!=PARA_SHA or agg.get('source_train_jsonl_sha256')!=TRAIN_SHA
        or agg.get('input_policy')!='model-default-v2' or agg.get('validation_or_test_opened') is not False):
        raise ValueError('paragraph provenance mismatch')
    a.selection_only=True
    state,identity=pilot.load_dec_checkpoint(a)
    if sha(ROOT/'model/prediction_token_transformer.py')!=identity['sources']['model/prediction_token_transformer.py']:
        raise ValueError('backbone code differs from checkpoint')
    price_meta=json.loads((a.price_cache/'metrics.json').read_text())
    if (price_meta.get('clock')!='decision' or price_meta.get('documents')!=171
        or price_meta.get('cohort_id')!='FED-PX6TX-ALL-CAL-REL5-DEC-train-v1'
        or price_meta['private_file_sha256']['train.npz']!=PRICE_SHA
        or price_meta['input_sha256']['train_jsonl']!=TRAIN_SHA):raise ValueError('DEC price audit mismatch')
    event_audit=json.loads(a.event_audit.read_text())
    if event_audit['prepared_npz_sha256']!=EVENT_SHA:raise ValueError('event audit mismatch')
    source={r['event_id']:r for r in load_rows(a.text_dir,'train')}
    with np.load(a.price_cache/'train.npz',allow_pickle=False) as price, np.load(a.event_pack,allow_pickle=False) as old, \
         np.load(a.original_qwen/'train.npz',allow_pickle=False) as oq, np.load(a.paragraph_cache/'train.npz',allow_pickle=False) as pq, \
         np.load(a.states,allow_pickle=False) as cached:
        ids=price['event_ids'].astype(str);pids=pq['event_ids'].astype(str)
        if len(ids)!=171 or set(ids)!=set(source) or not np.array_equal(ids,old['event_ids'].astype(str)):
            raise ValueError('old price/event identity mismatch')
        all_rows=[source[x] for x in ids]
        for field in ('market_et','text_cutoff_utc'):
            if not np.array_equal(pd.to_datetime(price[field],utc=True),pd.to_datetime([r[field] for r in all_rows],utc=True)):
                raise ValueError('event clock mismatch')
        supports=physical_support(price['anchor_times'],price['past_minutes'])
        old_fit,old_dev,old_audit=pilot.chronological_split(all_rows,supports)
        if (not np.array_equal(old_fit,old['fit_indices']) or not np.array_equal(old_dev,old['dev_indices'])
            or old_audit['fit_ids_sha256']!=event_audit['chronology']['fit_ids_sha256']
            or old_audit['dev_ids_sha256']!=event_audit['chronology']['dev_ids_sha256']):raise ValueError('original split mismatch')
        retained,fit,dev=membership(ids,pids,old_fit,old_dev)
        rows=[all_rows[i] for i in retained]; subset_support=[supports[i] for i in retained]
        recomputed_fit,recomputed_dev,subset_audit=pilot.chronological_split(rows,subset_support)
        if not np.array_equal(fit,recomputed_fit) or not np.array_equal(dev,recomputed_dev):raise ValueError('subset changed physical split')
        chunks,pooled=unpack_paragraphs(pq,ids[retained],expected_full=5359)
        lookup={x:i for i,x in enumerate(oq['event_ids'].astype(str))}
        if len(lookup)!=171 or set(lookup)!=set(ids):raise ValueError('old continuous Qwen membership mismatch')
        lengths=np.asarray([oq['doc_token_counts'][lookup[x]] for x in ids[retained]],dtype=np.int64)
        q=np.asarray(cached['queries']);base=np.asarray(cached['base'])
        if q.shape!=(171,6,128) or base.shape!=(171,6) or not np.isfinite(q).all() or not np.isfinite(base).all():raise ValueError('cached states invalid')
        decisions=(pd.DatetimeIndex(price['anchor_times'][retained]).tz_localize('America/New_York')+pd.Timedelta(minutes=5)).tz_convert('UTC')
        ages=np.asarray((decisions-pd.to_datetime([r['text_cutoff_utc'] for r in rows],utc=True)).total_seconds()/60)
        if (ages<0).any():raise ValueError('text unavailable at decision')
        data={'n':len(rows),'rows':rows,'fit':fit,'dev':dev,'chunks':chunks,'pooled':pooled,
              'metadata':pilot.metadata(rows,lengths),'ages':ages,'q':q[retained].copy(),'base':base[retained].copy(),
              'retained_original_indices':retained}
    audit={'run_id':'fed-paragraph-reader-train-v1','status':'prepared','code_commit':a.code_commit,
        'scope':'original training only; original 114/57 split intersected with 170 paragraph documents; no validation/test',
        'cohort_id':'FED-PX6TX-ALL-CAL-REL5-DEC-train-PARA170-v1','documents':170,
        'fit_documents':len(fit),'development_documents':len(dev),'original_chronology':old_audit,'intersection_chronology':subset_audit,
        'excluded_unknown_id':UNKNOWN,'excluded_was_in':'fit' if UNKNOWN in ids[old_fit] else 'development',
        'donor_changes':donor_changes(all_rows,retained),'attention':'5359 full paragraph vectors in source order; 61 prefix partial chunks excluded',
        'pooled':'content-token weighted mean of full paragraph embeddings, then unit normalize',
        'metadata_length':'original continuous-token count, same as previous DEC reader; prior same-kind availability recomputed on retained 170',
        'selected_checkpoint_sha256':pilot.DEC_CHECKPOINT_SHA,'selected_checkpoint_epoch':25,'backbone_fit_end':'2016-01-01','backbone_selection_end':'2018-01-01',
        'source_sha256':{x:sha(ROOT/x) for x in SOURCES},'input_sha256':{'paragraph_cache':PARA_SHA,'paragraph_aggregate':AGG_SHA,
          'price_train':PRICE_SHA,'original_qwen':ORIGINAL_QWEN_SHA,'original_event_pack':EVENT_SHA,'original_event_audit':EVENT_AUDIT_SHA,
          'cached_queries':STATES_SHA,'reader_initial_weights':INITIAL_SHA,'original_reader_audit':OLD_READER_AUDIT,'train_text':TRAIN_SHA,'native_manifest':pilot.DEC_MANIFEST_SHA},
        'settings':pilot.SETTINGS,'arms':list(ARMS),
        'runtime':{'device':'cpu','python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'sklearn':sklearn.__version__,'threads':4},
        'correction_scale_bp':float(np.mean(state['target_scale'])),
        'original_validation_or_test_opened':False,
        'limitations':'170 versus previous 171 reader changes membership; no causal segmentation claim. Builder-normalized paragraphs are not certified original PDF layout/release-time bytes.'}
    return data,state,audit


def fit(a,data,state,audit):
    torch.set_num_threads(4);torch.manual_seed(0)
    with np.load(a.price_cache/'train.npz',allow_pickle=False) as p:
        truth=torch.tensor(p['returns'][data['retained_original_indices']][:,[3,5]],dtype=torch.float32)
    q=torch.tensor(data['q']);base=torch.tensor(data['base']);fit_ids=data['fit'];dev_ids=data['dev']
    def weight(ids):return torch.tensor(instant_weights([data['rows'][i]['market_et'] for i in ids]),dtype=torch.float32)
    scaler=StandardScaler().fit(data['metadata'][fit_ids],sample_weight=weight(fit_ids).numpy())
    templates={'PriceOnly':pilot.PriceResidual(),'MLP':ForecastJointMLP(text_dim=1039),'Attn':PriceQueryTextResidual(text_dim=1039)}
    initial=torch.load(a.initial_weights,map_location='cpu',weights_only=True)
    if set(initial)!=set(templates):raise ValueError('original initial template keys mismatch')
    for name,model in templates.items():model.load_state_dict(initial[name],strict=True)
    torch.save({k:v.state_dict() for k,v in templates.items()},a.out/'private-initial-weights.pt')
    traces={};scale=audit['correction_scale_bp']
    for name in ARMS:
        group=name.split('-')[0];remove=name.endswith('Metadata')
        ft=pilot.design(data,fit_ids,scaler,remove_language=remove);dv=pilot.design(data,dev_ids,scaler,remove_language=remove)
        torch.manual_seed(100)
        _,trace=pilot.fit_head(templates[group],name,(q[fit_ids],base[fit_ids],ft,truth[fit_ids],weight(fit_ids)),
            (q[dev_ids],base[dev_ids],dv,truth[dev_ids],weight(dev_ids)),scale,a.out/(name+'-inner.json'),
            save_selection=True,dev_ids=[data['rows'][i]['event_id'] for i in dev_ids])
        traces[name]=trace
    pilot.write_json(a.out/'selection.json',{'run_id':audit['run_id'],'reviewed_audit_sha256':sha(a.out/'audit.json'),
                    'selected_updates':{k:v['selected_updates'] for k,v in traces.items()},'inner':traces,
                    'scope':'training-only selection; no final refit or validation/test'})


def require_original_torch_runtime():
    if str(torch.__version__).split('+')[0] != '2.8.0':
        raise RuntimeError('formal audit and fitting require PyTorch 2.8.0')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('paragraph-cache','price-cache','original-qwen','event-pack','event-audit','states','initial-weights','text-dir','checkpoint','checkpoint-metrics','dec-manifest','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--code-commit',required=True);p.add_argument('--audit-only',action='store_true');p.add_argument('--reviewed-audit-sha256')
    a=p.parse_args()
    require_original_torch_runtime()
    if a.audit_only:
        if a.reviewed_audit_sha256 is not None:p.error('audit-only does not accept reviewed hash')
        a.out.mkdir(parents=True,exist_ok=False)
    elif not a.reviewed_audit_sha256:p.error('execution requires reviewed audit hash')
    elif (a.out/'selection.json').exists():raise FileExistsError('selection already exists')
    data,state,audit=prepare(a);path=a.out/'audit.json'
    encoded=json.dumps(audit,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if a.audit_only:
        path.write_text(encoded);print(json.dumps({'audit_sha256':sha(path),'fit':len(data['fit']),'dev':len(data['dev']),'donor_changes':audit['donor_changes']}));return
    if not path.exists() or sha(path)!=a.reviewed_audit_sha256 or path.read_text()!=encoded:
        raise ValueError('requires exact reviewed audit')
    # Exclusive marker prevents silent continuation after any interrupted arm.
    with (a.out/'execution-started.json').open('x') as f:json.dump({'reviewed_audit_sha256':a.reviewed_audit_sha256},f)
    fit(a,data,state,audit)

if __name__=='__main__':main()
