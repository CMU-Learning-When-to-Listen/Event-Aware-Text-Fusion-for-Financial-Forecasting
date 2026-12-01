#!/usr/bin/env python3
"""Freeze outcome-free mappings and predictions for the fixed E04 sensitivity."""
from __future__ import annotations
import argparse, hashlib, json, time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

CAMPAIGN='event-distribution-full-content-controls-v1'
FEATURES='bc526969ad69cf2f0df011599344e36f7fa3ab380efb5cfe08e07901c553ad49'
AUDIT='265954387569a13a9819f501ba94f74476eefeb064c9547ed7f5d89f5287a915'
OLD_FREEZE='25f1e7c6da1bc8672afae5c128636de89faeee878a36a1f6279c989bc70a8fe2'
FREEZE='36d0e5c7a24404d984caba813565fe5c81713f9646bf72174ef9b0828d65cf39'
MANIFEST='e4a7467c073062107af1b18f5222b2768f302eba0c5c139d7f981d907840a4dc'
REF_RECEIPT='481b9ace48f221141d89c8feff9d7a73f329cf8d782def19c58421b2c2eb03d1'
LABELS='18279c1f4a5ba88ab0849e371abaf39d9482ac7bff08cb299c9fbb1e949205c1'
TEXT_HASHES=('7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760','b2e52208741d3b1a4f32d55e5cd06292b275eaa92028b81b1d4aff8abd0495be')
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def pin(path,digest):
    if sha(path)!=digest: raise ValueError('hash mismatch: '+str(path))

def dump(path,obj):
    with Path(path).open('x') as f: json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')

def timestamp(s):
    t=datetime.fromisoformat(str(s).replace('Z','+00:00'))
    if t.tzinfo is None or t.utcoffset() is None: raise ValueError('naive time')
    return t

def eligible(target, donor, target_count, donor_count):
    """Check all constraints explicitly; equal or future availability is forbidden."""
    a,b=timestamp(target['market_et']),timestamp(donor['market_et'])
    ac,bc=timestamp(target['text_cutoff_utc']),timestamp(donor['text_cutoff_utc'])
    return (target['event_id']!=donor['event_id'] and target['event_type']==donor['event_type']
            and target_count==donor_count and target_count>0 and b<a and bc<ac
            and b+timedelta(minutes=5)<ac)

def select_donors(rows,offsets,indices):
    ids=[r['event_id'] for r in rows]
    if len(set(ids))!=len(ids): raise ValueError('duplicate IDs')
    counts=np.diff(offsets); result=[]
    for i in indices:
        choices=[j for j in range(len(rows)) if eligible(rows[i],rows[j],counts[i],counts[j])]
        j=max(choices,key=lambda x:(timestamp(rows[x]['market_et']),ids[x])) if choices else -1
        result.append(int(j))
    return np.asarray(result,dtype=np.int64)

def load_features(path):
    pin(path,FEATURES)
    with np.load(path,allow_pickle=False) as z:
        if any(s in k.lower() for k in z.files for s in ('label','target','truth')): raise ValueError('outcomes in feature pack')
        d={k:z[k].copy() for k in z.files}
    if d['history'].shape!=(320,4,35) or d['metadata'].shape!=(320,15) or not np.array_equal(d['eval_indices'],np.arange(171,320)): raise ValueError('feature population')
    if d['doc_offsets'].shape!=(321,) or d['doc_offsets'][0]!=0 or d['doc_offsets'][-1]!=len(d['chunk_embeddings']) or np.any(np.diff(d['doc_offsets'])<=0): raise ValueError('chunk layout')
    return d

def read_rows(paths,ids):
    rows={}
    for p,h in zip(paths,TEXT_HASHES):
        pin(p,h)
        with Path(p).open() as f:
            for line in f:
                r=json.loads(line); key=r['event_id']
                if key in rows: raise ValueError('duplicate source ID')
                rows[key]={k:r[k] for k in ('event_id','event_type','market_et','text_cutoff_utc')}
    if not set(map(str,ids)).issubset(rows): raise ValueError('source membership')
    return [rows[str(i)] for i in ids]

def make_mapping(features,train,val,out):
    d=load_features(features); rows=read_rows((train,val),d['event_ids']); ix=d['eval_indices']; donors=select_donors(rows,d['doc_offsets'],ix)
    if any(timestamp(row['market_et']) != timestamp(value) for row,value in zip(rows,d['release_instants'])): raise ValueError('release identity mismatch')
    if np.count_nonzero(donors>=0)!=142: raise ValueError('unexpected matching population')
    mapping={'schema':CAMPAIGN+'-mapping-v1','feature_sha256':FEATURES,'text_sha256':list(TEXT_HASHES),
             'rule':'same event type and chunk count; release, cutoff and release+5 strictly earlier; most recent market time then lexicographically greatest event ID',
             'target_indices':ix.tolist(),'donor_indices':donors.tolist(),'target_event_ids':[rows[i]['event_id'] for i in ix],
             'donor_event_ids':[rows[j]['event_id'] if j>=0 else None for j in donors], 'matched_count':142,'unmatched_count':7}
    dump(out,mapping)

def intervene(current,cmask,past,pmask,bank,offsets,donors,condition):
    """Return copies; preserve masks, slot count and past values except all-zero."""
    if condition not in ('real','semantic-zero','past-only-donor'): raise ValueError('condition')
    c=current.copy(); p=past.copy()
    if condition=='semantic-zero': c[~cmask]=0; p[~pmask]=0
    if condition=='past-only-donor':
        for row,j in enumerate(donors):
            if j<0: continue
            values=bank[offsets[j]:offsets[j+1]]; pos=np.flatnonzero(~cmask[row])
            if len(values)!=len(pos): raise ValueError('donor chunk count mismatch')
            c[row,pos]=values
    return c,p

def verify_sources(fr,ref,training_root):
    # Training source is checked against its own preserved snapshot; inference
    # dependencies are recorded separately. Only the forward implementations
    # and chunk builder must be byte-identical to the frozen prediction source.
    for name,digest in fr['source_sha256'].items(): pin(training_root/name,digest)
    for name,digest in ref['source_sha256'].items(): pin(training_root/name,digest)
    for name in ('model/event_distribution_fusion.py','model/prediction_token_transformer.py','scripts/score_event_distribution_full_refit.py'):
        pin(ROOT/name,ref['source_sha256'][name])
    name='scripts/prepare_event_distribution_inputs.py'
    pin(ROOT/name,fr['source_sha256'][name])

def safe_file(root,rel):
    p=(root/rel).resolve()
    if Path(rel).is_absolute() or not p.is_relative_to(root.resolve()): raise ValueError('unsafe freeze path')
    return p

def predict(a):
    import sys
    sys.path.insert(0,str(ROOT))
    import torch
    from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
    from scripts.prepare_event_distribution_inputs import build_chunk_batch
    from scripts.run_event_distribution_adaptation import tensor_state_digest
    from scripts.score_event_distribution_full_refit import remap_metadata
    if a.out.resolve() != (a.mapping.parent/'predictions').resolve() or a.mapping.name!='mapping.json': raise ValueError('campaign-local paths required')
    for p,h in ((a.freeze,FREEZE),(a.manifest,MANIFEST),(a.audit,AUDIT),(a.old_freeze,OLD_FREEZE),(a.ref_receipt,REF_RECEIPT)): pin(p,h)
    fr=json.loads(a.freeze.read_text()); ref=json.loads(a.ref_receipt.read_text()); old=json.loads(a.old_freeze.read_text()); audit=json.loads(a.audit.read_text()); manifest=json.loads(a.manifest.read_text())
    if fr['status']!='complete' or fr['source_commit']!='3ae791ecd04111178b5229d1cff8f4a17f0ad6a4' or fr['cache_manifest_sha256']!=MANIFEST or fr['scales']!=manifest['scales'] or fr['metadata_scaler']!=manifest['event']['scaler'] or audit['features_sha256']!=FEATURES or audit['labels_sha256']!=LABELS or audit['freeze_sha256']!=OLD_FREEZE: raise ValueError('freeze provenance')
    if ref['status']!='frozen' or ref['freeze_sha256']!=FREEZE or ref['old_features_sha256']!=FEATURES or ref['old_audit_sha256']!=AUDIT or ref['old_freeze_sha256']!=OLD_FREEZE or ref['labels_sha256']!=LABELS or ref['manifest_sha256']!=MANIFEST or ref['development_labels_opened'] is not False: raise ValueError('reference provenance')
    verify_sources(fr,ref,a.training_source_root); pin(a.reference,ref['predictions_sha256']); pin(a.mapping,a.mapping_sha256)
    d=load_features(a.features); rows=read_rows((a.train_jsonl,a.val_jsonl),d['event_ids']); mapping=json.loads(a.mapping.read_text()); ix=d['eval_indices']; donors=select_donors(rows,d['doc_offsets'],ix)
    if any(timestamp(row['market_et']) != timestamp(value) for row,value in zip(rows,d['release_instants'])): raise ValueError('release identity mismatch')
    if mapping['schema']!=CAMPAIGN+'-mapping-v1' or mapping['feature_sha256']!=FEATURES or mapping['text_sha256']!=list(TEXT_HASHES) or mapping['target_indices']!=ix.tolist() or mapping['donor_indices']!=donors.tolist() or mapping['target_event_ids']!=[rows[i]['event_id'] for i in ix] or mapping['donor_event_ids']!=[rows[j]['event_id'] if j>=0 else None for j in donors] or np.count_nonzero(donors>=0)!=142: raise ValueError('mapping mismatch')
    d['metadata']=remap_metadata(d['metadata'],old['metadata_scaler'],fr['metadata_scaler'])
    with np.load(a.reference,allow_pickle=False) as z:
        if not np.array_equal(z['event_ids'].astype(str),d['event_ids'][ix].astype(str)) or not np.array_equal(z['release_instants'].astype(str),d['release_instants'][ix].astype(str)) or not np.array_equal(z['weights'],d['weights'][ix]): raise ValueError('reference identities')
        reference={k:z[k].copy() for k in ('joint-Text','joint-Text_quantiles','joint-Metadata','joint-Metadata_quantiles')}
    if not 1<=a.budget_seconds<=300 or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported(): raise ValueError('requires one BF16 CUDA device and finite budget')
    deadline=time.monotonic()+a.budget_seconds; device=torch.device('cuda'); a.out.mkdir(parents=True,exist_ok=False)
    arrays={'event_ids':d['event_ids'][ix], 'release_instants':d['release_instants'][ix], 'weights':d['weights'][ix], 'matched':donors>=0}; fingerprints={}
    for arm in ('joint-Text','joint-Metadata'):
        rec=fr['arms'][arm]; cp=safe_file(a.freeze.parent,rec['checkpoint_path']); status=safe_file(a.freeze.parent,rec['status_path']); pin(cp,rec['checkpoint_sha256']); pin(status,rec['status_sha256'])
        st=json.loads(status.read_text()); state=torch.load(cp,map_location='cpu',weights_only=False)
        if st['status']!='complete' or st['checkpoint_sha256']!=rec['checkpoint_sha256'] or state['identity']['code_commit']!=fr['source_commit'] or state['identity']['cache_manifest_sha256']!=MANIFEST or state['identity']['arm']!=arm or state['metadata_scaler']!=fr['metadata_scaler']: raise ValueError('checkpoint identity')
        model=JointEarlyFusion(fr['scales']['targets'],foundation=DistributionPriceTransformer(fr['scales']['targets'])); model.load_state_dict(state['model']); fingerprints[arm]=tensor_state_digest(model.state_dict())
        if fingerprints[arm]!=rec['final_tensor_sha256'] or fingerprints[arm]!=ref['model_tensor_sha256'][arm] or tensor_state_digest(model.price.state_dict())!=rec['frozen_base_tensor_sha256']: raise ValueError('model tensor mismatch')
        model=model.to(device).eval()
        for condition in ('real','semantic-zero','past-only-donor'):
            preds=[]; quants=[]
            with torch.no_grad():
                for start in range(0,149,32):
                    if time.monotonic()>deadline: raise TimeoutError('prediction budget')
                    batch=ix[start:start+32]; (cur,cmask,cage),(past,pmask,page)=build_chunk_batch(d['chunk_embeddings'],d['doc_offsets'],d['donor_indices'],d['current_age'],d['past_age'],batch)
                    cur,past=intervene(cur,cmask,past,pmask,d['chunk_embeddings'],d['doc_offsets'],donors[start:start+len(batch)],condition)
                    def t(v): return torch.as_tensor(v,device=device)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        result=model(t(d['history'][batch]).float()/float(fr['scales']['input']),t(d['minutes'][batch]).float(),t(d['metadata'][batch]).float(),t(cur),t(cmask),t(past),t(pmask),t(cage),t(page),metadata_only=arm=='joint-Metadata')
                    preds.append(result['median'].float().cpu().numpy());quants.append(result['quantiles'].float().cpu().numpy())
            p=np.concatenate(preds); q=np.concatenate(quants)
            if p.shape!=(149,6) or q.shape!=(149,6,3) or not np.isfinite(q).all() or not np.array_equal(p,q[:,:,1]) or np.any(np.diff(q,axis=-1)<0): raise ValueError('prediction shape/order')
            arrays[arm+'_'+condition]=p; arrays[arm+'_'+condition+'_quantiles']=q
        for suffix in ('','_quantiles'):
            if not np.array_equal(arrays[arm+'_real'+suffix],reference[arm+suffix]): raise ValueError('real replay differs: '+arm+suffix)
            if arm=='joint-Metadata':
                for condition in ('semantic-zero','past-only-donor'):
                    if not np.array_equal(arrays[arm+'_'+condition+suffix],arrays[arm+'_real'+suffix]): raise ValueError('metadata structure changed')
        del model
    if time.monotonic()>deadline: raise TimeoutError('prediction budget')
    np.savez_compressed(a.out/'predictions.npz',**arrays)
    source_names=('scripts/event_distribution_full_content_controls.py','scripts/score_event_distribution_full_content_controls.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py','scripts/prepare_event_distribution_inputs.py','scripts/run_event_distribution_adaptation.py','scripts/score_event_distribution_full_refit.py')
    dump(a.out/'frozen-predictions.json',{'schema':CAMPAIGN+'-predictions-v1','status':'frozen','campaign_id':CAMPAIGN,'freeze_sha256':FREEZE,'manifest_sha256':MANIFEST,'features_sha256':FEATURES,'audit_sha256':AUDIT,'old_freeze_sha256':OLD_FREEZE,'reference_receipt_sha256':REF_RECEIPT,'reference_sha256':ref['predictions_sha256'],'mapping_sha256':a.mapping_sha256,'labels_sha256':LABELS,'training_source_commit':fr['source_commit'],'training_source_sha256':fr['source_sha256'],'inference_source_sha256':{n:sha(ROOT/n) for n in source_names},'tensor_sha256':fingerprints,'predictions_sha256':sha(a.out/'predictions.npz'),'development_labels_opened':False,'conditions':['real','semantic-zero','past-only-donor'],'real_replay_exact':True,'metadata_invariant_exact':True,'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)}})

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='stage',required=True); m=sub.add_parser('mapping'); pr=sub.add_parser('predict')
    for q in (m,pr):
        for name in ('features','train-jsonl','val-jsonl'):q.add_argument('--'+name,type=Path,required=True)
    m.add_argument('--out',type=Path,required=True)
    for name in ('freeze','manifest','audit','old-freeze','reference','ref-receipt','mapping','training-source-root','out'):pr.add_argument('--'+name,type=Path,required=True)
    pr.add_argument('--mapping-sha256',required=True);pr.add_argument('--budget-seconds',type=int,default=300)
    a=p.parse_args(); make_mapping(a.features,a.train_jsonl,a.val_jsonl,a.out) if a.stage=='mapping' else predict(a)
if __name__=='__main__': main()
