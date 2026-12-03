#!/usr/bin/env python3
"""Rebind pinned training events to normalized paragraph chunks, no validation/test."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scripts.encode_fed_qwen_chunks import sha
from scripts.prepare_event_distribution_inputs import FIT_IDS, DEV_IDS, reorder_chunks
from scripts.run_event_distribution_adaptation import load_events, FIELDS
from scripts.run_event_distribution_training import PIN

ROOT=Path(__file__).resolve().parents[1]
EVENT_SHA='b02d173eebce08db22261a6fc7bcc6704d662df345caa88e292baef4ea5abf0b'
AUDIT_SHA='242eddcd479978dd1ac9dcd490c87930e2d4dd5525f4174695f72a0c7c0af5e8'
PARA_SHA='fb78398992f50e609580c54fdc65b51b9cb0547c60e4705a7e2d75a7a593a7dd'
PARA_AUDIT_SHA='b4182be9590dc452d60026e2545a2235eab6f962cbf4b6196037c78580fc7b51'
UNKNOWN='testimony_quarles20181114a'
ROW_FIELDS=('history','minutes','targets_bp','metadata','weights','current_age','past_age','event_ids','release_instants')

def digest_ids(ids):return hashlib.sha256('\n'.join(np.asarray(ids).astype(str)).encode()).hexdigest()

def construct(old,para):
    old_ids=old['event_ids'].astype(str);ids=para['event_ids'].astype(str)
    if len(old_ids)!=171 or len(set(old_ids))!=171 or len(ids)!=170 or len(set(ids))!=170 or set(old_ids)-set(ids)!={UNKNOWN} or set(ids)-set(old_ids):raise ValueError('paragraph membership mismatch')
    old_keep=np.array([i for i,v in enumerate(old_ids) if v!=UNKNOWN],dtype=np.int64)
    back={int(old_i):new_i for new_i,old_i in enumerate(old_keep)}
    if any(int(old['donor_indices'][i])>=0 and int(old['donor_indices'][i]) not in back for i in old_keep):raise ValueError('removed document used as donor')
    donors=np.array([back[int(old['donor_indices'][i])] if old['donor_indices'][i]>=0 else -1 for i in old_keep],dtype=np.int64)
    for new_i,old_i in enumerate(old_keep):
        prior=int(old['donor_indices'][old_i]);newprior=int(donors[new_i])
        if prior>=0 and old_ids[prior]!=old_ids[old_keep[newprior]]:raise ValueError('donor identity changed')
    newfit=np.array([back[int(i)] for i in old['fit_indices'] if int(i) in back],dtype=np.int64)
    newdev=np.array([back[int(i)] for i in old['dev_indices'] if int(i) in back],dtype=np.int64)
    if len(newfit)!=114 or len(newdev)!=56 or len(set(newfit)&set(newdev)) or len(set(newfit)|set(newdev))!=170:raise ValueError('fit/dev membership mismatch')
    if digest_ids(old_ids[old['fit_indices']])!=FIT_IDS or digest_ids(old_ids[old['dev_indices']])!=DEV_IDS:raise ValueError('original split identity mismatch')
    offsets=para['doc_offsets'];full=int(offsets[-1]);vectors=para['chunk_embeddings'];counts=para['chunk_content_token_counts']
    if full!=5359 or len(vectors)!=5420 or vectors.shape[1:]!=(1024,) or offsets.shape!=(171,) or counts.shape!=(5420,):raise ValueError('paragraph bank dimensions')
    if para['paragraph_chunk_offsets'].shape!=(5360,) or para['paragraph_chunk_offsets'][-1]!=full or (counts[:full]<1).any() or (counts[:full]>1024).any():raise ValueError('full paragraph counts invalid')
    if not np.isfinite(vectors[:full]).all() or not np.allclose(np.linalg.norm(vectors[:full],axis=1),1,atol=1e-5,rtol=1e-5):raise ValueError('invalid paragraph embeddings')
    bank,new_offsets,_=reorder_chunks(old_ids[old_keep],ids,vectors[:full],offsets,para['doc_content_token_counts'])
    result={k:old[k][old_keep].copy() for k in ROW_FIELDS}
    result.update(fit_indices=newfit,dev_indices=newdev,chunk_embeddings=bank,doc_offsets=new_offsets,donor_indices=donors)
    _,inverse,n=np.unique(result['release_instants'].astype(str),return_inverse=True,return_counts=True)
    if not np.allclose(result['weights'],1/n[inverse],atol=1e-7,rtol=1e-6):raise ValueError('original weights differ after exclusion')
    return result,{'excluded_id':UNKNOWN,'old_indices':old_keep,'donor_ids_unchanged':True,'fit_ids_sha256':digest_ids(result['event_ids'][newfit]),'dev_ids_sha256':digest_ids(result['event_ids'][newdev]),'partial_chunks_excluded':len(vectors)-full}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('original-pack','original-audit','paragraph-pack','paragraph-audit','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    for path,pin in ((a.original_pack,EVENT_SHA),(a.original_audit,AUDIT_SHA),(a.paragraph_pack,PARA_SHA),(a.paragraph_audit,PARA_AUDIT_SHA)):
        if sha(path)!=pin:raise ValueError('input SHA mismatch')
    oa=json.loads(a.original_audit.read_text());pa=json.loads(a.paragraph_audit.read_text())
    if oa['prepared_npz_sha256']!=EVENT_SHA or oa['source_sha256']['dense_manifest']!=PIN or oa['chronology']['cross_shared_bar_endpoints']!=0:raise ValueError('original audit mismatch')
    if pa['train_npz_sha256']!=PARA_SHA or pa['documents']!=170 or pa['paragraphs']!=5359 or pa['prefix_partial_chunks']!=61 or pa['validation_or_test_opened'] is not False:raise ValueError('paragraph audit mismatch')
    old=load_events(a.original_pack)
    with np.load(a.paragraph_pack,allow_pickle=False) as z:para={k:z[k].copy() for k in z.files}
    if digest_ids(para['event_ids'])!=pa['event_ids_sha256']:raise ValueError('paragraph ID digest mismatch')
    d,proof=construct(old,para);proof.pop('old_indices')
    if a.out.exists():raise FileExistsError('output exists')
    a.out.mkdir(parents=True);np.savez_compressed(a.out/'prepared.npz',**d)
    audit={'schema':'event-distribution-paragraph-inputs-v1','scope':'original train only, 114 fit / 56 inner development',
        'cohort_id':'FED-PX6TX-ALL-CAL-REL5-DEC-train-PARA170-v1','documents':170,'full_chunks':5359,
        'input_sha256':{'original_pack':EVENT_SHA,'original_audit':AUDIT_SHA,'paragraph_pack':PARA_SHA,'paragraph_audit':PARA_AUDIT_SHA,'dense_manifest':PIN},
        'prepared_npz_sha256':sha(a.out/'prepared.npz'),'preparer_source_sha256':sha(Path(__file__)),
        'original_audit_sha256':AUDIT_SHA,'original_cross_shared_bar_endpoints':oa['chronology']['cross_shared_bar_endpoints'],
        'original_metadata_scaler':oa['metadata_scaler'],'dense_scales':oa['dense_scales'],'proof':proof,
        'validation_or_test_opened':False}
    (a.out/'prepared.json').write_text(json.dumps(audit,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'documents':170,'fit':114,'dev':56,'full_chunks':5359,'donor_identity_changes':0,'prepared_npz_sha256':audit['prepared_npz_sha256']}))
if __name__=='__main__':main()
