#!/usr/bin/env python3
"""Phase A: deterministic fit-only paragraph intervention mapping and helpers.

No targets, development indices or development predictions are loaded. NPZ fields
are decompressed in full before filtering, including unused inner-development input
rows; hashes read whole files. This module prepares the private mapping and implements current-slot helpers.
A separate runner performs selected-state extraction and inference.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_event_distribution_inputs import build_chunk_batch
from scripts.prepare_event_distribution_paragraph import digest_ids

PACK_SHA='f7fcc81875ed31bc7ce5e0b4c8711b120cd06db0b1557de789297c6a8a13e6c0'
TEXT_SHA='7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760'
MAP_SHA='53f082812e0bbb7446a1383aa677ffed6e6faa6861b0b47e69516097ce8e89d2'
PARA_SHA='fb78398992f50e609580c54fdc65b51b9cb0547c60e4705a7e2d75a7a593a7dd'
FIT_SHA='25a5296dbe20a436e219fc3ffa1f4eae0a1ed06bc2cf1ee9c0831135fdfa9b39'
CLAUSE=re.compile(r'\b(?:decided(?: today)? to|will)\s+(raise|lower|keep|maintain)\b[^.]{0,130}\bfederal funds rate\b[^.]{0,90}',re.I)
TARGET=re.compile(r'(?:to|at)\s+(\d+(?:-\d+/\d+)?|\d+/\d+)(?:\s+to\s+(\d+(?:-\d+/\d+)?|\d+/\d+))?\s+percent',re.I)
EVENT_FIELD=('history','minutes','metadata','fit_indices','event_ids','chunk_embeddings','doc_offsets','donor_indices','current_age','past_age')
PARA_FIELD=('event_ids','doc_offsets','chunk_content_token_counts')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_selected_rows(path,ids):
    """Parse JSON only for fit IDs; all other lines are opaque bytes."""
    result={}
    with open(path,'rb') as f:
        for line in f:
            match=re.search(rb'"event_id"\s*:\s*"([^"\\]+)"',line)
            if not match:raise ValueError('missing simple event id')
            event=match.group(1).decode('ascii')
            if event in ids:
                if event in result:raise ValueError('duplicate event id')
                result[event]=json.loads(line)
    if set(result)!=set(ids):raise ValueError('fit membership mismatch')
    return result

def identify_policy(paragraphs,event_type):
    if event_type!='fomc_statement':return None
    text=' '.join(paragraphs)
    matches=list(CLAUSE.finditer(text));actions={('maintain' if m.group(1).lower() in ('keep','maintain') else m.group(1).lower()) for m in matches}
    numeric=[m for m in matches if TARGET.search(m.group())]
    if len(actions)!=1 or len(numeric)!=1:return None
    parts=[i for i,p in enumerate(paragraphs) for m in CLAUSE.finditer(p) if TARGET.search(m.group())]
    if len(parts)!=1:raise ValueError('unique D03 clause not unique in paragraphs')
    return parts[0]

def choose_control(paragraphs,counts,policy):
    counts=np.asarray(counts)
    if len(counts)!=len(paragraphs) or counts[policy]<=0:raise ValueError('token shape')
    choices=[i for i,p in enumerate(paragraphs) if i!=policy and p.strip() and p!=paragraphs[policy]]
    if not choices:return None,False
    chosen=min(choices,key=lambda i:(abs(int(counts[i])-int(counts[policy])),i))
    return chosen,abs(int(counts[chosen])-int(counts[policy]))<=0.1*int(counts[policy])

def intervene_current(current,mask,policy,control,mode):
    """Return a copy, changing current semantic slots only; never modify bank/past."""
    x=np.array(current,copy=True);mask=np.asarray(mask,dtype=bool);policy=np.asarray(policy);control=np.asarray(control)
    if x.ndim!=3 or mask.shape!=x.shape[:2] or len(policy)!=len(x) or len(control)!=len(x):raise ValueError('batch shape')
    for r,(p,c) in enumerate(zip(policy,control)):
        if p<0 or p>=x.shape[1] or mask[r,p]:raise ValueError('invalid policy slot')
        if mode=='policy_zero':x[r,p]=0
        elif mode in ('control_zero','swap'):
            if c<0 or c>=x.shape[1] or c==p or mask[r,c]:raise ValueError('invalid control slot')
            if mode=='control_zero':x[r,c]=0
            else:x[r,[p,c]]=x[r,[c,p]]
        elif mode!='baseline':raise ValueError('invalid mode')
    return x

def make_batches(data,indices,policy,control,mode):
    current,past=build_chunk_batch(data['chunk_embeddings'],data['doc_offsets'],data['donor_indices'],data['current_age'],data['past_age'],indices)
    return (intervene_current(current[0],current[1],policy,control,mode),current[1],current[2]),past

def mapping(event,paragraph,text_rows,map_rows):
    ids=event['event_ids'].astype(str);fit=event['fit_indices'];pids=paragraph['event_ids'].astype(str);lookup={v:i for i,v in enumerate(pids)};records=[]
    if len(fit)!=114 or digest_ids(ids[fit])!=FIT_SHA:raise ValueError('fit ID pin mismatch')
    for index in fit:
        event_id=ids[index];row=text_rows[event_id];m=map_rows[event_id];text=row['model_text']
        if hashlib.sha256(text.encode()).hexdigest()!=m['model_text_sha256']:raise ValueError('text/map digest mismatch')
        if m['paragraph_spans'] is None:raise ValueError('unknown fit boundaries')
        paras=[text[a:b] for a,b in m['paragraph_spans']]
        if '\n'.join(paras)!=text:raise ValueError('map not exact')
        i=lookup[event_id];lo,hi=paragraph['doc_offsets'][i:i+2];counts=paragraph['chunk_content_token_counts'][lo:hi]
        if len(counts)!=len(paras) or event['doc_offsets'][index+1]-event['doc_offsets'][index]!=len(paras):raise ValueError('paragraph count mismatch')
        policy=identify_policy(paras,row['event_type'])
        if policy is None:continue
        control,matched=choose_control(paras,counts,policy)
        records.append({'fit_index':int(index),'event_id':event_id,'policy_slot':policy,'control_slot':control,'policy_content_tokens':int(counts[policy]),'control_content_tokens':int(counts[control]) if control is not None else None,'matched_10pct':matched})
    if len(records)!=60 or sum(x['matched_10pct'] for x in records)!=13:raise ValueError('predeclared eligible counts changed')
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('event-pack','paragraph-pack','train-text','paragraph-map','out'):p.add_argument('--'+x,required=True,type=Path)
    a=p.parse_args()
    for path,expected in ((a.event_pack,PACK_SHA),(a.paragraph_pack,PARA_SHA),(a.train_text,TEXT_SHA),(a.paragraph_map,MAP_SHA)):
        if sha(path)!=expected:raise ValueError('source pin mismatch')
    with np.load(a.event_pack,allow_pickle=False) as z:event={k:z[k] for k in EVENT_FIELD}
    with np.load(a.paragraph_pack,allow_pickle=False) as z:para={k:z[k] for k in PARA_FIELD}
    ids=set(event['event_ids'][event['fit_indices']].astype(str));rows=load_selected_rows(a.train_text,ids);maps=load_selected_rows(a.paragraph_map,ids)
    result={'schema':'event-paragraph-intervention-map-v1','fit_documents':114,'policy_documents':60,'matched_documents':13,'records':mapping(event,para,rows,maps),'source_sha256':{'event_pack':PACK_SHA,'paragraph_pack':PARA_SHA,'text':TEXT_SHA,'paragraph_map':MAP_SHA},'scope':'Mapping only; no model inference, market targets, or development predictions.'}
    with a.out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    a.out.chmod(0o600)
if __name__=='__main__':main()
