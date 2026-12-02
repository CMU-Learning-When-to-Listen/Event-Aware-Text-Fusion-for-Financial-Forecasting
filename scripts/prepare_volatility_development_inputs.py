#!/usr/bin/env python3
"""Freeze-gated 170 train + 142 development features, never reading labels.

Old continuous-chunk features supply price/history metadata only; text chunks
are replaced by the fixed paragraph banks. Outputs contain no target values.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.prepare_volatility_development_paragraphs import freeze_gate,hash64
from scripts.encode_fed_qwen_chunks import EXPECTED,sha

OLD_FEATURES='bc526969ad69cf2f0df011599344e36f7fa3ab380efb5cfe08e07901c553ad49'
OLD_AUDIT='265954387569a13a9819f501ba94f74476eefeb064c9547ed7f5d89f5287a915'
OLD_FREEZE='25f1e7c6da1bc8672afae5c128636de89faeee878a36a1f6279c989bc70a8fe2'
TRAIN_UNKNOWN='testimony_quarles20181114a'
SUPPORT_SHA='3453e05fd79982965c102d4086c9e2b6188460c358024ee4c6f6e11347e0e544'
FULL_PRICE_SHA='e4a7467c073062107af1b18f5222b2768f302eba0c5c139d7f981d907840a4dc'

def remap_donors(old_donors,kept,instants,current_age):
 """Follow excluded links strictly backward; compute age at receiver decision."""
 old_donors=np.asarray(old_donors);kept=np.asarray(kept,dtype=np.int64);age=np.asarray(current_age,dtype=np.float64);n=len(old_donors)
 times=pd.to_datetime(np.asarray(instants).astype(str),utc=True)
 if len(times)!=n or len(age)!=n or len(set(kept.tolist()))!=len(kept) or np.any(kept<0) or np.any(kept>=n) or not np.isfinite(age).all() or (age<0).any():raise ValueError('invalid donor inputs')
 lookup={int(v):i for i,v in enumerate(kept)};out=np.full(len(kept),-1,dtype=np.int64);ages=np.zeros(len(kept),dtype=np.float32);changed=0
 for i,source in enumerate(kept):
  cursor=int(source);seen={cursor};donor=int(old_donors[cursor]);original=donor
  while donor!=-1:
   if donor<0 or donor>=n or donor in seen or times[donor]>=times[cursor]:raise ValueError('invalid cyclic or future donor chain')
   if donor in lookup:break
   seen.add(donor);cursor=donor;donor=int(old_donors[cursor])
  if donor!=original:changed+=1
  if donor!=-1:
   out[i]=lookup[donor]
   hours=(times[source]-times[donor]).total_seconds()/3600.
   ages[i]=np.log1p(np.expm1(age[source])+hours)
 if not np.isfinite(ages).all():raise ValueError('nonfinite donor ages')
 return out,ages,changed

def instant_weights(instants):
 _,inverse,counts=np.unique(np.asarray(instants).astype(str),return_inverse=True,return_counts=True)
 return (1/counts[inverse]).astype(np.float32)

def transform_metadata(old_values,old_scaler,new_scaler):
 x=np.asarray(old_values,dtype=np.float64);om=np.asarray(old_scaler['mean'],dtype=np.float64);os=np.asarray(old_scaler['scale'],dtype=np.float64);nm=np.asarray(new_scaler['mean'],dtype=np.float64);ns=np.asarray(new_scaler['scale'],dtype=np.float64)
 if x.ndim!=2 or x.shape[1]!=15 or any(v.shape!=(15,) for v in (om,os,nm,ns)) or not all(np.isfinite(v).all() for v in (x,om,os,nm,ns)) or (os<=0).any() or (ns<=0).any():raise ValueError('invalid scaler')
 return ((x*os+om-nm)/ns).astype(np.float32)

def prepare(freeze,freeze_sha,event_audit,full_events,old_features,old_audit,old_freeze,support_guard,val_npz,val_sha,val_audit,val_audit_sha,out):
 frozen=freeze_gate(freeze,freeze_sha,event_audit)  # Mandatory before old/new development inputs.
 if sha(full_events)!=frozen['event_pack_sha256'] or frozen.get('full_price_cache_manifest_sha256')!=FULL_PRICE_SHA:raise ValueError('full training input mismatch')
 if sha(support_guard)!=SUPPORT_SHA:raise ValueError('support guard digest mismatch')
 guard=json.loads(support_guard.read_text())
 if guard.get('full_price_training_and_validation_support_disjoint') is not True or guard.get('no_validation_target_arrays_read') is not True or guard.get('gap_minutes',0)<=7*24*60:raise ValueError('full-price support guard mismatch')
 for file,pin in ((old_features,OLD_FEATURES),(old_audit,OLD_AUDIT),(old_freeze,OLD_FREEZE),(val_npz,val_sha),(val_audit,val_audit_sha)):
  if not hash64(pin) or sha(file)!=pin:raise ValueError('input digest mismatch')
 old_a=json.loads(old_audit.read_text());old_f=json.loads(old_freeze.read_text());va=json.loads(val_audit.read_text())
 if old_a['schema']!='event-distribution-development-inputs-v1' or old_a['freeze_sha256']!=OLD_FREEZE or old_a['features_sha256']!=OLD_FEATURES or old_a.get('train_development_shared_support_endpoints')!=0 or old_a['source_sha256']['emb_val']!=guard['source_validation_npz_sha256'] or not hash64(old_a.get('labels_sha256')):raise ValueError('old feature audit mismatch')
 if (va.get('schema')!='volatility-development-paragraph-encoding-v1' or va.get('freeze_sha256')!=freeze_sha or va.get('documents')!=142 or va.get('val_npz_sha256')!=val_sha or va.get('source_text_sha256')!=EXPECTED['val'] or va.get('later_outcomes_opened') is not False):raise ValueError('paragraph encoding audit mismatch')
 with np.load(full_events,allow_pickle=False) as z:train={k:z[k] for k in ('history','minutes','metadata','weights','chunk_embeddings','doc_offsets','donor_indices','current_age','past_age','event_ids','release_instants','all_indices')}
 with np.load(old_features,allow_pickle=False) as z:old={k:z[k] for k in ('history','minutes','metadata','event_ids','release_instants','donor_indices','current_age')}
 with np.load(val_npz,allow_pickle=False) as z:val={k:z[k] for k in ('event_ids','chunk_embeddings','doc_offsets')}
 ids=old['event_ids'].astype(str);tr=train['event_ids'].astype(str);vi=val['event_ids'].astype(str)
 if len(ids)!=320 or len(set(ids))!=320 or len(tr)!=170 or len(set(tr))!=170 or len(vi)!=142 or len(set(vi))!=142 or not np.array_equal(train['all_indices'],np.arange(170)):raise ValueError('identity count mismatch')
 old_train=list(ids[:171]);old_val=list(ids[171:]);trset=set(tr);vset=set(vi)
 if set(old_train)-trset!={TRAIN_UNKNOWN} or trset-set(old_train) or vset-set(old_val) or len(set(old_val)-vset)!=7:raise ValueError('source exclusion mismatch')
 train_indices=np.asarray([i for i,x in enumerate(old_train) if x in trset],dtype=np.int64);val_indices=np.asarray([171+i for i,x in enumerate(old_val) if x in vset],dtype=np.int64);kept=np.r_[train_indices,val_indices]
 if not np.array_equal(ids[train_indices],tr):raise ValueError('train event order mismatch')
 for key in ('history','minutes','release_instants','current_age'):
  if not np.array_equal(old[key][train_indices],train[key]):raise ValueError('training source mismatch: '+key)
 if val['doc_offsets'].shape!=(143,) or val['doc_offsets'][0]!=0 or val['doc_offsets'][-1]!=len(val['chunk_embeddings']) or (np.diff(val['doc_offsets'])<=0).any() or val['chunk_embeddings'].shape[1:]!=(1024,) or not np.isfinite(val['chunk_embeddings']).all():raise ValueError('development paragraph bank mismatch')
 pos={v:i for i,v in enumerate(vi)};parts=[val['chunk_embeddings'][val['doc_offsets'][pos[x]]:val['doc_offsets'][pos[x]+1]] for x in ids[val_indices]]
 donor,past_age,changed=remap_donors(old['donor_indices'],kept,old['release_instants'],old['current_age'])
 if not np.array_equal(donor[:170],train['donor_indices']) or not np.allclose(past_age[:170],train['past_age'],atol=2e-6,rtol=2e-6):raise ValueError('training donor/age mismatch')
 # Preserve the exact frozen full-training inputs after independently checking them.
 donor[:170]=train['donor_indices'];past_age[:170]=train['past_age']
 oldscale=old_f['metadata_scaler'];newscale=frozen['metadata_scaler'];val_meta=transform_metadata(old['metadata'][val_indices],oldscale,newscale)
 newbank=np.concatenate((train['chunk_embeddings'],*parts));offsets=np.r_[train['doc_offsets'],len(train['chunk_embeddings'])+np.cumsum([len(p) for p in parts])].astype(np.int64)
 features={'history':old['history'][kept], 'minutes':old['minutes'][kept], 'metadata':np.concatenate((train['metadata'],val_meta)),
  'weights':np.r_[train['weights'],instant_weights(old['release_instants'][val_indices])].astype(np.float32),'chunk_embeddings':newbank,'doc_offsets':offsets,'donor_indices':donor,'current_age':old['current_age'][kept], 'past_age':past_age,'event_ids':ids[kept],'release_instants':old['release_instants'][kept],'eval_indices':np.arange(170,312,dtype=np.int64)}
 if len(features['doc_offsets'])!=313 or features['doc_offsets'][-1]!=len(newbank):raise ValueError('new offsets mismatch')
 out.mkdir(parents=True,exist_ok=False);np.savez_compressed(out/'features.npz',**features)
 with np.load(out/'features.npz',allow_pickle=False) as z:
  if set(z.files)!=set(features) or any(not np.array_equal(z[k],v) for k,v in features.items()):raise ValueError('feature reload mismatch')
 audit={'schema':'volatility-development-inputs-v1','status':'complete','freeze_sha256':freeze_sha,'full_event_audit_sha256':sha(event_audit),'features_sha256':sha(out/'features.npz'),'full_price_manifest_sha256':FULL_PRICE_SHA,'full_price_support_guard_sha256':SUPPORT_SHA,'full_price_training_and_development_support_disjoint':True,'source_event_train_development_shared_support_endpoints':0,'old_features_sha256':OLD_FEATURES,'old_labels_sha256':old_a['labels_sha256'],'old_audit_sha256':OLD_AUDIT,'old_freeze_sha256':OLD_FREEZE,'val_paragraph_sha256':val_sha,'val_paragraph_audit_sha256':val_audit_sha,'train_count':170,'development_count':142,'excluded_original_training':1,'excluded_development':7,'donor_changes':changed,'training_donor_and_age_match_full_pack':True,'training_donor_and_age_source':'canonical full170 input after independent comparison','development_weights':'inverse retained documents per release instant','development_metadata':'inverse old 171-weighted standardized float32, apply full 170 scaler; float32 reconstruction rounding remains','later_labels_opened':False,'source_sha256':{'scripts/prepare_volatility_development_inputs.py':sha(Path(__file__)),'scripts/prepare_volatility_development_paragraphs.py':sha(ROOT/'scripts/prepare_volatility_development_paragraphs.py')}}
 (out/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ('freeze','event-audit','full-events','old-features','old-audit','old-freeze','support-guard','val-npz','val-audit','out'):p.add_argument('--'+key,type=Path,required=True)
 for key in ('freeze-sha256','val-sha256','val-audit-sha256'):p.add_argument('--'+key,required=True)
 a=p.parse_args();prepare(a.freeze,a.freeze_sha256,a.event_audit,a.full_events,a.old_features,a.old_audit,a.old_freeze,a.support_guard,a.val_npz,a.val_sha256,a.val_audit,a.val_audit_sha256,a.out)
if __name__=='__main__':main()
