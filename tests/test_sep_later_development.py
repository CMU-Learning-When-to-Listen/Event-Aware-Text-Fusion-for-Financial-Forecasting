from types import SimpleNamespace
import numpy as np
import pytest
from scripts.prepare_sep_later_development import augment_later,encode,build,VAL_IDS,TRAIN_IDS
from scripts.prepare_sep_text_bank import array_digest

def fixture():
 rng=np.random.default_rng(48);names=np.array(list(TRAIN_IDS)+[f'train_{i}' for i in range(154)]+list(VAL_IDS)+[f'dev_{i}' for i in range(138)])
 oldbank=rng.normal(size=(624,1024)).astype('float32');old={'event_ids':names,'doc_offsets':np.arange(0,625,2,dtype=np.int64),'chunk_embeddings':oldbank,'metadata':rng.normal(size=(312,15)).astype('float32'),'weights':np.ones(312,dtype='float32'),'donor_indices':np.arange(312)-1,'eval_indices':np.arange(170,312)}
 parts=[];offsets=[0]
 for i in range(170):
  x=oldbank[2*i:2*i+2];v=rng.normal(size=(1,1024)).astype('float32') if names[i] in TRAIN_IDS else np.empty((0,1024),dtype='float32');parts.extend((x,v));offsets.append(offsets[-1]+len(x)+len(v))
 train={'event_ids':names[:170],'doc_offsets':np.array(offsets),'chunk_embeddings':np.concatenate(parts)}
 v=rng.normal(size=(4,1024)).astype('float32');v/=np.linalg.norm(v,axis=1,keepdims=True)
 add={'event_ids':np.array(VAL_IDS),'doc_offsets':np.arange(5,dtype=np.int64),'chunk_embeddings':v}
 return old,train,add

def test_312_original_prefixes_and_other_fields_preserved():
 old,train,add=fixture();out=augment_later(old,train,add)
 for k in old:
  if k not in ('chunk_embeddings','doc_offsets'):assert array_digest(old[k])==array_digest(out[k])
 for i,name in enumerate(old['event_ids']):
  previous=old['chunk_embeddings'][old['doc_offsets'][i]:old['doc_offsets'][i+1]];now=out['chunk_embeddings'][out['doc_offsets'][i]:out['doc_offsets'][i+1]]
  assert np.array_equal(now[:len(previous)],previous)
  if name not in (*TRAIN_IDS,*VAL_IDS):assert np.array_equal(now,previous)
  else:assert len(now)>len(previous)

def test_reject_changes_to_unpatched_train_and_wrong_val_ids():
 old,train,add=fixture();train['chunk_embeddings'][train['doc_offsets'][16],0]+=1
 with pytest.raises(ValueError,match='prefix'):augment_later(old,train,add)
 old,train,add=fixture();add['event_ids'][0]='bad'
 with pytest.raises(ValueError,match='population'):augment_later(old,train,add)

def test_both_stages_gate_before_any_later_input_access(monkeypatch):
 import scripts.prepare_sep_later_development as s
 def stop(*a):raise RuntimeError('freeze not approved')
 monkeypatch.setattr(s,'checked_freezes',stop)
 a=SimpleNamespace(freeze='missing',freeze_sha256='missing',event_audit='missing')
 for fn in (encode,build):
  with pytest.raises(RuntimeError,match='freeze not approved'):fn(a)
